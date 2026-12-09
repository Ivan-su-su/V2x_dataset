from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .collector import _save_measurements, _write_json
from .config import (
    apply_carla_ports,
    describe_carla_target,
    dump_effective_config,
    load_config,
    validate_config,
)
from .fixed_grid_layout import build_fixed_grid_layout
from .geometry import transform_record
from .ground_replay import GroundTrajectory
from .regional_collector import _collect_gt, _collect_ground_actors, _collection_schedule
from .regional_layout import resolve_regional_corridor
from .regional_scenario import RegionalIntersectionScenario
from .sensors import SensorRig
from .weather import weather_parameters


def collect_fixed_grid(
    config_path: str | Path | dict[str, Any],
    overwrite: bool = False,
    duration_s: float | None = None,
    run_name: str | None = None,
    carla_port: int | None = None,
    traffic_manager_port: int | None = None,
) -> Path:
    """Collect a world-fixed ROI with live LiDAR and a complete ground trajectory."""
    import carla

    if isinstance(config_path, dict):
        cfg = config_path
        validate_config(cfg)
    else:
        cfg = load_config(config_path)
    if cfg.get("collection", {}).get("mode") != "fixed_grid":
        raise ValueError("set collection.mode: fixed_grid to use this collector")
    if duration_s is not None:
        interval = float(cfg["regional"]["collection_interval_s"])
        cfg["regional"]["duration_s"] = float(duration_s)
        cfg["regional"]["frame_count"] = int(round(float(duration_s) / interval))
    if run_name is not None:
        cfg["output"]["run_name"] = str(run_name)
    # Ports are overridden only after the scene YAML and its baseline are merged.
    apply_carla_ports(cfg, carla_port, traffic_manager_port)
    validate_config(cfg)

    regional = cfg["regional"]
    carla_cfg = cfg["carla"]
    fixed_layout = build_fixed_grid_layout(cfg)
    loop_ticks, key_stride, expected_frames = _collection_schedule(cfg)
    if key_stride != 1 or loop_ticks != expected_frames:
        raise ValueError("fixed_grid collection requires one saved frame per simulation tick")

    print(f"Connecting to {describe_carla_target(cfg)}")
    client = carla.Client(str(carla_cfg["host"]), int(carla_cfg["port"]))
    client.set_timeout(float(carla_cfg["timeout_s"]))
    world = client.get_world()
    target_map = str(carla_cfg["map"])
    if not world.get_map().name.endswith(target_map):
        print(f"Loading {target_map}; current actors will be cleared by CARLA.")
        world = client.load_world(target_map)

    run_dir = Path(cfg["output"]["root"]).expanduser() / str(cfg["output"]["run_name"])
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{run_dir} exists; pass --overwrite to replace this run only")
        shutil.rmtree(run_dir)
    (run_dir / "frames").mkdir(parents=True)
    dump_effective_config(cfg, run_dir / "effective_config.yaml")

    corridor = resolve_regional_corridor(world.get_map(), regional)
    original_settings = world.get_settings()
    traffic_manager = client.get_trafficmanager(int(carla_cfg["traffic_manager_port"]))
    scenario: RegionalIntersectionScenario | None = None
    rig: SensorRig | None = None
    status: dict[str, Any] = {
        "status": "running",
        "collection_mode": "fixed_grid",
        "scene_id": cfg["dataset"]["scene_id"],
        "expected_keyframe_count": expected_frames,
        "frame_interval_s": float(regional["collection_interval_s"]),
    }
    _write_json(run_dir / "collection_status.json", status)

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(carla_cfg["fixed_delta_seconds"])
        settings.no_rendering_mode = True
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(int(carla_cfg["seed"]))
        world.set_weather(weather_parameters(cfg, carla))

        scenario = RegionalIntersectionScenario(
            client, world, traffic_manager, cfg, corridor
        )
        scenario.setup()

        rig = SensorRig(world, float(carla_cfg["fixed_delta_seconds"]))
        sensor_agent_types = _spawn_fixed_grid_rig(rig, scenario, fixed_layout, cfg)
        base_names = list(cfg["scoring"]["base_sensors"])
        required_sensors = [*base_names, "uav_lidar"]
        missing_sensors = [name for name in required_sensors if name not in rig.streams]
        if missing_sensors:
            raise RuntimeError(f"required fixed-grid sensor streams were not created: {missing_sensors}")

        collection_interval_s = float(regional["collection_interval_s"])
        decision_interval_s = float(
            regional["uav_modes"]["decision_interval_s"]
        )
        scenario_metadata = scenario.metadata()
        metadata = {
            "format_version": "active-view-fixed-grid-collection-v1.0",
            "collection_mode": "fixed_grid",
            "map": world.get_map().name,
            "fixed_delta_seconds": float(carla_cfg["fixed_delta_seconds"]),
            "keyframe_interval_s": collection_interval_s,
            "frame_interval_s": collection_interval_s,
            "decision_interval_s": decision_interval_s,
            "ground_trajectory": {
                "format_version": "active-view-ground-trajectory-v1",
                "actor_source": "all_world_vehicles_and_pedestrians",
                "interval_s": collection_interval_s,
            },
            "scenario": scenario_metadata,
            "fixed_grid": fixed_layout,
            "roi_mode": "regional_fixed",
            "evaluation_roi": fixed_layout["evaluation_roi"],
            "agent_sensors": dict(regional["agent_sensors"]),
            "rsu_sensors": [item["name"] for item in fixed_layout["rsus"]],
            "uav_sensor": "uav_lidar",
            "sensor_agent_types": sensor_agent_types,
            "base_sensor_names": base_names,
            "candidate_sensor_names": ["uav_lidar"],
            "sensor_parameters": cfg["sensors"],
        }
        _write_json(run_dir / "metadata.json", metadata)

        dt = float(carla_cfg["fixed_delta_seconds"])
        warmup_ticks = int(round(float(regional.get("warmup_s", 0.0)) / dt))
        for _ in range(warmup_ticks):
            scenario.apply_fixed_signal_plan(0.0)
            world.tick()
            scenario.apply_fixed_signal_plan(0.0)
            scenario.assert_fixed_signal_plan(0.0)

        manifest_path = run_dir / "manifest.jsonl"
        ignored_roles = set(str(role) for role in cfg["scoring"].get("ignore_roles", []))
        evaluation_frames: list[list[dict[str, Any]]] = []
        moving_counts: list[int] = []
        agent_roles = set(regional["agent_sensors"])
        for tick_index in range(loop_ticks):
            elapsed_s = tick_index * dt
            scenario.apply_fixed_signal_plan(elapsed_s)
            frame_id = int(world.tick())
            scenario.apply_fixed_signal_plan(elapsed_s)
            scenario.assert_fixed_signal_plan(elapsed_s)
            if tick_index % key_stride != 0:
                continue

            measurements = rig.collect_frame(frame_id, timeout_s=30.0)
            frame_index = len(evaluation_frames)
            frame_dir = run_dir / "frames" / f"{frame_index:06d}"
            frame_dir.mkdir(parents=True)
            sensor_records = _save_measurements(frame_dir, measurements)

            ego_transform = scenario.ego.get_transform()
            gt = _collect_gt(
                world,
                ego_transform,
                roi_mode="regional_fixed",
                ego_roi=cfg["scoring"]["ego_roi"],
                regional_roi=fixed_layout["evaluation_roi"],
            )
            evaluation_gt = [
                item for item in gt
                if str(item.get("role_name", "")) not in ignored_roles
            ]
            moving_gt = [
                item for item in evaluation_gt
                if float(np.linalg.norm(
                    np.asarray(item["velocity_world"][:2], dtype=np.float64)
                )) >= 0.5
            ]
            evaluation_frames.append(evaluation_gt)
            moving_counts.append(len(moving_gt))

            actor_states = scenario.actor_states()
            states_by_role = {
                str(item["role_name"]): item
                for item in actor_states
                if item.get("role_name")
            }
            sensing_agents = {
                role: states_by_role[role]
                for role in sorted(agent_roles)
                if role in states_by_role
            }
            missing_roles = sorted(agent_roles - sensing_agents.keys())
            if missing_roles:
                raise RuntimeError(
                    f"recorded sensing-agent inventory is missing configured roles: {missing_roles}"
                )

            ground_actors = _collect_ground_actors(world)
            frame_record = {
                "keyframe_index": frame_index,
                "carla_frame": frame_id,
                "elapsed_s": elapsed_s,
                "ego_transform": transform_record(ego_transform),
                "roi_mode": "regional_fixed",
                "evaluation_roi": fixed_layout["evaluation_roi"],
                "evaluation_target_count": len(evaluation_gt),
                "moving_evaluation_target_count": len(moving_gt),
                "fixed_grid": {
                    "center_world_xyz": fixed_layout["center_world_xyz"],
                    "size_xy_m": fixed_layout["size_xy_m"],
                    "yaw_deg": fixed_layout["yaw_deg"],
                    "corners_world": fixed_layout["corners_world"],
                },
                "uav_world_xyz": fixed_layout["uav_initial_world_xyz"],
                "sensing_agents": sensing_agents,
                "ground_actors": ground_actors,
                "fixed_signal_states": scenario.fixed_signal_states(),
                "native_signal_states": scenario.native_signal_states(),
                "uav_decision": None,
                "uav_modes": {},
                "sensors": sensor_records,
                "gt": gt,
            }
            _write_json(frame_dir / "frame.json", frame_record)
            with manifest_path.open("a", encoding="utf-8") as manifest:
                manifest.write(json.dumps({
                    "keyframe_index": frame_index,
                    "carla_frame": frame_id,
                    "elapsed_s": elapsed_s,
                    "path": str(frame_dir.relative_to(run_dir)),
                }) + "\n")

            print(
                f"[{frame_index + 1:03d}/{expected_frames:03d}] "
                f"frame={frame_id} t={elapsed_s:5.1f}s "
                f"targets={len(evaluation_gt)} moving={len(moving_gt)} "
                f"sensors={len(measurements)}"
            )

        if len(evaluation_frames) != expected_frames:
            raise RuntimeError(
                f"collection wrote {len(evaluation_frames)} frames, expected {expected_frames}"
            )

        health = summarize_fixed_grid_health(
            evaluation_frames,
            moving_counts,
            cfg["regional"].get("density_validation", {}),
        )
        _write_json(run_dir / "dataset_health.json", health)
        trajectory = GroundTrajectory.load(
            run_dir,
            expected_dt=float(carla_cfg["fixed_delta_seconds"]),
            expected_map=str(carla_cfg["map"]),
            expected_frames=expected_frames,
            required_roles=regional["agent_sensors"].keys(),
        )
        _write_json(
            run_dir / "ground_replay_validation.json",
            {"passed": True, **trajectory.summary},
        )
        status.update({
            "status": "complete",
            "ground_replay_validated": True,
            "keyframe_count": len(evaluation_frames),
            "duration_s": float(regional["duration_s"]),
            "decision_interval_s": decision_interval_s,
            "sensor_count": len(rig.streams),
            "minimum_target_count": health["minimum_target_count"],
            "mean_target_count": health["mean_target_count"],
            "median_target_count": health["median_target_count"],
            "target_band_fraction": health["observed_target_band_fraction"],
            "dataset_health_passed": health["passed"],
        })
        _write_json(run_dir / "collection_status.json", status)
        if not health["passed"]:
            print("WARNING: fixed-grid GT density gate failed: " + "; ".join(health["failures"]))
        print(f"Fixed-grid collection complete: {run_dir} ({len(evaluation_frames)} frames)")
        return run_dir
    except BaseException as error:
        status.update({
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        })
        _write_json(run_dir / "collection_status.json", status)
        raise
    finally:
        if rig is not None:
            rig.stop()
        if scenario is not None:
            scenario.release_fixed_signal_plan()
        actor_ids: list[int] = []
        if rig is not None:
            actor_ids.extend(int(stream.actor.id) for stream in rig.streams.values())
        if scenario is not None:
            actor_ids.extend(int(actor.id) for actor in scenario.actors)
        actor_ids = list(dict.fromkeys(actor_ids))
        if actor_ids:
            try:
                responses = client.apply_batch_sync(
                    [carla.command.DestroyActor(actor_id) for actor_id in actor_ids],
                    False,
                )
                errors = [response.error for response in responses if response.error]
                if errors:
                    print(f"WARNING: {len(errors)} actor cleanup command(s) failed: {errors[:3]}")
            except Exception as error:
                print(f"WARNING: batched CARLA cleanup failed: {error}")
        if rig is not None:
            rig.streams.clear()
        if scenario is not None:
            scenario.actors.clear()
            scenario.routes.clear()
        try:
            traffic_manager.set_synchronous_mode(False)
        except Exception:
            pass
        try:
            world.apply_settings(original_settings)
        except Exception:
            pass


def _spawn_fixed_grid_rig(
    rig: SensorRig,
    scenario: RegionalIntersectionScenario,
    layout: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, str]:
    import carla

    sensor_agent_types: dict[str, str] = {}
    vehicle_cfg = cfg["sensors"]["vehicle_lidar"]
    mount = vehicle_cfg["mount"]
    mount_transform = carla.Transform(
        carla.Location(
            x=float(mount["x"]),
            y=float(mount["y"]),
            z=float(mount["z"]),
        ),
        carla.Rotation(
            pitch=float(mount["pitch"]),
            yaw=float(mount["yaw"]),
            roll=float(mount["roll"]),
        ),
    )
    for role, sensor_name in cfg["regional"]["agent_sensors"].items():
        route = scenario.routes.get(role)
        if route is None:
            raise RuntimeError(f"configured sensing CAV has no spawned route: {role}")
        rig.add_lidar(
            str(sensor_name),
            mount_transform,
            vehicle_cfg,
            attach_to=route.actor,
        )
        sensor_agent_types[str(sensor_name)] = "vehicle"

    rsu_cfg = cfg["sensors"]["rsu_lidar"]
    for rsu in layout["rsus"]:
        roll, pitch, yaw = rsu["rotation_rpy_deg"]
        transform = carla.Transform(
            carla.Location(
                x=float(rsu["world_xyz"][0]),
                y=float(rsu["world_xyz"][1]),
                z=float(rsu["world_xyz"][2]),
            ),
            carla.Rotation(roll=roll, pitch=pitch, yaw=yaw),
        )
        rig.add_lidar(rsu["name"], transform, rsu_cfg)
        sensor_agent_types[rsu["name"]] = "rsu"

    uav_xyz = layout["uav_initial_world_xyz"]
    uav_transform = carla.Transform(
        carla.Location(
            x=float(uav_xyz[0]),
            y=float(uav_xyz[1]),
            z=float(uav_xyz[2]),
        ),
        carla.Rotation(),
    )
    rig.add_lidar("uav_lidar", uav_transform, cfg["sensors"]["uav_lidar"])
    sensor_agent_types["uav_lidar"] = "drone"
    return sensor_agent_types


def summarize_fixed_grid_health(
    evaluation_frames: list[list[dict[str, Any]]],
    moving_counts: list[int],
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Summarize full-region GT density, motion and quadrant balance."""
    target_counts = [len(frame) for frame in evaluation_frames]
    target_band = [
        int(validation.get("minimum_targets_per_frame", 30)),
        int(validation.get("maximum_targets_per_frame", 40)),
    ]
    median_band = [int(value) for value in validation.get("target_median_band", [34, 36])]
    minimum_fraction = float(validation.get("target_band_min_fraction", 0.8))
    band_fraction = (
        float(np.mean([
            target_band[0] <= count <= target_band[1]
            for count in target_counts
        ]))
        if target_counts else 0.0
    )
    median_count = float(np.median(target_counts)) if target_counts else 0.0
    mean_count = float(np.mean(target_counts)) if target_counts else 0.0
    minimum_count = min(target_counts) if target_counts else 0
    maximum_count = max(target_counts) if target_counts else 0
    total_targets = int(sum(target_counts))
    total_moving = int(sum(moving_counts))
    moving_fraction = total_moving / total_targets if total_targets else 0.0

    quadrant_names = (
        "forward_negative_right_negative",
        "forward_negative_right_positive",
        "forward_positive_right_negative",
        "forward_positive_right_positive",
    )
    quadrant_frames: list[dict[str, int]] = []
    for frame in evaluation_frames:
        counts = {name: 0 for name in quadrant_names}
        for item in frame:
            local = item.get("bbox_center_regional")
            if local is None:
                continue
            forward_sign = "positive" if float(local[0]) >= 0 else "negative"
            right_sign = "positive" if float(local[1]) >= 0 else "negative"
            counts[f"forward_{forward_sign}_right_{right_sign}"] += 1
        quadrant_frames.append(counts)
    mean_quadrants = {
        name: (
            float(np.mean([frame[name] for frame in quadrant_frames]))
            if quadrant_frames else 0.0
        )
        for name in quadrant_names
    }

    failures = []
    if band_fraction < minimum_fraction:
        failures.append(
            f"target-band frame fraction {band_fraction:.3f} < {minimum_fraction:.3f}"
        )
    if not median_band[0] <= median_count <= median_band[1]:
        failures.append(
            f"median target count {median_count:.1f} outside [{median_band[0]}, {median_band[1]}]"
        )
    return {
        "passed": not failures,
        "failures": failures,
        "frame_count": len(target_counts),
        "target_count_band": target_band,
        "minimum_target_band_fraction_required": minimum_fraction,
        "observed_target_band_fraction": band_fraction,
        "median_target_band": median_band,
        "minimum_target_count": minimum_count,
        "mean_target_count": mean_count,
        "median_target_count": median_count,
        "maximum_target_count": maximum_count,
        "total_evaluation_targets": total_targets,
        "total_moving_evaluation_targets": total_moving,
        "moving_target_fraction": moving_fraction,
        "target_count_per_frame": target_counts,
        "moving_target_count_per_frame": moving_counts,
        "quadrant_target_count_per_frame": quadrant_frames,
        "mean_quadrant_target_count": mean_quadrants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a fixed-world ActiveView grid dataset")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    collect_fixed_grid(
        args.config,
        overwrite=args.overwrite,
        duration_s=args.duration_s,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
