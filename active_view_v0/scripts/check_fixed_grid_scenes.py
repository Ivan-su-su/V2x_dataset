from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from active_view_v0.dataset_scene import PROJECT, resolve_scene
from active_view_v0.fixed_grid_layout import build_fixed_grid_layout
from active_view_v0.geometry import points_in_regional_roi
from active_view_v0.lane_traffic import (
    compress_route_segments,
    resolve_vehicle_route,
    route_junction_sequence,
)


def _distance(first: list[float], second: list[float]) -> float:
    return float(np.linalg.norm(np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)))


def _contains_in_order(actual: list[int], expected: list[int]) -> bool:
    position = 0
    for value in actual:
        if position < len(expected) and value == expected[position]:
            position += 1
    return position == len(expected)


def inspect_scene(scene_id: str, carla_map: Any) -> dict[str, Any]:
    scene = resolve_scene(scene_id, project=PROJECT)
    cfg = scene.config
    if cfg["collection"]["mode"] != "fixed_grid":
        raise ValueError(f"{scene_id}: collection.mode is not fixed_grid")
    if scene.frame_count != 600 or abs(float(scene.dt) - 0.1) > 1e-6:
        raise ValueError(f"{scene_id}: expected 600 frames at 10 Hz")

    layout = build_fixed_grid_layout(cfg)
    roi = layout["evaluation_roi"]
    vehicles = cfg["regional"]["lane_traffic"]["vehicles"]
    route_records = {}
    spawn_points = []
    ignored_roles = set(str(role) for role in cfg["scoring"].get("ignore_roles", []))

    for role, spec in vehicles.items():
        route = resolve_vehicle_route(carla_map, spec)
        if len(route) < 2:
            raise ValueError(f"{scene_id}/{role}: route contains fewer than two waypoints")
        positions = [
            [
                float(point.transform.location.x),
                float(point.transform.location.y),
                float(point.transform.location.z),
            ]
            for point in route
        ]
        route_length = sum(
            _distance(first, second)
            for first, second in zip(positions, positions[1:])
        )
        actual_junctions = route_junction_sequence(route)
        requested_start_distance = float(
            spec.get("start_distance_before_first_junction_m", 20.0)
        )
        resolved_start_distance = None
        expected_junctions = [int(value) for value in spec.get("route_junctions", [])]
        if expected_junctions:
            first_junction_index = next(
                (
                    index for index, waypoint in enumerate(route)
                    if bool(waypoint.is_junction)
                    and int(waypoint.get_junction().id) == expected_junctions[0]
                ),
                None,
            )
            if first_junction_index is None:
                raise ValueError(
                    f"{scene_id}/{role}: first required junction {expected_junctions[0]} is absent"
                )
            resolved_start_distance = sum(
                _distance(positions[index], positions[index + 1])
                for index in range(first_junction_index)
            )
            required_start_distance = max(requested_start_distance, 2.0)
            if abs(resolved_start_distance - required_start_distance) > 3.0:
                raise ValueError(
                    f"{scene_id}/{role}: requested {required_start_distance:.1f} m "
                    f"before first junction, resolved {resolved_start_distance:.1f} m"
                )
        if expected_junctions and not _contains_in_order(actual_junctions, expected_junctions):
            raise ValueError(
                f"{scene_id}/{role}: route did not traverse {expected_junctions}; "
                f"observed {actual_junctions}"
            )
        start_xyz = positions[0]
        road_id = int(route[0].road_id)
        lane_id = int(route[0].lane_id)
        spawn_points.append((role, start_xyz, road_id, lane_id))
        route_records[role] = {
            "group": spec["group"],
            "cohort": spec.get("cohort"),
            "road_id": road_id,
            "lane_id": lane_id,
            "is_scored_vehicle": spec["group"] == "side" and role not in ignored_roles,
            "is_target_vehicle": (
                spec["group"] == "side" and role not in ignored_roles
                and not role.startswith("regional_occluder_")
            ),
            "is_occluder_vehicle": role.startswith("regional_occluder_"),
            "start_world_xyz": start_xyz,
            "approach_index": spec.get("approach_index"),
            "requested_start_distance_before_first_junction_m": round(requested_start_distance, 2),
            "resolved_start_distance_before_first_junction_m": (
                round(resolved_start_distance, 2)
                if resolved_start_distance is not None else None
            ),
            "route_length_m": round(route_length, 2),
            "junction_sequence": actual_junctions,
            "required_junction_sequence": expected_junctions,
            "lane_segments": compress_route_segments(route),
            "route_points_in_roi_fraction": round(
                float(np.mean(points_in_regional_roi(np.asarray(positions), roi))),
                4,
            ),
        }

    spawn_gaps = []
    for index, (first_role, first_xyz, first_road, first_lane) in enumerate(spawn_points):
        for second_role, second_xyz, second_road, second_lane in spawn_points[index + 1:]:
            # Parallel adjacent lanes may legitimately be closer than 9 m.
            # Only same directed OpenDRIVE lanes need longitudinal separation.
            if (first_road, first_lane) != (second_road, second_lane):
                continue
            spawn_gaps.append({
                "first": first_role,
                "second": second_role,
                "road_id": first_road,
                "lane_id": first_lane,
                "distance_m": round(_distance(first_xyz, second_xyz), 3),
            })
    minimum_gap = min((item["distance_m"] for item in spawn_gaps), default=None)

    side_specs = {
        role: spec for role, spec in vehicles.items()
        if spec["group"] == "side"
    }
    target_specs = {
        role: spec for role, spec in side_specs.items()
        if role not in ignored_roles
    }
    occluder_roles = [
        role for role in side_specs if role.startswith("regional_occluder_")
    ]
    passenger_specs = {
        role: spec for role, spec in target_specs.items()
        if not role.startswith("regional_occluder_")
    }
    target_by_cohort = {
        cohort: sum(1 for spec in target_specs.values() if spec.get("cohort") == cohort)
        for cohort in ("A", "B", "C")
    }
    passenger_by_cohort = {
        cohort: sum(1 for spec in passenger_specs.values() if spec.get("cohort") == cohort)
        for cohort in ("A", "B", "C")
    }
    rsu_inside = all(bool(item["inside_evaluation_roi"]) for item in layout["rsus"])
    if not rsu_inside or not layout["uav_inside_evaluation_roi"]:
        raise ValueError(f"{scene_id}: one or more static sensors are outside the evaluation ROI")

    expected_sensors = len(cfg["scoring"]["base_sensors"]) + 1
    if expected_sensors != 7:
        raise ValueError(f"{scene_id}: expected 6 ground sensors plus one UAV LiDAR")

    return {
        "scene_id": scene_id,
        "map": str(carla_map.name),
        "frame_count": scene.frame_count,
        "frame_interval_s": float(scene.dt),
        "decision_ticks": int(scene.decision_ticks),
        "roi": {
            "center_world_xyz": layout["center_world_xyz"],
            "size_xy_m": layout["size_xy_m"],
            "world_aabb_xy": layout["world_aabb_xy"],
        },
        "rsus": layout["rsus"],
        "uav_initial_world_xyz": layout["uav_initial_world_xyz"],
        "sensor_count": expected_sensors,
        "target_vehicle_count": len(target_specs),
        "target_vehicle_count_by_cohort": target_by_cohort,
        "passenger_target_vehicle_count": len(passenger_specs),
        "passenger_target_vehicle_count_by_cohort": passenger_by_cohort,
        "occluder_vehicle_count": len(occluder_roles),
        "occluders_in_ground_truth": True,
        "total_side_traffic_count": len(side_specs),
        "density_gate": cfg["regional"].get("density_validation", {}),
        "minimum_spawn_gap_m": minimum_gap,
        "spawn_gap_check_passed": minimum_gap is None or minimum_gap >= 9.0,
        "spawn_gaps": spawn_gaps,
        "routes": route_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight the five Town05 fixed-grid scenes against a live CARLA map"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=[f"Town05/scene_{index:04d}" for index in range(33, 38)],
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(float(args.timeout))
    world = client.get_world()
    carla_map = world.get_map()
    if "Town05" not in str(carla_map.name):
        raise RuntimeError(
            f"CARLA must have Town05 loaded before preflight; current map is {carla_map.name}"
        )

    try:
        opendrive_sha256 = hashlib.sha256(
            carla_map.to_opendrive().encode("utf-8")
        ).hexdigest()
    except Exception:
        opendrive_sha256 = None

    results = []
    errors = []
    for scene_id in args.scenes:
        try:
            results.append(inspect_scene(scene_id, carla_map))
        except Exception as error:
            errors.append({
                "scene_id": scene_id,
                "error": f"{type(error).__name__}: {error}",
            })

    summary = {
        "ok": not errors and all(item["spawn_gap_check_passed"] for item in results),
        "map": str(carla_map.name),
        "server_version": client.get_server_version(),
        "opendrive_sha256": opendrive_sha256,
        "checked_scenes": len(results),
        "failed_scenes": len(errors),
        "scenes": results,
        "errors": errors,
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered, flush=True)
    if args.output is not None:
        output = args.output if args.output.is_absolute() else PROJECT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
