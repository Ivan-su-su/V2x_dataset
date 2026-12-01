"""Validated per-frame ground-actor trajectories for live-sensor CARLA replay."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ActorPose:
    recorded_id: int
    role_name: str
    type_id: str
    location: tuple[float, float, float]
    rotation: tuple[float, float, float]
    velocity: tuple[float, float, float]
    bbox_extent: tuple[float, float, float]

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "ActorPose":
        def vector(name: str, length: int = 3) -> tuple[float, ...]:
            value = record.get(name)
            if not isinstance(value, (list, tuple)) or len(value) != length:
                raise ValueError(f"ground actor field {name!r} must contain {length} values")
            result = tuple(float(item) for item in value)
            if not all(math.isfinite(item) for item in result):
                raise ValueError(f"ground actor field {name!r} contains non-finite values")
            return result

        actor_id = int(record["actor_id"])
        type_id = str(record["type_id"])
        if actor_id < 0 or not type_id:
            raise ValueError("ground actor needs a nonnegative actor_id and type_id")
        extent = vector("bbox_extent")
        if any(item <= 0 for item in extent):
            raise ValueError(f"ground actor {actor_id} has a non-positive bounding-box extent")
        return cls(
            recorded_id=actor_id,
            role_name=str(record.get("role_name", "")),
            type_id=type_id,
            location=vector("location"),
            rotation=vector("rotation"),
            velocity=vector("velocity"),
            bbox_extent=extent,
        )


@dataclass(frozen=True)
class GroundTrajectory:
    run_dir: Path
    map_name: str
    interval_s: float
    frames: tuple[dict[int, ActorPose], ...]
    source_field: str
    owned_actor_ids: frozenset[int]

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def actor_ids(self) -> frozenset[int]:
        return frozenset(self.frames[0])

    @property
    def actor_count(self) -> int:
        return len(self.actor_ids)

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(sorted({pose.role_name for pose in self.frames[0].values() if pose.role_name}))

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "map": self.map_name,
            "frames": self.frame_count,
            "interval_s": self.interval_s,
            "actors": self.actor_count,
            "roles": list(self.roles),
            "source_field": self.source_field,
            "legacy_sensing_agents_fallback": self.source_field == "sensing_agents",
        }

    @classmethod
    def load(
        cls,
        run_dir: str | Path,
        *,
        expected_dt: float | None = None,
        expected_map: str | None = None,
        expected_frames: int | None = None,
        required_roles: Iterable[str] = (),
    ) -> "GroundTrajectory":
        run_dir = Path(run_dir).expanduser().resolve()
        metadata_path = run_dir / "metadata.json"
        manifest_path = run_dir / "manifest.jsonl"
        if not metadata_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"ground replay requires metadata.json and manifest.jsonl under {run_dir}"
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        map_name = str(metadata.get("map", ""))
        interval_s = float(
            metadata.get(
                "frame_interval_s",
                metadata.get("keyframe_interval_s", metadata.get("fixed_delta_seconds", 0.0)),
            )
        )
        if not map_name or not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("recording metadata must contain a map and positive frame interval")
        if expected_dt is not None and not math.isclose(
            interval_s, float(expected_dt), rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError(
                f"recording interval {interval_s:.6f}s does not match runtime dt "
                f"{float(expected_dt):.6f}s"
            )
        if expected_map is not None:
            recorded_map = _map_leaf(map_name)
            runtime_map = _map_leaf(str(expected_map))
            if recorded_map != runtime_map:
                raise ValueError(
                    f"recording map {recorded_map!r} does not match runtime map {runtime_map!r}"
                )

        manifest = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(manifest) < 2:
            raise ValueError(f"ground replay needs at least two recorded frames, found {len(manifest)}")
        if expected_frames is not None and len(manifest) != int(expected_frames):
            raise ValueError(
                f"recording has {len(manifest)} frames but the scene requires {int(expected_frames)}"
            )

        scenario_meta = metadata.get("scenario", {})
        owned_ids = frozenset(int(value) for value in scenario_meta.get("owned_actor_ids", []))
        required_roles = frozenset(str(role) for role in required_roles)
        frames: list[dict[int, ActorPose]] = []
        source_field: str | None = None
        expected_actor_ids: frozenset[int] | None = None
        expected_identity: dict[int, tuple[str, str]] = {}
        previous_carla_frame: int | None = None

        for expected_index, item in enumerate(manifest):
            frame_index = int(item.get("keyframe_index", -1))
            if frame_index != expected_index:
                raise ValueError(
                    f"manifest frame order is not contiguous: expected {expected_index}, got {frame_index}"
                )
            relative_path = Path(str(item["path"]))
            frame_dir = (run_dir / relative_path).resolve()
            if run_dir not in frame_dir.parents:
                raise ValueError(f"manifest frame path escapes the run directory: {relative_path}")
            frame_path = frame_dir / "frame.json"
            if not frame_path.is_file():
                raise FileNotFoundError(f"missing recorded frame: {frame_path}")
            frame_record = json.loads(frame_path.read_text(encoding="utf-8"))
            recorded_index = int(frame_record.get("keyframe_index", frame_index))
            if recorded_index != frame_index:
                raise ValueError(
                    f"frame.json index {recorded_index} disagrees with manifest index {frame_index}"
                )
            manifest_carla_frame = item.get("carla_frame")
            frame_carla_frame = frame_record.get("carla_frame")
            if (
                manifest_carla_frame is not None
                and frame_carla_frame is not None
                and int(manifest_carla_frame) != int(frame_carla_frame)
            ):
                raise ValueError(f"CARLA frame ID disagrees between manifest and frame.json at {frame_index}")

            elapsed_s = float(item["elapsed_s"])
            frame_elapsed_s = float(frame_record.get("elapsed_s", elapsed_s))
            expected_elapsed_s = expected_index * interval_s
            if not math.isclose(elapsed_s, expected_elapsed_s, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(
                    f"manifest time drift at frame {expected_index}: "
                    f"{elapsed_s:.6f}s != {expected_elapsed_s:.6f}s"
                )
            if not math.isclose(frame_elapsed_s, elapsed_s, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"frame.json time disagrees with manifest at frame {expected_index}")

            carla_frame = frame_record.get("carla_frame", item.get("carla_frame"))
            if carla_frame is not None:
                carla_frame = int(carla_frame)
                if previous_carla_frame is not None and carla_frame != previous_carla_frame + 1:
                    raise ValueError(
                        f"CARLA frame IDs are not contiguous at recording frame {expected_index}: "
                        f"{previous_carla_frame} -> {carla_frame}"
                    )
                previous_carla_frame = carla_frame

            raw_records = frame_record.get("ground_actors")
            field_name = "ground_actors"
            if raw_records is None:
                raw_records = frame_record.get("sensing_agents")
                field_name = "sensing_agents"
            if isinstance(raw_records, dict):
                raw_records = list(raw_records.values())
            if not isinstance(raw_records, list) or not raw_records:
                raise ValueError(
                    f"frame {expected_index} has no ground_actors or sensing_agents trajectory records"
                )
            if source_field is None:
                source_field = field_name
            elif source_field != field_name:
                raise ValueError("recording mixes ground_actors and sensing_agents trajectory formats")

            poses: dict[int, ActorPose] = {}
            for raw_record in raw_records:
                pose = ActorPose.from_record(raw_record)
                if pose.recorded_id in poses:
                    raise ValueError(
                        f"duplicate recorded actor ID {pose.recorded_id} at frame {expected_index}"
                    )
                poses[pose.recorded_id] = pose

            actor_ids = frozenset(poses)
            if expected_actor_ids is None:
                expected_actor_ids = actor_ids
                if source_field == "sensing_agents" and owned_ids and actor_ids != owned_ids:
                    missing = sorted(owned_ids - actor_ids)
                    extra = sorted(actor_ids - owned_ids)
                    raise ValueError(
                        "legacy sensing_agents does not cover every scenario-owned actor; "
                        f"missing IDs={missing}, extra IDs={extra}. Recollect with ground_actors enabled."
                    )
                if source_field == "ground_actors" and owned_ids and not owned_ids.issubset(actor_ids):
                    missing = sorted(owned_ids - actor_ids)
                    raise ValueError(
                        f"ground_actors is missing scenario-owned actor IDs: {missing}"
                    )
                roles = {pose.role_name for pose in poses.values() if pose.role_name}
                missing_roles = sorted(required_roles - roles)
                if missing_roles:
                    raise ValueError(f"ground trajectory is missing required sensor roles: {missing_roles}")
            elif actor_ids != expected_actor_ids:
                missing = sorted(expected_actor_ids - actor_ids)
                added = sorted(actor_ids - expected_actor_ids)
                raise ValueError(
                    f"ground actor inventory changes at frame {expected_index}: "
                    f"missing IDs={missing}, added IDs={added}"
                )

            for actor_id, pose in poses.items():
                identity = (pose.role_name, pose.type_id)
                if actor_id in expected_identity and expected_identity[actor_id] != identity:
                    raise ValueError(
                        f"actor identity changed for recorded ID {actor_id} at frame {expected_index}"
                    )
                expected_identity[actor_id] = identity

            gt_ids = {
                int(record["actor_id"])
                for record in frame_record.get("gt", [])
                if "actor_id" in record
            }
            missing_gt = sorted(gt_ids - actor_ids)
            if missing_gt:
                raise ValueError(
                    f"GT actors have no replay trajectory at frame {expected_index}: {missing_gt}. "
                    "Recollect with complete ground_actors."
                )
            frames.append(poses)

        assert source_field is not None
        return cls(
            run_dir=run_dir,
            map_name=map_name,
            interval_s=interval_s,
            frames=tuple(frames),
            source_field=source_field,
            owned_actor_ids=owned_ids,
        )


class RecordedGroundScenario:
    """Spawn recorded ground actors once and place them at each recorded tick."""

    def __init__(
        self,
        carla: Any,
        client: Any,
        world: Any,
        trajectory: GroundTrajectory,
        required_roles: Iterable[str],
    ) -> None:
        from types import SimpleNamespace

        self.carla = carla
        self.client = client
        self.world = world
        self.trajectory = trajectory
        self.required_roles = frozenset(str(role) for role in required_roles)
        self.actors: list[Any] = []
        self.routes: dict[str, Any] = {}
        self._actor_by_recorded_id: dict[int, Any] = {}
        self._current_frame_index = 0
        self._current_records = trajectory.frames[0]
        self._route_wrapper = SimpleNamespace

    @property
    def ego(self) -> Any:
        try:
            return self.routes["regional_ego"].actor
        except KeyError as error:
            raise RuntimeError("recorded trajectory has no regional_ego actor") from error

    def setup(self) -> None:
        blueprint_library = self.world.get_blueprint_library()
        required_role_actor_ids: dict[str, int] = {}
        try:
            for recorded_id, pose in self.trajectory.frames[0].items():
                try:
                    blueprint = blueprint_library.find(pose.type_id)
                except Exception as error:
                    raise RuntimeError(
                        f"CARLA blueprint {pose.type_id!r} is unavailable for role "
                        f"{pose.role_name!r}"
                    ) from error
                if pose.role_name and blueprint.has_attribute("role_name"):
                    blueprint.set_attribute("role_name", pose.role_name)
                recorded_transform = self._transform(pose)
                spawn_z_offset_m = 0.25 if pose.type_id.startswith("vehicle.") else 0.0
                spawn_transform = self._transform(pose, z_offset_m=spawn_z_offset_m)
                actor = self.world.try_spawn_actor(blueprint, spawn_transform)
                if actor is None:
                    spawn_location = (
                        pose.location[0],
                        pose.location[1],
                        pose.location[2] + spawn_z_offset_m,
                    )
                    raise RuntimeError(
                        f"could not spawn replay actor role={pose.role_name!r} "
                        f"type={pose.type_id!r} at spawn_location={spawn_location}; "
                        f"recorded_location={pose.location}"
                    )
                actual_extent = actor.bounding_box.extent
                actual_extent_values = (
                    float(actual_extent.x),
                    float(actual_extent.y),
                    float(actual_extent.z),
                )
                if any(
                    not math.isclose(actual, recorded, rel_tol=0.0, abs_tol=0.05)
                    for actual, recorded in zip(actual_extent_values, pose.bbox_extent)
                ):
                    actor.destroy()
                    raise RuntimeError(
                        f"replay actor bounding box differs from recording for "
                        f"role={pose.role_name!r}: live={actual_extent_values}, "
                        f"recorded={pose.bbox_extent}"
                    )
                actor.set_simulate_physics(False)
                actor.set_transform(recorded_transform)
                self.actors.append(actor)
                self._actor_by_recorded_id[recorded_id] = actor

                if pose.role_name:
                    if pose.role_name in self.routes and pose.role_name in self.required_roles:
                        raise ValueError(
                            f"required sensor role {pose.role_name!r} is not unique in the recording"
                        )
                    if pose.role_name not in self.routes:
                        self.routes[pose.role_name] = self._route_wrapper(actor=actor)

                    if pose.role_name in self.required_roles:
                        required_role_actor_ids[pose.role_name] = recorded_id

            missing_roles = sorted(self.required_roles - set(required_role_actor_ids))
            if missing_roles:
                raise RuntimeError(f"recorded trajectory is missing required sensor roles: {missing_roles}")
        except Exception:
            self.close()
            raise

    def _transform(self, pose: ActorPose, *, z_offset_m: float = 0.0) -> Any:
        return self.carla.Transform(
            self.carla.Location(
                x=pose.location[0],
                y=pose.location[1],
                z=pose.location[2] + float(z_offset_m),
            ),
            self.carla.Rotation(
                roll=pose.rotation[0],
                pitch=pose.rotation[1],
                yaw=pose.rotation[2],
            ),
        )

    def apply_frame(self, index: int) -> None:
        if index < 0 or index >= self.trajectory.frame_count:
            raise IndexError(
                f"replay frame {index} is outside [0, {self.trajectory.frame_count - 1}]"
            )
        records = self.trajectory.frames[index]
        if frozenset(records) != self.trajectory.actor_ids:
            raise RuntimeError(f"ground actor inventory changed at replay frame {index}")

        commands = [
            self.carla.command.ApplyTransform(
                self._actor_by_recorded_id[recorded_id].id,
                self._transform(pose),
            )
            for recorded_id, pose in records.items()
        ]
        responses = self.client.apply_batch_sync(commands, False)
        if len(responses) != len(commands):
            raise RuntimeError(
                f"CARLA returned {len(responses)} responses for {len(commands)} replay transforms"
            )
        failures = [
            str(response.error)
            for response in responses
            if getattr(response, "error", None)
        ]
        if failures:
            raise RuntimeError(
                f"CARLA failed to apply recorded ground transforms at frame {index}: "
                + "; ".join(failures)
            )
        self._current_frame_index = index
        self._current_records = records

    def actor_states(self) -> list[dict[str, Any]]:
        states = []
        for recorded_id, pose in self._current_records.items():
            actor = self._actor_by_recorded_id[recorded_id]
            states.append(
                {
                    "actor_id": int(actor.id),
                    "track_id": int(actor.id),
                    "type_id": pose.type_id,
                    "role_name": pose.role_name,
                    "location": list(pose.location),
                    "rotation": list(pose.rotation),
                    "velocity": list(pose.velocity),
                    "bbox_extent": list(pose.bbox_extent),
                }
            )
        return states

    def fixed_signal_metadata(self) -> list[dict[str, Any]]:
        return []

    def fixed_signal_states(self) -> list[dict[str, Any]]:
        return []

    def native_signal_states(self) -> list[dict[str, Any]]:
        lights = self.world.get_actors().filter("traffic.traffic_light")
        return [
            {
                "traffic_light_id": int(light.id),
                "junction": None,
                "phase": "native",
                "actual_state": str(light.get_state()).split(".")[-1],
                "expected_state": None,
            }
            for light in lights
        ]

    def apply_fixed_signal_plan(self, elapsed_s: float = 0.0) -> None:
        return None

    def assert_fixed_signal_plan(self, elapsed_s: float = 0.0) -> None:
        return None

    def release_fixed_signal_plan(self) -> None:
        return None

    def metadata(self) -> dict[str, Any]:
        return {
            "ground_motion_mode": "recorded_open_loop",
            "trajectory": self.trajectory.summary,
        }

    def close(self) -> None:
        for actor in reversed(self.actors):
            try:
                actor.destroy()
            except Exception:
                pass
        self.actors.clear()
        self.routes.clear()
        self._actor_by_recorded_id.clear()


def _map_leaf(value: str) -> str:
    name = value.rstrip("/").rsplit("/", 1)[-1]
    return name[:-4] if name.endswith("_Opt") else name


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a recorded Open-loop Ground trajectory")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--map", dest="map_name", default=None)
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args()
    trajectory = GroundTrajectory.load(
        args.run_dir,
        expected_dt=args.dt,
        expected_map=args.map_name,
        expected_frames=args.frames,
    )
    print(json.dumps(trajectory.summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
