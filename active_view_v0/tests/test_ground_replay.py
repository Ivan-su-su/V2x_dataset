import json
from pathlib import Path

import pytest

from active_view_v0.ground_replay import GroundTrajectory


def _actor(actor_id, role):
    return {
        "actor_id": actor_id,
        "track_id": actor_id,
        "type_id": "vehicle.tesla.model3",
        "role_name": role,
        "location": [float(actor_id), 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0],
        "velocity": [5.0, 0.0, 0.0],
        "bbox_extent": [2.0, 1.0, 0.8],
    }


def _write_run(root: Path, *, source_field="ground_actors", omit_actor=None):
    (root / "frames" / "000000").mkdir(parents=True)
    (root / "frames" / "000001").mkdir(parents=True)
    metadata = {
        "map": "Carla/Maps/Town03",
        "fixed_delta_seconds": 0.1,
        "frame_interval_s": 0.1,
        "scenario": {"owned_actor_ids": [1, 2]},
    }
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    manifest = []
    for index in range(2):
        actors = [_actor(1, "regional_ego"), _actor(2, "regional_car3")]
        if omit_actor is not None:
            actors = [item for item in actors if item["actor_id"] != omit_actor]
        frame = {
            "keyframe_index": index,
            "carla_frame": 101 + index,
            "elapsed_s": index * 0.1,
            "gt": [{"actor_id": 2}],
            source_field: actors if source_field == "ground_actors" else {
                item["role_name"]: item for item in actors
            },
        }
        relative = f"frames/{index:06d}"
        (root / relative / "frame.json").write_text(json.dumps(frame), encoding="utf-8")
        manifest.append({
            "keyframe_index": index,
            "carla_frame": 101 + index,
            "elapsed_s": index * 0.1,
            "path": relative,
        })
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(item) for item in manifest) + "\n",
        encoding="utf-8",
    )


def test_loads_complete_ground_trajectory(tmp_path):
    _write_run(tmp_path)
    trajectory = GroundTrajectory.load(
        tmp_path,
        expected_dt=0.1,
        expected_map="Town03",
        required_roles={"regional_ego", "regional_car3"},
    )
    assert trajectory.frame_count == 2
    assert trajectory.actor_count == 2
    assert trajectory.source_field == "ground_actors"
    assert trajectory.frames[1][2].location == (2.0, 0.0, 0.0)


def test_legacy_sensing_agents_are_accepted_when_complete(tmp_path):
    _write_run(tmp_path, source_field="sensing_agents")
    trajectory = GroundTrajectory.load(tmp_path, expected_dt=0.1)
    assert trajectory.source_field == "sensing_agents"
    assert trajectory.actor_ids == frozenset({1, 2})


def test_legacy_sensing_agents_must_cover_owned_actors(tmp_path):
    _write_run(tmp_path, source_field="sensing_agents", omit_actor=2)
    with pytest.raises(ValueError, match="does not cover every scenario-owned actor"):
        GroundTrajectory.load(tmp_path)


def test_gt_actor_without_replay_pose_is_rejected(tmp_path):
    _write_run(tmp_path, source_field="ground_actors", omit_actor=2)
    metadata_path = tmp_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["scenario"]["owned_actor_ids"] = [1]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="GT actors have no replay trajectory"):
        GroundTrajectory.load(tmp_path)


def test_runtime_map_and_timestep_must_match(tmp_path):
    _write_run(tmp_path)
    with pytest.raises(ValueError, match="does not match runtime dt"):
        GroundTrajectory.load(tmp_path, expected_dt=0.2)
    with pytest.raises(ValueError, match="does not match runtime map"):
        GroundTrajectory.load(tmp_path, expected_map="Town05")
    with pytest.raises(ValueError, match="scene requires 3"):
        GroundTrajectory.load(tmp_path, expected_frames=3)
