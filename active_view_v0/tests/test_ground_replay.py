import json
from pathlib import Path

import pytest

from active_view_v0.ground_replay import GroundTrajectory, RecordedGroundScenario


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



class _FakeLocation:
    def __init__(self, *, x, y, z):
        self.x, self.y, self.z = x, y, z


class _FakeRotation:
    def __init__(self, *, roll, pitch, yaw):
        self.roll, self.pitch, self.yaw = roll, pitch, yaw


class _FakeTransform:
    def __init__(self, location, rotation):
        self.location, self.rotation = location, rotation


class _FakeBlueprint:
    def __init__(self, type_id):
        self.type_id = type_id
        self.attributes = {}

    def has_attribute(self, name):
        return name == "role_name"

    def set_attribute(self, name, value):
        self.attributes[name] = value


class _FakeBlueprintLibrary:
    def find(self, type_id):
        return _FakeBlueprint(type_id)


class _FakeExtent:
    x, y, z = 2.0, 1.0, 0.8


class _FakeBoundingBox:
    extent = _FakeExtent()


class _FakeActor:
    def __init__(self, actor_id, blueprint, transform):
        self.id = actor_id
        self.type_id = blueprint.type_id
        self.attributes = dict(blueprint.attributes)
        self.spawn_transform = transform
        self.transform = transform
        self.bounding_box = _FakeBoundingBox()
        self.simulate_physics = True
        self.destroyed = False

    def set_simulate_physics(self, enabled):
        self.simulate_physics = enabled

    def set_transform(self, transform):
        self.transform = transform

    def destroy(self):
        self.destroyed = True


class _FakeWorld:
    def __init__(self):
        self.actors = []
        self.next_id = 100

    def get_blueprint_library(self):
        return _FakeBlueprintLibrary()

    def try_spawn_actor(self, blueprint, transform):
        actor = _FakeActor(self.next_id, blueprint, transform)
        self.next_id += 1
        self.actors.append(actor)
        return actor

    def get_actor(self, actor_id):
        return next(actor for actor in self.actors if actor.id == actor_id)


class _FakeCommand:
    @staticmethod
    def ApplyTransform(actor_id, transform):
        return actor_id, transform


class _FakeCarla:
    Location = _FakeLocation
    Rotation = _FakeRotation
    Transform = _FakeTransform
    command = _FakeCommand


class _FakeResponse:
    error = None


class _FakeClient:
    def __init__(self, world):
        self.world = world

    def apply_batch_sync(self, commands, do_tick):
        for actor_id, transform in commands:
            self.world.get_actor(actor_id).transform = transform
        return [_FakeResponse() for _ in commands]


def test_recorded_scenario_spawns_and_moves_kinematic_actors(tmp_path):
    _write_run(tmp_path)
    trajectory = GroundTrajectory.load(tmp_path, expected_dt=0.1)
    world = _FakeWorld()
    scenario = RecordedGroundScenario(
        _FakeCarla,
        _FakeClient(world),
        world,
        trajectory,
        required_roles={"regional_ego", "regional_car3"},
    )

    scenario.setup()
    ego = scenario.ego
    assert len(scenario.actors) == 2
    assert all(not actor.simulate_physics for actor in scenario.actors)
    assert ego.spawn_transform.location.z == pytest.approx(0.25)
    assert ego.transform.location.z == pytest.approx(0.0)

    scenario.apply_frame(1)
    ego_state = next(item for item in scenario.actor_states() if item["role_name"] == "regional_ego")
    assert ego.transform.location.x == pytest.approx(1.0)
    assert ego_state["velocity"] == [5.0, 0.0, 0.0]

    scenario.close()
    assert all(actor.destroyed for actor in world.actors)

def test_runtime_map_and_timestep_must_match(tmp_path):
    _write_run(tmp_path)
    with pytest.raises(ValueError, match="does not match runtime dt"):
        GroundTrajectory.load(tmp_path, expected_dt=0.2)
    with pytest.raises(ValueError, match="does not match runtime map"):
        GroundTrajectory.load(tmp_path, expected_map="Town05")
    with pytest.raises(ValueError, match="scene requires 3"):
        GroundTrajectory.load(tmp_path, expected_frames=3)
