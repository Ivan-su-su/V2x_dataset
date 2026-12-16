"""SensorRig opt-in intensity dropoff; no CARLA installation needed."""
from types import SimpleNamespace
import pytest
from active_view_v0.sensors import SensorRig


class Blueprint:
    def __init__(self):
        self.values = {"dropoff_zero_intensity": "0.4", "dropoff_intensity_limit": "0.8",
                       "dropoff_general_rate": "0.45", "noise_stddev": "0.01",
                       "sensor_tick": "0.0"}

    def has_attribute(self, key):
        return key in self.values

    def set_attribute(self, key, value):
        self.values[key] = value


class World:
    def __init__(self, missing=False):
        self.missing = missing
        self.actors = []

    def get_blueprint_library(self):
        def find(name):
            bp = Blueprint()
            if self.missing:
                del bp.values["dropoff_zero_intensity"]
            return bp
        return SimpleNamespace(find=find)

    def spawn_actor(self, bp, transform, attach_to=None):
        actor = SimpleNamespace(attributes=dict(bp.values), listen=lambda callback: None)
        self.actors.append(actor)
        return actor


def test_opt_in_does_not_change_legacy_or_sensor_tick():
    rig = SensorRig(World(), .1)
    ground = rig.add_lidar("ego_lidar", None, {})
    active = rig.add_lidar("uav_lidar", None, {"dropoff_zero_intensity": 0.0})
    shadow = rig.add_lidar("uav_hover_lidar", None, {"dropoff_zero_intensity": 0.0, "sensor_tick": 0.0})
    assert ground.attributes["dropoff_zero_intensity"] == "0.4"
    assert active.attributes["dropoff_zero_intensity"] == shadow.attributes["dropoff_zero_intensity"] == "0.0"
    assert active.attributes["sensor_tick"] == "0.1" and shadow.attributes["sensor_tick"] == "0.0"
    for actor in (ground, active, shadow):
        assert actor.attributes["dropoff_general_rate"] == actor.attributes["noise_stddev"] == "0.0"
        assert actor.attributes["dropoff_intensity_limit"] == "0.8"


@pytest.mark.parametrize("bad", [-1, 1.1, float("nan"), float("inf")])
def test_invalid_dropoff_fails_before_spawn(bad):
    world = World()
    with pytest.raises(ValueError, match="dropoff_zero_intensity"):
        SensorRig(world, .1).add_lidar("uav_lidar", None, {"dropoff_zero_intensity": bad})
    assert not world.actors


def test_unsupported_explicit_attribute_fails_before_spawn():
    world = World(missing=True)
    with pytest.raises(RuntimeError, match="dropoff_zero_intensity"):
        SensorRig(world, .1).add_lidar("uav_lidar", None, {"dropoff_zero_intensity": 0.0})
    assert not world.actors
