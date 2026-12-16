from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from active_view_v0.regional_collector import (
    _recorded_candidate_name,
    _spawn_regional_rig,
)
from active_view_v0.sensor_contract import available_candidate_sensor_names


def _grid():
    return [
        {
            "name": f"uav_r{row}_c{col}",
            "location": [float(row * 10), float(col * 10), 40.0],
        }
        for row in range(5)
        for col in range(5)
    ]


def test_compact_collection_retains_only_the_central_fixed_candidate():
    grid = _grid()
    cfg = {"regional": {"uav_modes": {"initial_candidate": "uav_r2_c2"}}}
    assert _recorded_candidate_name(grid, cfg) == "uav_r2_c2"


def test_compact_collection_rejects_noncentral_5x5_reference():
    grid = _grid()
    cfg = {"regional": {"uav_modes": {"initial_candidate": "uav_r1_c1"}}}
    with pytest.raises(ValueError, match="retains only uav_r2_c2"):
        _recorded_candidate_name(grid, cfg)


def test_regional_rig_spawns_exactly_seven_lidar_streams(monkeypatch):
    class Location:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Rotation:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Transform:
        def __init__(self, location, rotation):
            self.location = location
            self.rotation = rotation

    monkeypatch.setitem(
        sys.modules,
        "carla",
        SimpleNamespace(Location=Location, Rotation=Rotation, Transform=Transform),
    )

    class Rig:
        def __init__(self):
            self.names = []

        def add_lidar(self, name, transform, attributes, attach_to=None):
            self.names.append(name)

    scenario = SimpleNamespace(
        routes={
            "regional_ego": SimpleNamespace(actor=object()),
            "regional_car3": SimpleNamespace(actor=object()),
        }
    )
    cfg = {
        "sensors": {
            "vehicle_lidar": {
                "mount": {"x": 0.0, "y": 0.0, "z": 2.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}
            },
            "rsu_lidar": {},
            "uav_lidar": {},
        },
        "regional": {
            "agent_sensors": {
                "regional_ego": "ego_lidar",
                "regional_car3": "cav2_lidar",
            },
            "uav_modes": {"initial_candidate": "uav_r2_c2"},
            "save_overhead_rgb": False,
        },
    }
    modes = {
        "hover": "uav_mode_hover_lidar",
        "tracking": "uav_mode_tracking_lidar",
        "patrol": "uav_mode_patrol_lidar",
    }
    rig = Rig()
    _spawn_regional_rig(rig, scenario, [0.0, 0.0, 7.0], _grid(), cfg, mode_sensor_names=modes)

    assert set(rig.names) == {
        "ego_lidar",
        "cav2_lidar",
        "rsu_lidar",
        "uav_r2_c2",
        "uav_mode_hover_lidar",
        "uav_mode_tracking_lidar",
        "uav_mode_patrol_lidar",
    }
    assert len(rig.names) == 7


def test_available_candidate_sensor_names_supports_compact_and_legacy_runs():
    full = [f"uav_r{row}_c{col}" for row in range(5) for col in range(5)]
    compact = {
        "candidate_sensor_names": full,
        "available_candidate_sensor_names": ["uav_r2_c2"],
    }
    assert available_candidate_sensor_names(compact) == ["uav_r2_c2"]
    assert available_candidate_sensor_names({"candidate_sensor_names": full}) == full


def test_available_candidate_sensor_names_rejects_invalid_metadata():
    with pytest.raises(ValueError, match="outside candidate_sensor_names"):
        available_candidate_sensor_names({
            "candidate_sensor_names": ["uav_r2_c2"],
            "available_candidate_sensor_names": ["uav_r0_c0"],
        })
