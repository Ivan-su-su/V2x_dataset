import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from active_view_v0.config import load_config, validate_config
from active_view_v0.dataset_scene import (
    PROJECT, _overlay, data_root, fixed_grid_output, resolve_scene,
)
from active_view_v0.fixed_grid_collector import summarize_fixed_grid_health
from active_view_v0.fixed_grid_layout import build_fixed_grid_layout
from active_view_v0.lane_traffic import (
    compress_route_segments,
    resolve_junction_route,
    route_junction_sequence,
    validate_lane_traffic,
)
from active_view_v0.regional_scenario import (
    RegionalIntersectionScenario,
    _fixed_grid_spawn_limits,
    _spawn_route_candidates,
)


def _fixed_grid_config():
    cfg = load_config(PROJECT / "configs/town05_60s.yaml", validate=False)
    cfg["collection"] = {"mode": "fixed_grid"}
    cfg["fixed_grid"] = {
        "center_world_xyz": [-78.0, 0.0, 0.0],
        "size_xy_m": [300.0, 300.0],
        "yaw_deg": 0.0,
        "rsus": [
            {"name": "rsu_lidar", "world_xyz": [-202.818, 12.376, 7.0]},
            {"name": "rsu2_lidar", "world_xyz": [-201.019, -78.410, 7.055]},
            {"name": "rsu3_lidar", "world_xyz": [41.795, -12.680, 7.0]},
        ],
    }
    cfg["dataset"] = {
        "schema_version": 1,
        "scene_id": "Town05/scene_0028",
        "family_id": "town05_fixed_grid",
        "uav_initial_world_xyz": [-78.0, 0.0, 40.0],
    }
    cfg["regional"]["density_validation"].update({
        "minimum_targets_per_frame": 30,
        "maximum_targets_per_frame": 40,
        "target_band_min_fraction": 0.8,
        "target_median_band": [34, 36],
    })
    cfg["regional"]["junction_1_id"] = 838
    cfg["regional"]["junction_2_id"] = 1574
    cfg["regional"]["agent_sensors"] = {
        "regional_ego": "ego_lidar",
        "regional_car2": "cav2_lidar",
        "regional_car3": "cav3_lidar",
    }
    cfg["regional"]["lane_traffic"] = {
        "junction_ids": [838, 979, 1574],
        "layout": {
            "grid_center_world_xyz": [-78.0, 0.0, 0.0],
            "rsu_world_xyz": [-202.818, 12.376, 7.0],
        },
        "vehicles": {
            "regional_ego": {
                "speed_mps": 6.0,
                "group": "ego",
                "lanes": [[1, -1, 0.0, 10.0]],
            },
            "regional_car2": {
                "speed_mps": 6.0,
                "group": "car2",
                "lanes": [[2, -1, 0.0, 10.0]],
            },
            "regional_car3": {
                "speed_mps": 6.0,
                "group": "car2",
                "lanes": [[3, -1, 0.0, 10.0]],
            },
            "regional_target_01": {
                "speed_mps": 5.0,
                "group": "with",
                "lanes": [[4, -1, 0.0, 10.0]],
            },
        },
    }
    cfg["scoring"]["roi_mode"] = "regional_fixed"
    cfg["scoring"]["regional_roi"]["forward_m"] = [-150.0, 150.0]
    cfg["scoring"]["regional_roi"]["right_m"] = [-150.0, 150.0]
    cfg["scoring"]["base_sensors"] = [
        "ego_lidar",
        "cav2_lidar",
        "cav3_lidar",
        "rsu_lidar",
        "rsu2_lidar",
        "rsu3_lidar",
    ]
    cfg["scoring"]["ignore_roles"] = [
        "regional_ego",
        "regional_car2",
        "regional_car3",
    ]
    return cfg


def test_fixed_grid_layout_uses_the_declared_world_rectangle():
    layout = build_fixed_grid_layout(_fixed_grid_config())

    corners = np.asarray(layout["corners_world"])
    assert np.allclose(corners[:, :2].min(axis=0), [-228.0, -150.0])
    assert np.allclose(corners[:, :2].max(axis=0), [72.0, 150.0])
    assert layout["center_world_xyz"] == [-78.0, 0.0, 0.0]
    assert layout["size_xy_m"] == [300.0, 300.0]
    assert len(layout["rsus"]) == 3
    assert all(item["inside_evaluation_roi"] for item in layout["rsus"])
    assert layout["uav_inside_evaluation_roi"]


def test_fixed_grid_mode_validates_dynamic_cav_and_rsu_sensor_lists():
    cfg = _fixed_grid_config()
    validate_config(cfg)

    cfg["scoring"]["base_sensors"].remove("rsu3_lidar")
    with pytest.raises(ValueError, match="base_sensors"):
        validate_config(cfg)


def test_legacy_configs_keep_the_ego_centric_default():
    cfg = load_config(PROJECT / "configs/dense_dynamic_town03_40s.yaml")
    assert cfg["collection"]["mode"] == "ego_centric"


def test_fixed_grid_health_checks_full_region_gt_density_and_quadrants():
    frame = [
        {"bbox_center_regional": [-20.0, -20.0, 0.0]},
        {"bbox_center_regional": [-10.0, 20.0, 0.0]},
        {"bbox_center_regional": [10.0, -20.0, 0.0]},
        {"bbox_center_regional": [20.0, 20.0, 0.0]},
    ] * 8 + [
        {"bbox_center_regional": [0.0, 0.0, 0.0]},
        {"bbox_center_regional": [1.0, 1.0, 0.0]},
        {"bbox_center_regional": [-1.0, -1.0, 0.0]},
    ]
    result = summarize_fixed_grid_health(
        [frame, frame[:-1], frame + [{"bbox_center_regional": [1.0, 1.0, 0.0]}]],
        [30, 29, 31],
        {
            "minimum_targets_per_frame": 30,
            "maximum_targets_per_frame": 40,
            "target_band_min_fraction": 0.8,
            "target_median_band": [34, 36],
        },
    )

    assert result["passed"]
    assert result["median_target_count"] == 35.0
    assert result["observed_target_band_fraction"] == 1.0
    assert set(result["mean_quadrant_target_count"]) == {
        "forward_negative_right_negative",
        "forward_negative_right_positive",
        "forward_positive_right_negative",
        "forward_positive_right_positive",
    }


def test_scene_overlay_replaces_the_complete_cav_sensor_mapping():
    cfg = {
        "regional": {
            "agent_sensors": {
                "regional_ego": "ego_lidar",
                "regional_car3": "cav2_lidar",
            }
        }
    }
    _overlay(cfg, {
        "regional": {
            "agent_sensors": {
                "regional_ego": "ego_lidar",
                "regional_car2": "cav2_lidar",
                "regional_car3": "cav3_lidar",
            }
        }
    })
    assert cfg["regional"]["agent_sensors"] == {
        "regional_ego": "ego_lidar",
        "regional_car2": "cav2_lidar",
        "regional_car3": "cav3_lidar",
    }


def test_fixed_grid_scene_descriptor_resolves_with_legacy_scene_base(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "town05_60s.yaml").write_bytes(
        (PROJECT / "configs/town05_60s.yaml").read_bytes()
    )
    descriptor = tmp_path / "scenes/Town05/scene_0028/config/scene.yaml"
    descriptor.parent.mkdir(parents=True)
    descriptor.write_text(yaml.safe_dump({
        "schema_version": 1,
        "scene_id": "Town05/scene_0028",
        "family_id": "town05_fixed_grid",
        "baseline_yaml": "../../../../configs/town05_60s.yaml",
        "uav_initial_world_xyz": [-78.0, 0.0, 40.0],
        "overrides": {
            "collection": {"mode": "fixed_grid"},
            "fixed_grid": {
                "center_world_xyz": [-78.0, 0.0, 0.0],
                "size_xy_m": [300.0, 300.0],
                "yaw_deg": 0.0,
                "rsus": [
                    {"name": "rsu_lidar", "world_xyz": [-202.818, 12.376, 7.0]},
                    {"name": "rsu2_lidar", "world_xyz": [-201.019, -78.410, 7.055]},
                    {"name": "rsu3_lidar", "world_xyz": [41.795, -12.680, 7.0]},
                ],
            },
            "regional": {
                "junction_1_id": 838,
                "junction_2_id": 1574,
                "agent_sensors": {
                    "regional_ego": "ego_lidar",
                    "regional_car2": "cav2_lidar",
                    "regional_car3": "cav3_lidar",
                },
                "tracked_roles": ["regional_ego", "regional_car2", "regional_car3"],
                "density_validation": {
                    "minimum_targets_per_frame": 30,
                    "maximum_targets_per_frame": 40,
                    "target_band_min_fraction": 0.8,
                    "target_median_band": [34, 36],
                },
                "lane_traffic": {
                    "layout": {
                        "grid_center_world_xyz": [-78.0, 0.0, 0.0],
                        "rsu_world_xyz": [-202.818, 12.376, 7.0],
                    },
                    "junction_ids": [838, 979, 1574],
                    "vehicles": {
                        "regional_ego": {
                            "speed_mps": 6.0,
                            "group": "ego",
                            "lanes": [[1, -1, 0.0, 10.0]],
                        },
                        "regional_car2": {
                            "speed_mps": 6.0,
                            "group": "car2",
                            "lanes": [[2, -1, 0.0, 10.0]],
                        },
                        "regional_car3": {
                            "speed_mps": 6.0,
                            "group": "car2",
                            "lanes": [[3, -1, 0.0, 10.0]],
                        },
                        "regional_target_01": {
                            "speed_mps": 5.0,
                            "group": "with",
                            "lanes": [[4, -1, 0.0, 10.0]],
                        },
                    },
                },
            },
            "scoring": {
                "roi_mode": "regional_fixed",
                "regional_roi": {
                    "forward_m": [-150.0, 150.0],
                    "right_m": [-150.0, 150.0],
                },
                "base_sensors": [
                    "ego_lidar", "cav2_lidar", "cav3_lidar",
                    "rsu_lidar", "rsu2_lidar", "rsu3_lidar",
                ],
                "ignore_roles": [
                    "regional_ego", "regional_car2", "regional_car3",
                ],
            },
        },
    }, allow_unicode=True), encoding="utf-8")

    scene = resolve_scene("Town05/scene_0028", project=tmp_path)
    assert scene.config["collection"]["mode"] == "fixed_grid"
    assert scene.frame_count == 600
    assert scene.decision_ticks == 10
    assert len(scene.config["fixed_grid"]["rsus"]) == 3
    assert len(scene.config["regional"]["agent_sensors"]) == 3


class _FakeLocation:
    def __init__(self, x, y=0.0):
        self.x, self.y, self.z = float(x), float(y), 0.0

    def distance(self, other):
        return float(np.hypot(self.x - other.x, self.y - other.y))


class _FakeWaypoint:
    def __init__(self, index, junction_id=None, road_id=None, lane_id=-1, x=None, y=0.0):
        self.road_id = int(road_id if road_id is not None else index + 1)
        self.lane_id = int(lane_id)
        self.s = float(index * 2)
        self.is_junction = junction_id is not None
        self.lane_type = "Driving"
        self._junction = type("Junction", (), {"id": junction_id})()
        self.transform = type("Transform", (), {
            "location": _FakeLocation(index * 2 if x is None else x, y),
            "rotation": type("Rotation", (), {"yaw": 0.0})(),
        })()
        self._next = []
        self._previous = []

    def next(self, _distance):
        return self._next

    def previous(self, distance):
        target = max(float(distance), 0.0)
        if target <= 1e-9:
            return [self]
        pending = [(self, 0.0)]
        results = []
        while pending:
            current, travelled = pending.pop(0)
            for previous in current._previous:
                next_travelled = travelled + current.transform.location.distance(
                    previous.transform.location
                )
                if next_travelled + 1e-6 >= target:
                    results.append(previous)
                else:
                    pending.append((previous, next_travelled))
        return results

    def get_junction(self):
        return self._junction


class _FakeMap:
    def __init__(self, waypoints):
        self.waypoints = waypoints

    def generate_waypoints(self, _distance):
        return self.waypoints


def _fake_approach_branch(approach_road_id, upstream_x):
    junction_ids = [None] * 5 + [396] * 4 + [None, 53, None, 1126, None, 1292] + [None] * 18
    waypoints = []
    for index, junction_id in enumerate(junction_ids):
        x = (
            upstream_x[index]
            if index < 5
            else upstream_x[-1] + 2.0 * (index - 4)
        )
        road_id = approach_road_id if index < 5 else approach_road_id + 100 + index
        waypoints.append(
            _FakeWaypoint(index, junction_id=junction_id, road_id=road_id, x=x)
        )
    for left, right in zip(waypoints, waypoints[1:]):
        left._next = [right]
        right._previous = [left]
    return waypoints


def _distance_to_first_junction(route):
    first_index = next(
        index for index, waypoint in enumerate(route) if waypoint.is_junction
    )
    return sum(
        left.transform.location.distance(right.transform.location)
        for left, right in zip(route[:first_index], route[1:first_index + 1])
    )


def test_fixed_grid_spawn_checks_occupancy_even_when_forward_limit_is_zero(monkeypatch):
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace())

    start = _FakeWaypoint(0, road_id=10)
    end = _FakeWaypoint(1, road_id=10)
    start._next = [end]
    end._previous = [start]

    existing_actor = SimpleNamespace(
        id=99,
        attributes={"role_name": "already_spawned"},
        get_location=lambda: _FakeLocation(2.0),
    )

    class _OccupiedMap:
        def get_waypoint(self, _location):
            return SimpleNamespace(road_id=10, lane_id=-1)

    class _ActorCollection:
        def filter(self, pattern):
            assert pattern == "vehicle.*"
            return [existing_actor]

    class _World:
        def __init__(self):
            self.spawn_calls = 0

        def get_actors(self):
            return _ActorCollection()

        def get_map(self):
            return _OccupiedMap()

        def try_spawn_actor(self, *_args):
            self.spawn_calls += 1
            return None

    world = _World()
    scenario = RegionalIntersectionScenario.__new__(RegionalIntersectionScenario)
    scenario._blueprint = lambda _patterns: SimpleNamespace(id="vehicle.test")
    scenario._set_role = lambda _blueprint, _role: None
    scenario.actors = []
    scenario.world = world

    with pytest.raises(RuntimeError, match="no collision-free"):
        scenario._spawn_cav(
            "regional_target_a_01",
            [start, end],
            speed_difference=0.0,
            spawn_backoff_offsets_m=[0.0],
            spawn_forward_limit_m=0.0,
            spawn_required_junction=838,
            fixed_grid_target=True,
        )

    assert world.spawn_calls == 0

def test_junction_route_resolver_follows_the_declared_order_and_exports_lane_segments():
    junction_ids = [None] * 5 + [396, None, 53, None, 1126, None, 1292] + [None] * 18
    waypoints = [
        _FakeWaypoint(index, junction_id=value)
        for index, value in enumerate(junction_ids)
    ]
    for left, right in zip(waypoints, waypoints[1:]):
        left._next = [right]
        right._previous = [left]

    route = resolve_junction_route(
        _FakeMap(waypoints),
        [396, 53, 1126, 1292],
        start_distance_before_first_junction_m=2.0,
        minimum_route_length_m=30.0,
        preferred_entry_yaw_deg=0.0,
    )

    assert route_junction_sequence(route) == [396, 53, 1126, 1292]
    assert route[-1].transform.location.x - route[0].transform.location.x >= 30.0
    assert compress_route_segments(route)


def test_junction_route_uses_the_requested_distance_from_a_stable_approach_entry():
    waypoints = (
        _fake_approach_branch(10, [12.0, 10.0, 8.0, 6.0, 8.0])
        + _fake_approach_branch(20, [10.0, 12.0, 14.0, 16.0, 18.0])
    )
    carla_map = _FakeMap(waypoints)

    for approach_index, expected_road_id in ((0, 10), (1, 20)):
        near = resolve_junction_route(
            carla_map,
            [396, 53, 1126, 1292],
            start_distance_before_first_junction_m=4.0,
            minimum_route_length_m=30.0,
            approach_index=approach_index,
        )
        far = resolve_junction_route(
            carla_map,
            [396, 53, 1126, 1292],
            start_distance_before_first_junction_m=10.0,
            minimum_route_length_m=30.0,
            approach_index=approach_index,
        )

        assert near[0].road_id == expected_road_id
        assert far[0].road_id == expected_road_id
        assert _distance_to_first_junction(near) == pytest.approx(4.0)
        assert _distance_to_first_junction(far) == pytest.approx(10.0)
        assert route_junction_sequence(near) == [396, 53, 1126, 1292]
        assert route_junction_sequence(far) == [396, 53, 1126, 1292]




def test_junction_route_calibrates_start_on_resolved_path_and_keeps_minimum_length():
    waypoints = [
        _FakeWaypoint(index, junction_id=396 if index == 5 else None)
        for index in range(31)
    ]
    for left, right in zip(waypoints, waypoints[1:]):
        left._next = [right]
        right._previous = [left]

    entry = waypoints[5]
    entry.previous = lambda distance: (
        [waypoints[4]] if float(distance) <= 2.0 else [waypoints[0]]
    )

    route = resolve_junction_route(
        _FakeMap(waypoints),
        [396],
        start_distance_before_first_junction_m=4.0,
        minimum_route_length_m=50.0,
        after_last_junction_m=20.0,
    )

    assert route[0] is waypoints[3]
    assert _distance_to_first_junction(route) == pytest.approx(4.0)
    assert sum(
        left.transform.location.distance(right.transform.location)
        for left, right in zip(route, route[1:])
    ) >= 50.0


def test_junction_route_falls_back_when_preferred_approach_cannot_complete_chain():
    blocked = _fake_approach_branch(10, [0.0, 2.0, 4.0, 6.0, 8.0])
    blocked[5]._next = []
    valid = _fake_approach_branch(20, [20.0, 22.0, 24.0, 26.0, 28.0])

    route = resolve_junction_route(
        _FakeMap(blocked + valid),
        [396, 53, 1126, 1292],
        start_distance_before_first_junction_m=4.0,
        minimum_route_length_m=30.0,
        approach_index=0,
    )

    assert route[0].road_id == 20
    assert route_junction_sequence(route) == [396, 53, 1126, 1292]
    assert _distance_to_first_junction(route) == pytest.approx(4.0)


def test_lane_traffic_accepts_ordered_junction_route_specs_and_zone_c_cohort():
    regional = {
        "lane_traffic": {
            "junction_ids": [838, 1722, 2086],
            "vehicles": {
                "regional_ego": {
                    "group": "ego",
                    "speed_mps": 5.0,
                    "route_junctions": [838, 1722],
                    "start_distance_before_first_junction_m": 20.0,
                    "minimum_route_length_m": 340.0,
                    "preferred_entry_yaw_deg": -90.0,
                },
                "regional_target_c_01": {
                    "group": "side",
                    "speed_mps": 5.0,
                    "junction_id": 2086,
                    "cohort": "C",
                    "route_junctions": [2086],
                    "start_distance_before_first_junction_m": 155.0,
                    "minimum_route_length_m": 340.0,
                    "approach_index": 1,
                },
            },
        },
        "native_signal_cycle_s": {"green": 8.0, "yellow": 2.0, "red": 1.0},
        "agent_sensors": {"regional_ego": "ego_lidar"},
        "density_validation": {},
    }

    validate_lane_traffic(regional)


def test_all_five_fixed_grid_scene_descriptors_resolve_and_match_the_patrol_plan():
    expected_counts = {
        "0028": {"A": 6, "B": 6, "C": 6},
        "0029": {"A": 8, "B": 5, "C": 5},
        "0030": {"A": 5, "B": 8, "C": 5},
        "0031": {"A": 5, "B": 5, "C": 8},
        "0032": {"A": 8, "B": 8, "C": 8},
    }
    expected_routes = {
        "regional_ego": [396, 53, 1126, 1292],
        "regional_car2": [396, 838, 562, 1722],
        "regional_car3": [1292, 1574, 2086],
    }

    for scene_number, counts in expected_counts.items():
        scene = resolve_scene(f"Town05/scene_{scene_number}", project=PROJECT)
        cfg = scene.config
        regional = cfg["regional"]
        traffic = regional["lane_traffic"]["vehicles"]

        assert cfg["collection"]["mode"] == "fixed_grid"
        assert scene.frame_count == 600
        assert scene.decision_ticks == 10
        assert cfg["fixed_grid"]["center_world_xyz"] == [-78.0, 0.0, 0.0]
        assert cfg["fixed_grid"]["size_xy_m"] == [300.0, 300.0]
        assert len(cfg["fixed_grid"]["rsus"]) == 3
        assert len(regional["agent_sensors"]) == 3
        assert len(cfg["scoring"]["base_sensors"]) == 6
        assert cfg["scoring"]["ignore_roles"] == [
            "regional_ego", "regional_car2", "regional_car3"
        ]

        for role, route in expected_routes.items():
            assert traffic[role]["route_junctions"] == route

        observed_counts = {
            cohort: sum(
                1 for spec in traffic.values()
                if spec.get("cohort") == cohort
            )
            for cohort in ("A", "B", "C")
        }
        assert observed_counts == counts
        assert regional["density_validation"]["minimum_targets_per_frame"] == 12
        assert regional["density_validation"]["maximum_targets_per_frame"] == 25


def test_scene_overlay_merges_target_roles_without_replacing_shared_cav_routes():
    cfg = {
        "regional": {
            "lane_traffic": {
                "vehicles": {
                    "regional_ego": {"group": "ego", "route_junctions": [396, 53]},
                    "regional_car2": {"group": "car2", "route_junctions": [396, 838]},
                    "regional_car3": {"group": "car2", "route_junctions": [1292, 1574]},
                }
            }
        }
    }
    _overlay(cfg, {
        "regional": {
            "lane_traffic": {
                "vehicles": {
                    "regional_target_a_01": {
                        "group": "side",
                        "junction_id": 838,
                        "route_junctions": [838],
                    }
                }
            }
        }
    })

    vehicles = cfg["regional"]["lane_traffic"]["vehicles"]
    assert set(vehicles) == {
        "regional_ego", "regional_car2", "regional_car3", "regional_target_a_01"
    }
    assert vehicles["regional_ego"]["route_junctions"] == [396, 53]
    assert vehicles["regional_target_a_01"]["junction_id"] == 838



def test_fixed_grid_output_uses_the_shared_grid_60s_batch_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("ACTIVEVIEW_DATA_ROOT", raising=False)
    output = fixed_grid_output("Town05/scene_0028", "collect_001", tmp_path)
    assert output == {
        "root": str(tmp_path / "Town05" / "grid_60s" / "collect_001"),
        "run_name": "scene_0028",
    }
    assert data_root() == (PROJECT.parent.parent / "datasets" / "active_view_v1").resolve()


def test_fixed_grid_output_rejects_unsafe_batch_ids(tmp_path):
    with pytest.raises(ValueError, match="batch ID"):
        fixed_grid_output("Town05/scene_0028", "../escape", tmp_path)


def test_lane_traffic_validates_deterministic_spawn_backoff_offsets():
    regional = resolve_scene("Town05/scene_0028", project=PROJECT).config["regional"]
    regional["lane_traffic"]["spawn_backoff_offsets_m"] = [0.0, 2.0, 4.0, 6.0]
    validate_lane_traffic(regional)
    regional["lane_traffic"]["spawn_backoff_offsets_m"] = [0.0, 4.0, 2.0]
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_lane_traffic(regional)


class _SpawnLocation:
    def __init__(self, x):
        self.x, self.y, self.z = float(x), 0.0, 0.0

    def distance(self, other):
        return abs(self.x - other.x)


class _SpawnWaypoint:
    def __init__(self, x, road_id=10, lane_id=-1, yaw=0.0, is_junction=False):
        self.road_id = road_id
        self.lane_id = lane_id
        self.is_junction = is_junction
        self.transform = type("Transform", (), {
            "location": _SpawnLocation(x),
            "rotation": type("Rotation", (), {"yaw": yaw})(),
        })()

    def previous(self, distance):
        return [_SpawnWaypoint(self.transform.location.x - distance, self.road_id, self.lane_id)]


def test_spawn_route_candidates_back_off_upstream_on_the_same_lane():
    first = _SpawnWaypoint(100.0)
    second = _SpawnWaypoint(110.0)
    candidates = _spawn_route_candidates([first, second], [0.0, 2.0, 4.0, 6.0])
    assert [offset for offset, _ in candidates] == [0.0, 2.0, 4.0, 6.0]
    assert [route[0].transform.location.x for _, route in candidates] == [
        100.0, 98.0, 96.0, 94.0
    ]


def test_dense_fixed_grid_scenes_allow_backoff_without_leaving_arrival_windows():
    expected_offsets = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    arrival_windows = {"A": (4.0, 19.0), "B": (22.0, 42.0), "C": (31.0, 51.0)}
    for scene_number in ("0033", "0034", "0035", "0036", "0037"):
        scene = resolve_scene(f"Town05/scene_{scene_number}", project=PROJECT)
        regional = scene.config["regional"]
        assert regional["lane_traffic"]["spawn_backoff_offsets_m"] == expected_offsets
        for role, spec in regional["lane_traffic"]["vehicles"].items():
            if spec.get("group") != "side" or role.startswith("regional_occluder_"):
                continue
            earliest_s, latest_s = arrival_windows[spec["cohort"]]
            speed_mps = float(spec["speed_mps"])
            start_m = float(spec["start_distance_before_first_junction_m"])
            assert start_m / speed_mps >= earliest_s
            assert (start_m + max(expected_offsets)) / speed_mps <= latest_s


def test_fixed_grid_spawn_fallback_respects_platoon_window_and_route_reserve():
    vehicles = {
        "regional_occluder_b_01": {
            "group": "side", "junction_id": 1722, "approach_index": 0,
            "start_distance_before_first_junction_m": 95.0, "speed_mps": 5.0,
        },
        "regional_target_b_01": {
            "group": "side", "junction_id": 1722, "approach_index": 0,
            "start_distance_before_first_junction_m": 110.0, "speed_mps": 5.0,
            "minimum_route_length_m": 420.0,
        },
        "regional_target_b_05": {
            "group": "side", "junction_id": 1722, "approach_index": 0,
            "start_distance_before_first_junction_m": 158.0, "speed_mps": 5.0,
            "minimum_route_length_m": 420.0,
        },
        "regional_target_c_01": {
            "group": "side", "junction_id": 2086, "approach_index": 0,
            "start_distance_before_first_junction_m": 155.0, "speed_mps": 5.0,
            "minimum_route_length_m": 420.0,
        },
        "regional_target_c_05": {
            "group": "side", "junction_id": 2086, "approach_index": 0,
            "start_distance_before_first_junction_m": 203.0, "speed_mps": 5.0,
            "minimum_route_length_m": 420.0,
        },
    }

    assert _fixed_grid_spawn_limits(
        "regional_target_b_01", vehicles["regional_target_b_01"], vehicles,
        60.0, 48.0, 420.0,
    ) == (0.0, 360.0)
    assert _fixed_grid_spawn_limits(
        "regional_target_b_05", vehicles["regional_target_b_05"], vehicles,
        60.0, 48.0, 420.0,
    ) == (48.0, 360.0)
    assert _fixed_grid_spawn_limits(
        "regional_target_c_05", vehicles["regional_target_c_05"], vehicles,
        60.0, 48.0, 420.0,
    ) == (48.0, 360.0)
    assert _fixed_grid_spawn_limits(
        "regional_occluder_b_01", vehicles["regional_occluder_b_01"], vehicles,
        60.0, 48.0, 420.0,
    ) == (0.0, 420.0)


def test_fixed_grid_forward_fallback_is_available_without_shortening_the_clip_route():
    route = [_SpawnWaypoint(index * 2.0) for index in range(211)]
    route[80].is_junction = True
    route[80].get_junction = lambda: type("Junction", (), {"id": 1722})()

    candidates = _spawn_route_candidates(
        route,
        [0.0, 2.0, 4.0, 6.0],
        forward_limit_m=48.0,
        required_junction=1722,
        minimum_remaining_m=360.0,
    )
    forward_offsets = [offset for offset, _ in candidates if offset < 0.0]

    assert forward_offsets == [-float(value) for value in range(2, 49, 2)]
    assert all(
        sum(
            float(left.transform.location.distance(right.transform.location))
            for left, right in zip(candidate, candidate[1:])
        ) >= 360.0
        for offset, candidate in candidates if offset < 0.0
    )


def test_forward_spawn_candidates_work_at_a_road_end_without_predecessors():
    route = [_SpawnWaypoint(x) for x in range(0, 61, 2)]
    route[0].previous = lambda distance: []
    route[20].is_junction = True
    route[20].get_junction = lambda: type("Junction", (), {"id": 838})()
    candidates = _spawn_route_candidates(
        route, [0.0, 2.0, 4.0, 6.0],
        forward_limit_m=48.0, required_junction=838,
    )
    assert candidates[0][0] == 0.0
    assert candidates[1][0] == -2.0
    assert candidates[-1][0] == -38.0
    assert all(route[20] in candidate for _, candidate in candidates)
    assert all(not candidate[0].is_junction for _, candidate in candidates)
    assert candidates[-1][1][0].transform.location.x == 38.0


def test_forward_spawn_candidates_respect_limit_and_route_length():
    route = [_SpawnWaypoint(x) for x in range(0, 21, 2)]
    route[0].previous = lambda distance: []
    # A candidate that would shorten the route must extend its actual tail.
    route[-1].next = lambda distance: []
    candidates = _spawn_route_candidates(
        route, [0.0], forward_limit_m=10.0, minimum_remaining_m=16.0,
    )
    assert [offset for offset, _ in candidates] == [0.0, -2.0, -4.0]



def test_short_fixed_grid_smoke_does_not_require_legacy_ego_phase_windows():
    cfg = resolve_scene("Town05/scene_0028", project=PROJECT).config
    cfg["regional"]["duration_s"] = 2.0
    cfg["regional"]["frame_count"] = 20
    validate_config(cfg)


def test_dense_fixed_grid_scene_descriptors_register_target_platoons_and_occluders():
    expected = {
        33: {"A": 14, "B": 14, "C": 14},
        34: {"A": 18, "B": 12, "C": 12},
        35: {"A": 12, "B": 18, "C": 12},
        36: {"A": 12, "B": 12, "C": 18},
        37: {"A": 16, "B": 16, "C": 16},
    }
    for number, expected_cohorts in expected.items():
        scene = resolve_scene(f"Town05/scene_{number:04d}", project=PROJECT)
        cfg = scene.config
        vehicles = cfg["regional"]["lane_traffic"]["vehicles"]
        ignored = set(cfg["scoring"]["ignore_roles"])
        targets = {
            role: spec for role, spec in vehicles.items()
            if spec["group"] == "side" and role not in ignored
        }
        occluders = {
            role: spec for role, spec in vehicles.items()
            if role.startswith("regional_occluder_")
        }
        passenger_targets = {
            role: spec for role, spec in targets.items()
            if not role.startswith("regional_occluder_")
        }
        observed = {
            cohort: sum(1 for spec in targets.values() if spec.get("cohort") == cohort)
            for cohort in ("A", "B", "C")
        }
        passenger_observed = {
            cohort: sum(1 for spec in passenger_targets.values() if spec.get("cohort") == cohort)
            for cohort in ("A", "B", "C")
        }
        assert observed == expected_cohorts
        assert passenger_observed == {cohort: count - 2 for cohort, count in expected_cohorts.items()}
        assert len(targets) == sum(expected_cohorts.values())
        assert len(passenger_targets) == sum(expected_cohorts.values()) - 6
        assert len(occluders) == 6
        assert set(occluders).isdisjoint(ignored)
        assert all(
            spec["blueprints"] == ["vehicle.carlamotors.european_hgv"]
            for spec in occluders.values()
        )
        density = cfg["regional"]["density_validation"]
        assert density["minimum_targets_per_frame"] == 30
        assert density["maximum_targets_per_frame"] == 40
        assert density["target_band_min_fraction"] == 0.8
        assert cfg["collection"]["mode"] == "fixed_grid"
        layout = build_fixed_grid_layout(cfg)
        assert layout["size_xy_m"] == [300.0, 300.0]
