import numpy as np
import pytest
import yaml

from active_view_v0.config import load_config, validate_config
from active_view_v0.dataset_scene import PROJECT, _overlay, resolve_scene
from active_view_v0.fixed_grid_collector import summarize_fixed_grid_health
from active_view_v0.fixed_grid_layout import build_fixed_grid_layout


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
