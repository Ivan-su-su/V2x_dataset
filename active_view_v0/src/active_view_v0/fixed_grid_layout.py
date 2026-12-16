from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import make_regional_roi, points_in_regional_roi, yaw_to_axes


def build_fixed_grid_layout(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve a world-fixed rectangular benchmark ROI and its static sensor sites."""
    fixed = cfg["fixed_grid"]
    center = np.asarray(fixed["center_world_xyz"], dtype=np.float64)
    size_xy = np.asarray(fixed["size_xy_m"], dtype=np.float64)
    yaw_deg = float(fixed.get("yaw_deg", 0.0))
    forward, right = yaw_to_axes(yaw_deg)
    half_forward, half_right = size_xy / 2.0

    evaluation_roi = make_regional_roi(
        center,
        forward,
        right,
        {
            "forward_m": [-float(half_forward), float(half_forward)],
            "right_m": [-float(half_right), float(half_right)],
        },
    )
    corners = np.asarray(evaluation_roi["corners_world"], dtype=np.float64)
    world_aabb = {
        "min_xy": corners[:, :2].min(axis=0).tolist(),
        "max_xy": corners[:, :2].max(axis=0).tolist(),
    }

    rsus = []
    for item in fixed["rsus"]:
        xyz = [float(value) for value in item["world_xyz"]]
        rsus.append(
            {
                "name": str(item["name"]),
                "world_xyz": xyz,
                "rotation_rpy_deg": [
                    float(value)
                    for value in item.get("rotation_rpy_deg", [0.0, 0.0, 0.0])
                ],
                "inside_evaluation_roi": bool(
                    points_in_regional_roi(np.asarray([xyz]), evaluation_roi)[0]
                ),
            }
        )

    uav_xyz = [float(value) for value in cfg["dataset"]["uav_initial_world_xyz"]]
    return {
        "frame": "fixed_world",
        "center_world_xyz": center.tolist(),
        "size_xy_m": size_xy.tolist(),
        "yaw_deg": yaw_deg,
        "forward_xy": forward.tolist(),
        "right_xy": right.tolist(),
        "corners_world": corners.tolist(),
        "world_aabb_xy": world_aabb,
        "evaluation_roi": evaluation_roi,
        "rsus": rsus,
        "uav_initial_world_xyz": uav_xyz,
        "uav_inside_evaluation_roi": bool(
            points_in_regional_roi(np.asarray([uav_xyz]), evaluation_roi)[0]
        ),
    }
