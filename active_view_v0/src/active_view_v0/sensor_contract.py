from __future__ import annotations

from typing import Any


def available_candidate_sensor_names(metadata: dict[str, Any]) -> list[str]:
    """Resolve fixed UAV LiDAR files actually recorded in a dataset.

    Older runs omit available_candidate_sensor_names and therefore retain the
    historical behavior of exposing every candidate_sensor_names entry.
    Compact runs keep the full grid metadata but explicitly list the subset
    whose binary point clouds exist on disk.
    """
    candidates = [str(name) for name in metadata.get("candidate_sensor_names", [])]
    available_value = metadata.get("available_candidate_sensor_names")
    available = candidates if available_value is None else [str(name) for name in available_value]
    if not available:
        raise ValueError("dataset has no recorded fixed UAV candidate LiDAR")
    if len(available) != len(set(available)):
        raise ValueError("available_candidate_sensor_names contains duplicates")
    unknown = sorted(set(available).difference(candidates))
    if unknown:
        raise ValueError(
            "available_candidate_sensor_names contains names outside candidate_sensor_names: "
            f"{unknown}"
        )
    return available
