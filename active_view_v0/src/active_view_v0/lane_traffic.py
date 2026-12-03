"""Resolve explicit OpenDRIVE flows on the live map before spawning any actors."""

from __future__ import annotations

from collections import deque
from math import ceil, inf, isfinite


def validate_lane_traffic(regional: dict) -> None:
    plan = regional["lane_traffic"]
    if (not isinstance(plan, dict) or not {"vehicles", "junction_ids"} <= set(plan)
            or set(plan) - {"vehicles", "junction_ids", "layout", "spawn_backoff_offsets_m", "spawn_forward_limit_m"}):
        raise ValueError("lane_traffic needs vehicles and junction_ids")
    backoff_offsets = plan.get("spawn_backoff_offsets_m", [0.0])
    if (
        not isinstance(backoff_offsets, list)
        or not backoff_offsets
        or any(
            type(value) not in (int, float) or not isfinite(float(value)) or float(value) < 0
            for value in backoff_offsets
        )
        or float(backoff_offsets[0]) != 0.0
        or any(float(right) <= float(left) for left, right in zip(backoff_offsets, backoff_offsets[1:]))
    ):
        raise ValueError(
            "spawn_backoff_offsets_m must start at 0 and contain strictly increasing nonnegative distances"
        )
    forward_limit = plan.get("spawn_forward_limit_m", 0.0)
    if type(forward_limit) not in (int, float) or not isfinite(forward_limit) or forward_limit < 0:
        raise ValueError("spawn_forward_limit_m must be a finite nonnegative distance")
    cycle = regional.get("native_signal_cycle_s")
    if (not isinstance(cycle, dict) or set(cycle) != {"green", "yellow", "red"}
            or any(not isfinite(float(v)) or float(v) <= 0 for v in cycle.values())):
        raise ValueError("native_signal_cycle_s needs positive green, yellow and red times")
    junctions = plan["junction_ids"]
    if (not isinstance(junctions, list) or not junctions
            or any(type(j) is not int or j < 0 for j in junctions)
            or len(set(junctions)) != len(junctions)):
        raise ValueError("lane_traffic.junction_ids must contain distinct junction IDs")
    if "layout" in plan:
        layout = plan["layout"]
        if (not isinstance(layout, dict)
                or set(layout) != {"rsu_world_xyz", "grid_center_world_xyz"}
                or any(not isinstance(xyz, list) or len(xyz) != 3
                       or any(type(n) not in (float, int) or not isfinite(n) for n in xyz)
                       for xyz in layout.values())):
            raise ValueError("lane layout needs finite RSU and grid center world XYZ vectors")
        first, second = regional.get("junction_1_id"), regional.get("junction_2_id")
        if (type(first) is not int or type(second) is not int
                or first == second or first not in junctions or second not in junctions):
            raise ValueError("lane layout needs two distinct real reference junction IDs")
        density = regional["density_validation"]
        fraction = density.get("target_band_min_fraction", 1.0)
        if type(fraction) not in (int, float) or not (0 < fraction <= 1):
            raise ValueError("target_band_min_fraction must be in (0, 1]")
        median = density.get("target_median_band")
        if median is not None and (not isinstance(median, list) or len(median) != 2
                or any(type(n) is not int or n < 0 for n in median) or median[0] > median[1]):
            raise ValueError("target_median_band must be two nonnegative ordered counts")
    roles = plan["vehicles"]
    if not isinstance(roles, dict) or not set(regional["agent_sensors"]) <= roles.keys():
        raise ValueError("lane_traffic must route every sensing vehicle")
    for role, spec in roles.items():
        if (not isinstance(role, str) or not role.startswith("regional_") or not isinstance(spec, dict)
                or spec.get("group") not in {"ego", "car2", "with", "against", "side"}
                or not 0 < float(spec.get("speed_mps", 0)) <= 20):
            raise ValueError(f"invalid lane traffic vehicle: {role}")
        if spec["group"] == "side" and spec.get("junction_id") not in junctions:
            raise ValueError(f"{role}: side traffic requires a declared junction")
        cohort = spec.get("cohort")
        if cohort is not None and (spec["group"] in {"ego", "car2"} or cohort not in ("A", "B", "C")):
            raise ValueError(f"{role}: cohort must be A, B or C on a target vehicle")
        blueprints = spec.get("blueprints")
        if blueprints is not None and (
            not isinstance(blueprints, list) or not blueprints
            or any(not isinstance(bp, str) or not bp.startswith("vehicle.") for bp in blueprints)
        ):
            raise ValueError(f"{role}: blueprints must be vehicle asset names")
        lanes = spec.get("lanes")
        junction_path = spec.get("route_junctions")
        if (lanes is None) == (junction_path is None):
            raise ValueError(f"{role}: provide exactly one of lanes or route_junctions")
        if lanes is not None:
            if not isinstance(lanes, list) or not lanes:
                raise ValueError(f"{role}: missing lane segments")
            for segment in lanes:
                if (not isinstance(segment, list) or len(segment) != 4
                        or type(segment[0]) is not int or segment[0] < 0
                        or type(segment[1]) is not int or segment[1] == 0
                        or any(type(s) not in (float, int) or not isfinite(s) or s < 0 for s in segment[2:])
                        or (segment[3] - segment[2]) * segment[1] > 0):
                    raise ValueError(f"{role}: invalid directed lane segment {segment}")
        else:
            if (not isinstance(junction_path, list) or not junction_path
                    or any(type(value) is not int or value < 0 or value not in junctions
                           for value in junction_path)
                    or len(set(junction_path)) != len(junction_path)):
                raise ValueError(f"{role}: route_junctions must be distinct declared junction IDs in order")
            start_distance = spec.get("start_distance_before_first_junction_m", 20.0)
            minimum_length = spec.get("minimum_route_length_m", 320.0)
            approach_index = spec.get("approach_index", 0)
            preferred_yaw = spec.get("preferred_entry_yaw_deg")
            if (type(start_distance) not in (int, float) or not isfinite(start_distance)
                    or start_distance < 0 or type(minimum_length) not in (int, float)
                    or not isfinite(minimum_length) or minimum_length <= 0
                    or type(approach_index) is not int or approach_index < 0
                    or (preferred_yaw is not None and (
                        type(preferred_yaw) not in (int, float) or not isfinite(preferred_yaw)
                    ))):
                raise ValueError(f"{role}: invalid junction-route distance, length, approach index or heading")
            if spec["group"] == "side" and spec.get("junction_id") not in junction_path:
                raise ValueError(f"{role}: side-traffic junction_id must appear in route_junctions")
    if (regional.get("fixed_signal_plan", {}).get("enabled") or regional.get("support_vehicles")
            or regional.get("background_vehicle_count", 0)):
        raise ValueError("lane_traffic replaces the legacy support traffic and fixed signal plan")


def resolve_lanes(carla_map, segments):
    """Sample [road ID, lane ID, start s, end s] in the declared direction."""
    import carla

    route = []
    for road, lane, start, end in segments:
        steps = max(1, ceil(abs(end - start) / 2.0))
        for i in range(steps + 1):
            if i == 1 and start == end:
                break
            station = end if i == steps else start + (end - start) * i / steps
            waypoint = carla_map.get_waypoint_xodr(road, lane, station)
            if waypoint is None or waypoint.lane_type != carla.LaneType.Driving:
                raise ValueError(f"missing driving lane {road}/{lane} at s={station:g}")
            if i == 0 and route:
                prev = route[-1]
                gap = prev.transform.location.distance(waypoint.transform.location)
                # A junction connector may end on the same physical point as the exit lane.
                if gap > 4.5 or not any(
                    (n.road_id, n.lane_id) == (road, lane)
                    and n.transform.location.distance(waypoint.transform.location) < 4
                    for distance in range(1, 7)
                    for n in prev.next(float(distance))
                ):
                    raise ValueError(f"disconnected lane {prev.road_id}/{prev.lane_id} → {road}/{lane}")
            route.append(waypoint)
    return route


def resolve_vehicle_route(carla_map, spec):
    """Resolve frozen OpenDRIVE segments or a deterministic junction-chain route."""
    if "lanes" in spec:
        return resolve_lanes(carla_map, spec["lanes"])
    return resolve_junction_route(
        carla_map,
        spec["route_junctions"],
        start_distance_before_first_junction_m=float(
            spec.get("start_distance_before_first_junction_m", 20.0)
        ),
        minimum_route_length_m=float(spec.get("minimum_route_length_m", 320.0)),
        approach_index=int(spec.get("approach_index", 0)),
        preferred_entry_yaw_deg=spec.get("preferred_entry_yaw_deg"),
    )


def _junction_id(waypoint):
    if not bool(getattr(waypoint, "is_junction", False)):
        return None
    return int(waypoint.get_junction().id)


def _waypoint_key(waypoint):
    return (
        int(waypoint.road_id),
        int(waypoint.lane_id),
        round(float(waypoint.s), 1),
    )


def _is_driving_waypoint(waypoint):
    lane_type = getattr(waypoint, "lane_type", None)
    if lane_type is None:
        return True
    name = getattr(lane_type, "name", None)
    if name is not None:
        return "driving" in str(name).lower()
    try:
        return bool(int(lane_type) & 1)
    except (TypeError, ValueError):
        return "driving" in str(lane_type).lower()


def _yaw_error_degrees(first, second):
    return abs((float(first) - float(second) + 180.0) % 360.0 - 180.0)


def _junction_approaches(carla_map, junction_id, step_m, preferred_entry_yaw_deg):
    """Return stable, unique driving-lane entries into a junction.

    Approach identity is determined at the junction boundary, before applying
    a vehicle-specific upstream distance. This keeps approach_index independent
    of each vehicle's requested start distance.
    """
    approaches = {}
    for entry in carla_map.generate_waypoints(float(step_m)):
        if _junction_id(entry) != junction_id:
            continue

        for upstream in entry.previous(float(step_m)):
            if (
                upstream is None
                or _junction_id(upstream) is not None
                or not _is_driving_waypoint(upstream)
            ):
                continue

            lane_key = (int(upstream.road_id), int(upstream.lane_id))
            yaw = float(upstream.transform.rotation.yaw)
            heading_error = (
                _yaw_error_degrees(yaw, preferred_entry_yaw_deg)
                if preferred_entry_yaw_deg is not None else 0.0
            )
            position = entry.transform.location
            score = (
                heading_error,
                round(float(position.x), 3),
                round(float(position.y), 3),
                lane_key[0],
                lane_key[1],
                round(float(entry.s), 3),
            )
            current = approaches.get(lane_key)
            if current is None or score < current[0]:
                approaches[lane_key] = (score, entry, upstream)

    return sorted(approaches.values(), key=lambda item: item[0])


def resolve_junction_route(
    carla_map,
    junction_path,
    *,
    start_distance_before_first_junction_m=20.0,
    minimum_route_length_m=320.0,
    approach_index=0,
    preferred_entry_yaw_deg=None,
    step_m=2.0,
    after_last_junction_m=20.0,
):
    """Find a directed path, falling back across stable approaches in order."""
    targets = tuple(int(value) for value in junction_path)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("junction route must contain distinct ordered junction IDs")

    start_distance = float(start_distance_before_first_junction_m)
    minimum_length = float(minimum_route_length_m)
    step = float(step_m)
    after_last = float(after_last_junction_m)
    if (
        not isfinite(start_distance)
        or not isfinite(minimum_length)
        or not isfinite(step)
        or not isfinite(after_last)
        or start_distance < 0.0
        or minimum_length <= 0.0
        or step <= 0.0
        or after_last < 0.0
    ):
        raise ValueError("junction route distances must be finite and nonnegative, with positive route length and step")

    approaches = _junction_approaches(
        carla_map,
        targets[0],
        step,
        preferred_entry_yaw_deg,
    )
    if not approaches:
        raise ValueError(
            f"junction {targets[0]} has no upstream driving-lane approach"
        )
    if approach_index < 0 or approach_index >= len(approaches):
        raise ValueError(
            f"junction {targets[0]} has {len(approaches)} usable approaches; "
            f"approach_index={approach_index} is unavailable"
        )

    resolved_start_distance = max(start_distance, step)
    max_route_length = max(
        minimum_length + 300.0,
        resolved_start_distance + minimum_length + 100.0,
        650.0,
    )
    max_expansions = 50000
    failures = []

    # approach_index selects the first preferred approach. Preserve the
    # original resolver's fallback behavior by trying the remaining stable
    # approaches in order if this entrance cannot complete the route.
    for offset in range(len(approaches)):
        approach_position = (approach_index + offset) % len(approaches)
        _, entry, approach_waypoint = approaches[approach_position]
        start_candidates = {}
        for start in entry.previous(resolved_start_distance):
            if (
                start is None
                or _junction_id(start) is not None
                or not _is_driving_waypoint(start)
            ):
                continue
            start_candidates[_waypoint_key(start)] = start

        if not start_candidates:
            failures.append(
                f"{approach_position} ({approach_waypoint.road_id}/"
                f"{approach_waypoint.lane_id}): no upstream start at "
                f"{resolved_start_distance:g} m"
            )
            continue

        candidate_starts = sorted(
            start_candidates.values(),
            key=lambda waypoint: (
                _yaw_error_degrees(
                    float(waypoint.transform.rotation.yaw),
                    float(approach_waypoint.transform.rotation.yaw),
                ),
                int(waypoint.road_id),
                int(waypoint.lane_id),
                round(float(waypoint.s), 3),
                round(float(waypoint.transform.location.x), 3),
                round(float(waypoint.transform.location.y), 3),
            ),
        )
        best_progress = 0
        best_last_junction = None

        for start in candidate_starts:
            queue = deque([(start, [start], 0.0, 0, None, 0.0, 0, 0.0, None)])
            visited = {}
            expansions = 0
            while queue and expansions < max_expansions:
                (current, path, total_length, progress, last_junction,
                 after_last_distance, trim_index, trim_distance,
                 calibrated_start_distance) = queue.popleft()
                if progress > best_progress:
                    best_progress = progress
                    best_last_junction = last_junction
                if (
                    progress == len(targets)
                    and _junction_id(current) is None
                    and after_last_distance >= after_last
                    and calibrated_start_distance is not None
                    and abs(calibrated_start_distance - resolved_start_distance) <= 3.0
                    and total_length - trim_distance >= minimum_length
                ):
                    return path[trim_index:]
                if total_length >= max_route_length:
                    continue

                for following in current.next(step):
                    if not _is_driving_waypoint(following):
                        continue
                    segment_length = float(
                        current.transform.location.distance(following.transform.location)
                    )
                    if segment_length <= 1e-6:
                        continue
                    next_length = total_length + segment_length
                    if next_length > max_route_length:
                        continue

                    next_progress = progress
                    next_last_junction = last_junction
                    next_trim_index = trim_index
                    next_trim_distance = trim_distance
                    next_calibrated_start_distance = calibrated_start_distance
                    following_junction = _junction_id(following)
                    if following_junction is not None and following_junction != last_junction:
                        if following_junction in targets:
                            if (
                                next_progress < len(targets)
                                and following_junction == targets[next_progress]
                            ):
                                next_progress += 1
                                if next_progress == 1:
                                    prefix_distances = [0.0]
                                    for left, right in zip(path, path[1:]):
                                        prefix_distances.append(
                                            prefix_distances[-1]
                                            + float(left.transform.location.distance(
                                                right.transform.location
                                            ))
                                        )
                                    prefix_distances.append(next_length)
                                    # Calibrate from the path actually found; CARLA's
                                    # reverse-distance lookup can return a coarse waypoint.
                                    trim_target = max(
                                        0.0,
                                        next_length - resolved_start_distance,
                                    )
                                    next_trim_index = min(
                                        range(len(prefix_distances)),
                                        key=lambda index: abs(
                                            prefix_distances[index] - trim_target
                                        ),
                                    )
                                    next_trim_distance = prefix_distances[next_trim_index]
                                    next_calibrated_start_distance = (
                                        next_length - next_trim_distance
                                    )
                            else:
                                continue
                        next_last_junction = following_junction

                    next_after_last = (
                        after_last_distance + segment_length
                        if next_progress == len(targets) and following_junction is None
                        else 0.0
                    )
                    after_bucket = int(min(next_after_last, after_last) // 4.0)
                    state = (
                        _waypoint_key(following),
                        next_progress,
                        next_last_junction,
                        after_bucket,
                        next_trim_index,
                        round(next_trim_distance, 1),
                        (
                            round(next_calibrated_start_distance, 1)
                            if next_calibrated_start_distance is not None else None
                        ),
                    )
                    if visited.get(state, inf) <= next_length:
                        continue
                    visited[state] = next_length
                    queue.append((
                        following,
                        path + [following],
                        next_length,
                        next_progress,
                        next_last_junction,
                        next_after_last,
                        next_trim_index,
                        next_trim_distance,
                        next_calibrated_start_distance,
                    ))
                    expansions += 1

        failures.append(
            f"{approach_position} ({approach_waypoint.road_id}/"
            f"{approach_waypoint.lane_id}): reached "
            f"{best_progress}/{len(targets)} junctions"
            + (
                f", last={best_last_junction}"
                if best_last_junction is not None else ""
            )
        )

    raise RuntimeError(
        f"no directed route found through junctions {list(targets)}; "
        f"tried {len(approaches)} approaches starting at {approach_index}: "
        + "; ".join(failures)
    )

def route_junction_sequence(route):
    """Return the ordered, de-duplicated junction IDs traversed by a waypoint path."""
    output = []
    for waypoint in route:
        junction_id = _junction_id(waypoint)
        if junction_id is not None and (not output or output[-1] != junction_id):
            output.append(junction_id)
    return output


def compress_route_segments(route):
    """Compress waypoints into [road_id, lane_id, start_s, end_s] segments."""
    segments = []
    for waypoint in route:
        road_id, lane_id, station = (
            int(waypoint.road_id),
            int(waypoint.lane_id),
            float(waypoint.s),
        )
        if segments and segments[-1][0] == road_id and segments[-1][1] == lane_id:
            segments[-1][3] = station
        else:
            segments.append([road_id, lane_id, station, station])
    return segments

def traffic_manager_path(route):
    """Target the exit road at each branch instead of interpolating inside its junction."""
    anchors = []
    for i, waypoint in enumerate(route[1:], 1):
        if waypoint.is_junction or not route[i - 1].is_junction:
            continue
        # Move slightly into the exit lane so nearest-point lookup does not
        # associate the shared connector endpoint with a different road.
        exit_index = i
        while exit_index + 1 < len(route) and not route[exit_index + 1].is_junction:
            if waypoint.transform.location.distance(route[exit_index].transform.location) >= 7:
                break
            exit_index += 1
        anchors.append(route[exit_index].transform.location)
    end = route[-1].transform.location
    if not anchors or end.distance(anchors[-1]) > 1:
        anchors.append(end)
    return anchors
