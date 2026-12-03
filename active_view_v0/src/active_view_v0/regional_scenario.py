from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from .corridors import (
    ConnectedJunctions, cross_route, extend_route_straight, route_locations, route_through_j2,
)
from .junctions import waypoint_after, waypoint_before


@dataclass
class VehicleRoute:
    role: str
    actor: Any
    path: list[Any]
    color: str
    waypoints: list[Any] | None = None
    spawn_backoff_m: float = 0.0
    spawn_forward_m: float = 0.0
    spawn_height_offset_m: float = 0.25


def _spawn_route_candidates(
    route: list[Any],
    offsets_m: list[float],
    *,
    forward_limit_m: float = 0.0,
    required_junction: int | None = None,
    minimum_remaining_m: float = 0.0,
) -> list[tuple[float, list[Any]]]:
    """Return original/upstream/forward starts; positive offsets mean upstream."""
    if not route:
        raise ValueError("cannot create spawn candidates from an empty route")
    candidates: list[tuple[float, list[Any]]] = [(0.0, route)]
    first = route[0]
    first_yaw = float(first.transform.rotation.yaw)
    first_lane = getattr(first, "lane_id", None)
    seen = {
        (
            round(float(first.transform.location.x), 2),
            round(float(first.transform.location.y), 2),
            round(float(first.transform.location.z), 2),
        )
    }

    for offset in offsets_m:
        offset = float(offset)
        if offset <= 0.0:
            continue
        try:
            previous = first.previous(offset)
        except (AttributeError, RuntimeError):
            continue
        ranked = []
        for waypoint in previous:
            if waypoint is None or bool(getattr(waypoint, "is_junction", False)):
                continue
            if (getattr(waypoint, "road_id", None) != getattr(first, "road_id", None)
                    or getattr(waypoint, "lane_id", None) != first_lane):
                continue
            location = waypoint.transform.location
            gap = float(location.distance(first.transform.location))
            if gap < 0.5 or abs(gap - offset) > 3.0:
                continue
            yaw = float(waypoint.transform.rotation.yaw)
            yaw_error = abs((yaw - first_yaw + 180.0) % 360.0 - 180.0)
            if yaw_error > 15.0:
                continue
            key = (round(float(location.x), 2), round(float(location.y), 2), round(float(location.z), 2))
            if key in seen:
                continue
            ranked.append((abs(gap - offset), yaw_error, key, waypoint))
        for _, _, key, waypoint in sorted(ranked, key=lambda item: item[:3]):
            seen.add(key)
            candidates.append((offset, [waypoint, *route]))
    # A road-end start may have no predecessor at all. Use the actual resolved
    # forward path, not a straight-line XY displacement or another arbitrary lane.
    # Never cut away the designated junction or spawn inside a junction.
    distances = [0.0]
    for left, right in zip(route, route[1:]):
        distances.append(distances[-1] + float(
            left.transform.location.distance(right.transform.location)
        ))
    for index, waypoint in enumerate(route[1:], 1):
        traveled = distances[index]
        if traveled > forward_limit_m or index == len(route) - 1:
            break
        if waypoint.is_junction:
            if required_junction is None or int(waypoint.get_junction().id) == required_junction:
                break
            continue
        suffix = route[index:]
        remaining = distances[-1] - traveled
        if remaining < minimum_remaining_m:
            suffix = extend_route_straight(suffix, minimum_remaining_m - remaining + 2.0)
            remaining = sum(float(a.transform.location.distance(b.transform.location))
                            for a, b in zip(suffix, suffix[1:]))
            if remaining < minimum_remaining_m:
                continue
        if required_junction is not None and not any(
            wp.is_junction and int(wp.get_junction().id) == required_junction
            for wp in suffix
        ):
            continue
        candidates.append((-traveled, suffix))
    return candidates

def _fixed_grid_spawn_order(vehicles: dict[str, dict]) -> list[str]:
    """Spawn sensing agents and occluders first, then each platoon upstream-to-downstream."""
    roles = list(vehicles)
    non_targets = [role for role in roles if vehicles[role].get("group") != "side"]
    occluders = [
        role for role in roles
        if vehicles[role].get("group") == "side" and role.startswith("regional_occluder_")
    ]
    targets = [
        role for role in roles
        if vehicles[role].get("group") == "side" and not role.startswith("regional_occluder_")
    ]
    targets.sort(key=lambda role: (
        int(vehicles[role].get("junction_id", -1)),
        int(vehicles[role].get("approach_index", 0)),
        -float(vehicles[role].get("start_distance_before_first_junction_m", 0.0)),
    ))
    return [*non_targets, *occluders, *targets]


def _fixed_grid_spawn_limits(
    role: str,
    spec: dict,
    vehicles: dict[str, dict],
    duration_s: float,
    forward_limit_m: float,
    minimum_remaining_m: float,
) -> tuple[float, float]:
    """Keep fallback starts inside the planned arrival window and retain route reserve."""
    if role.startswith("regional_occluder_"):
        return 0.0, minimum_remaining_m

    lane_key = (int(spec.get("junction_id", -1)), int(spec.get("approach_index", 0)))
    lane_starts = [
        float(other.get("start_distance_before_first_junction_m", 0.0))
        for other_role, other in vehicles.items()
        if other.get("group") == "side"
        and not other_role.startswith("regional_occluder_")
        and (int(other.get("junction_id", -1)), int(other.get("approach_index", 0))) == lane_key
    ]
    earliest_planned_start_m = min(lane_starts, default=float(
        spec.get("start_distance_before_first_junction_m", 0.0)
    ))
    planned_start_m = float(spec.get("start_distance_before_first_junction_m", 0.0))
    allowed_forward_m = max(0.0, planned_start_m - earliest_planned_start_m)
    speed_mps = float(spec["speed_mps"])
    # Passenger targets need to cover the 60 s clip plus a 60 m route reserve.
    # This leaves 360 m for 5 m/s traffic, so the configured 48 m forward
    # fallback is usable without shortening the route below the clip duration.
    route_reserve_m = speed_mps * float(duration_s) + 60.0
    return (
        min(float(forward_limit_m), allowed_forward_m),
        min(float(minimum_remaining_m), route_reserve_m),
    )


class RegionalIntersectionScenario:
    """Continuous, rule-following traffic across two connected junctions.

    The v1.0 scene uses two moving sensing vehicles.  A large, moving road
    vehicle runs ahead of the J2 CAV on the same legal lane, so CARLA's ray
    casting—not a hand-authored visibility mask—creates the occlusion.
    """

    COLORS = {
        "regional_ego": "#f59e0b",
        "regional_car1": "#22c55e",
        "regional_car2": "#0ea5e9",
        "regional_car3": "#3b82f6",
        "regional_occluder_a_01": "#7f1d1d",
        "regional_occluder_a_02": "#7f1d1d",
        "regional_occluder_b_01": "#7f1d1d",
        "regional_occluder_b_02": "#7f1d1d",
        "regional_occluder_c_01": "#7f1d1d",
        "regional_occluder_c_02": "#7f1d1d",
        "regional_cav2_blocker": "#ef4444",
        "regional_cav2_front_1": "#ec4899",
        "regional_cav2_front_2": "#db2777",
        "regional_cav2_rear": "#be185d",
        "regional_corridor_1": "#a855f7",
        "regional_corridor_2": "#9333ea",
        "regional_corridor_3": "#7e22ce",
        "regional_east_front": "#ec4899",
        "regional_east_rear": "#db2777",
        "regional_south_1": "#14b8a6",
        "regional_south_2": "#0d9488",
        "regional_south_3": "#0f766e",
        "regional_late_1": "#a855f7",
        "regional_late_2": "#9333ea",
        "regional_late_3": "#7e22ce",
        "regional_late_4": "#6b21a8",
        "regional_late_5": "#581c87",
    }

    ORDINARY_VEHICLE_PATTERNS = [
        "vehicle.audi.a2",
        "vehicle.tesla.model3",
        "vehicle.lincoln.mkz_2020",
        "vehicle.nissan.patrol",
        "vehicle.mercedes.coupe_2020",
        "vehicle.*",
    ]

    def __init__(
        self,
        client: Any,
        world: Any,
        traffic_manager: Any,
        cfg: dict[str, Any],
        corridor: ConnectedJunctions,
    ):
        self.client = client
        self.world = world
        self.tm = traffic_manager
        self.cfg = cfg
        self.corridor = corridor
        self.actors: list[Any] = []
        self.routes: dict[str, VehicleRoute] = {}
        self._rng = random.Random(int(cfg["carla"]["seed"]))
        self._fixed_signal_states: dict[int, dict[str, Any]] = {}
        self._traffic_lights_frozen = False
        self._lane_crossings: dict[str, list[float]] = {}
        self._native_signal_times: list[tuple[Any, float, float, float]] = []
        self._active_signal_phase = "j2_cross_green"
        self._signal_switch_time_s = float(
            cfg["regional"].get("fixed_signal_plan", {}).get("j2_switch_time_s", 20.0)
        )

    def setup(self) -> None:
        self._destroy_stale_owned_actors()
        regional = self.cfg["regional"]
        if regional.get("lane_traffic") is not None:
            self._setup_lane_traffic(regional["lane_traffic"])
            return
        corridor_yaw = _route_yaw(self.corridor.corridor_waypoints)
        ego_route_tail_m = float(regional.get("ego_route_tail_m", 180.0))
        ego_start_advance_m = float(regional.get("ego_start_advance_m", 0.0))

        # 原始走廊路线：用于布置其他车辆，位置不跟随 Ego 改变
        support_route = extend_route_straight(
            self.corridor.corridor_waypoints,
            ego_route_tail_m,
        )

        # 先向前多生成 advance 米，再裁掉开头 advance 米。
        # 这样 Ego 起点和终点一起前移，路线长度基本保持不变。
        j2_connection = regional.get("ego_j2_connection")
        if j2_connection is None:
            ego_full_route = extend_route_straight(
                self.corridor.corridor_waypoints,
                ego_route_tail_m + ego_start_advance_m,
            )
        else:
            ego_full_route = route_through_j2(
                self.corridor, **j2_connection, tail_m=ego_route_tail_m + ego_start_advance_m
            )

        ego_route = ego_full_route
        if ego_start_advance_m > 0.0:
            ego_route = _route_suffix_after_distance(
                ego_full_route,
                ego_start_advance_m,
        )
        car1_enabled = bool(regional.get("enable_j1_cav", True))
        car1_route = None
        if car1_enabled:
            car1_route = cross_route(
                self.corridor.first.junction,
                corridor_yaw,
                float(regional["car1_start_before_junction_m"]),
                float(regional["route_exit_distance_m"]),
            )
        car3_route = cross_route(
            self.corridor.second.junction,
            corridor_yaw,
            float(regional["car3_start_before_junction_m"]),
            float(regional["route_exit_distance_m"]),
        )
        car3_route = extend_route_straight(
            car3_route,
            float(regional.get("car3_route_tail_m", 100.0)),
        )

        signal_cfg = regional.get("fixed_signal_plan", {})
        if bool(signal_cfg.get("enabled", False)):
            # Bind green phases to the actual directed routes rather than
            # guessing them from a junction-centre heading.  Town03 contains
            # nearby signal groups whose pole headings are not a reliable
            # proxy for the lane controlled by each light.
            j2_reverse_green_route = cross_route(
                self.corridor.second.junction,
                corridor_yaw,
                float(regional["car3_start_before_junction_m"]),
                float(regional["route_exit_distance_m"]),
                reverse=True,
            )
            j1_green_routes = [ego_route]
            if bool(signal_cfg.get("j1_bidirectional_green", False)):
                j1_green_routes.extend(
                    _j1_opposing_green_routes(
                        self.corridor.first.junction,
                        ego_route,
                        float(signal_cfg.get("route_heading_tolerance_deg", 25.0)),
                    )
                )
            self._configure_fixed_signal_plan(
                j1_green_routes=j1_green_routes,
                j2_green_routes=[car3_route, j2_reverse_green_route],
            )

        ego_route_commands = [
            str(command)
            for command in regional.get(
                "ego_route_commands",
                [
                    "Straight",
                    "Straight",
                    "Straight",
                    "Straight",
                    "Straight",
                    "Straight",
                ],
            )
        ]
        self._spawn_cav(
            "regional_ego",
            ego_route,
            speed_difference=float(regional.get("ego_speed_difference_pct", 35.0)),
            route_commands=ego_route_commands if j2_connection is None else None,
            require_path=j2_connection is not None,
        )
        if car1_enabled:
            assert car1_route is not None
            self._spawn_cav(
                "regional_car1",
                car1_route,
                speed_difference=float(regional.get("car1_speed_difference_pct", 15.0)),
            )
        self._spawn_cav(
            "regional_car3",
            car3_route,
            speed_difference=float(regional.get("car3_speed_difference_pct", -5.0)),
        )
        self._spawn_support_traffic(support_route, corridor_yaw)
        self._spawn_background(int(regional["background_vehicle_count"]))

    def _setup_lane_traffic(self, plan: dict) -> None:
        from .lane_traffic import resolve_vehicle_route, traffic_manager_path

        carla_map = self.world.get_map()
        routes = {role: resolve_vehicle_route(carla_map, spec)
                  for role, spec in plan["vehicles"].items()}
        # Retain CARLA's mutually exclusive native light groups and priorities.
        # Shorter cycles give transverse approaches a chance in a 60 s clip.
        junction_ids = set(plan["junction_ids"])
        managed_roles = routes if "layout" in plan else self.cfg["regional"]["agent_sensors"]
        for role in managed_roles:
            junction_ids.update(wp.get_junction().id for wp in routes[role] if wp.is_junction)
        lights = {light.id: light for junction in sorted(junction_ids)
                  for light in self.world.get_traffic_lights_in_junction(junction)}
        for light in tuple(lights.values()):
            lights.update((lamp.id, lamp) for lamp in light.get_group_traffic_lights())
        cycle = self.cfg["regional"]["native_signal_cycle_s"]
        self._native_signal_times = [
            (light, light.get_green_time(), light.get_yellow_time(), light.get_red_time())
            for light in lights.values()
        ]
        for light in lights.values():
            light.set_green_time(float(cycle["green"]))
            light.set_yellow_time(float(cycle["yellow"]))
            light.set_red_time(float(cycle["red"]))
        self.world.reset_all_traffic_lights()
        fixed_grid_mode = self.cfg.get("collection", {}).get("mode") == "fixed_grid"
        spawn_roles = _fixed_grid_spawn_order(plan["vehicles"]) if fixed_grid_mode else list(routes)
        for role in spawn_roles:
            route = routes[role]
            spec = plan["vehicles"][role]
            if "junction_id" in spec:
                crossing = [i for i, wp in enumerate(route)
                            if wp.is_junction and wp.get_junction().id == spec["junction_id"]]
                last_in_first_crossing = next(
                    (i for i, following in zip(crossing, crossing[1:]) if following != i + 1),
                    crossing[-1] if crossing else len(route) - 1,
                )
                if last_in_first_crossing == len(route) - 1:
                    raise ValueError(f"{role} does not leave its designated junction")
                p = route[last_in_first_crossing + 1].transform.location
                self._lane_crossings[role] = [float(p.x), float(p.y), float(p.z)]
            fixed_target = (
                self.cfg.get("collection", {}).get("mode") == "fixed_grid"
                and spec["group"] == "side"
            )
            backoff_offsets = plan.get("spawn_backoff_offsets_m", [0.0]) if fixed_target else [0.0]
            forward_limit = float(plan.get("spawn_forward_limit_m", 0.0)) if fixed_target else 0.0
            minimum_remaining = float(spec.get("minimum_route_length_m", 0.0)) if fixed_target else 0.0
            if fixed_target:
                forward_limit, minimum_remaining = _fixed_grid_spawn_limits(
                    role,
                    spec,
                    plan["vehicles"],
                    float(self.cfg["regional"]["duration_s"]),
                    forward_limit,
                    minimum_remaining,
                )
            self._spawn_cav(
                role,
                route,
                speed_difference=0.0,
                require_path=True,
                desired_speed_mps=spec["speed_mps"],
                blueprint_patterns=spec.get("blueprints"),
                tm_path=traffic_manager_path(route),
                spawn_backoff_offsets_m=backoff_offsets,
                spawn_forward_limit_m=forward_limit,
                spawn_required_junction=spec.get("junction_id") if fixed_target else None,
                spawn_minimum_remaining_m=minimum_remaining,
            )

    @property
    def ego(self) -> Any:
        return self.routes["regional_ego"].actor

    def metadata(self) -> dict[str, Any]:
        from .lane_traffic import compress_route_segments, route_junction_sequence

        return {
            "corridor": self.corridor.as_dict(),
            "routes": {
                role: {
                    "actor_id": int(item.actor.id),
                    "color": item.color,
                    "spawn_backoff_m": float(item.spawn_backoff_m),
                    "spawn_forward_m": float(item.spawn_forward_m),
                    "spawn_height_offset_m": float(item.spawn_height_offset_m),
                    "xyz": [[float(p.x), float(p.y), float(p.z)] for p in item.path],
                    "junction_sequence": route_junction_sequence(item.waypoints or []),
                    "lane_segments": compress_route_segments(item.waypoints or []),
                    **({"junction_exit_xyz": self._lane_crossings[role]}
                       if role in self._lane_crossings else {}),
                }
                for role, item in self.routes.items()
            },
            "owned_actor_ids": [int(actor.id) for actor in self.actors],
            "fixed_signal_plan": self.fixed_signal_metadata(),
        }

    def actor_states(self) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for actor in self.actors:
            try:
                transform = actor.get_transform()
                velocity = actor.get_velocity()
            except RuntimeError:
                continue
            output.append(
                {
                    "actor_id": int(actor.id),
                    "track_id": int(actor.id),
                    "type_id": actor.type_id,
                    "role_name": actor.attributes.get("role_name", ""),
                    "location": [
                        float(transform.location.x),
                        float(transform.location.y),
                        float(transform.location.z),
                    ],
                    "rotation": [
                        float(transform.rotation.roll),
                        float(transform.rotation.pitch),
                        float(transform.rotation.yaw),
                    ],
                    "velocity": [float(velocity.x), float(velocity.y), float(velocity.z)],
                    "bbox_extent": [
                        float(actor.bounding_box.extent.x),
                        float(actor.bounding_box.extent.y),
                        float(actor.bounding_box.extent.z),
                    ],
                }
            )
        return output

    def close(self) -> None:
        self.release_fixed_signal_plan()
        for actor in reversed(self.actors):
            try:
                actor.destroy()
            except Exception:
                pass
        self.actors.clear()
        self.routes.clear()

    def _spawn_support_traffic(self, ego_route: list[Any], corridor_yaw: float) -> None:
        """Create deterministic legal traffic at the early and late service areas.

        Every support vehicle exists from the beginning. Different start
        distances and speeds make them enter the service area at different
        times without teleporting or time-triggered spawning.
        """
        regional = self.cfg["regional"]
        for spec in regional.get("support_vehicles", []):
            role = str(spec["role"])
            route_kind = str(spec["route"])
            if route_kind in {"j2_cross", "j2_cross_reverse"}:
                route = cross_route(
                    self.corridor.second.junction,
                    corridor_yaw,
                    float(spec["start_offset_m"]),
                    float(regional["route_exit_distance_m"]),
                    reverse=route_kind.endswith("_reverse"),
                )
            elif route_kind == "j1_cross":
                route = cross_route(
                    self.corridor.first.junction,
                    corridor_yaw,
                    float(spec["start_offset_m"]),
                    float(regional["route_exit_distance_m"]),
                )
            elif route_kind == "corridor_forward":
                route = _route_suffix_after_distance(
                    ego_route,
                    float(spec["start_offset_m"]),
                )
            elif route_kind == "corridor_behind_ego":
                start = waypoint_before(ego_route[0], float(spec["start_offset_m"]))
                route = [start, *ego_route]
            elif route_kind == "corridor_oncoming":
                reference = _route_suffix_after_distance(
                    ego_route,
                    float(spec["start_offset_m"]),
                )[0]
                opposite = _opposite_driving_lane(reference, self.world.get_map())
                route = extend_route_straight(
                    [opposite],
                    float(spec.get("route_tail_m", regional["route_exit_distance_m"])),
                )
            else:
                raise ValueError(f"unknown support vehicle route: {route_kind}")
            self._spawn_cav(
                role,
                route,
                speed_difference=float(spec.get("speed_difference_pct", 20.0)),
                required=bool(spec.get("required", False)),
                blueprint_patterns=[str(item) for item in spec.get("blueprints", [])] or None,
            )

    def _spawn_cav(
        self,
        role: str,
        route: list[Any],
        speed_difference: float,
        required: bool = True,
        blueprint_patterns: list[str] | None = None,
        route_commands: list[str] | None = None,
        require_path: bool = False,
        desired_speed_mps: float | None = None,
        tm_path: list[Any] | None = None,
        spawn_backoff_offsets_m: list[float] | None = None,
        spawn_forward_limit_m: float = 0.0,
        spawn_required_junction: int | None = None,
        spawn_minimum_remaining_m: float = 0.0,
    ) -> None:
        import carla

        patterns = {
            "regional_ego": ["vehicle.lincoln.mkz_2020", "vehicle.tesla.model3", "vehicle.*"],
            "regional_car1": ["vehicle.audi.a2", "vehicle.mini.cooper_s_2021", "vehicle.*"],
            "regional_car3": ["vehicle.mercedes.coupe_2020", "vehicle.nissan.patrol", "vehicle.*"],
            "regional_cav2_blocker": [
                "vehicle.mitsubishi.fusorosa",
                "vehicle.mercedes.sprinter",
                "vehicle.carlamotors.european_hgv",
            ],
            "regional_east_front": ["vehicle.audi.a2", "vehicle.mini.cooper_s", "vehicle.*"],
            "regional_east_rear": ["vehicle.micro.microlino", "vehicle.audi.a2", "vehicle.*"],
            "regional_south_1": ["vehicle.mini.cooper_s", "vehicle.audi.a2", "vehicle.*"],
            "regional_south_2": ["vehicle.micro.microlino", "vehicle.citroen.c3", "vehicle.*"],
            "regional_south_3": ["vehicle.audi.a2", "vehicle.mini.cooper_s", "vehicle.*"],
        }
        blueprint = self._blueprint(
            blueprint_patterns or patterns.get(role, self.ORDINARY_VEHICLE_PATTERNS)
        )
        self._set_role(blueprint, role)
        route_candidates = _spawn_route_candidates(
            route, spawn_backoff_offsets_m or [0.0],
            forward_limit_m=spawn_forward_limit_m,
            required_junction=spawn_required_junction,
            minimum_remaining_m=spawn_minimum_remaining_m,
        )
        fixed_target = spawn_forward_limit_m > 0.0
        # Query existing actors once. Include the actors created in this setup:
        # their handles are authoritative even before the first simulation tick.
        existing = {int(item.id): item for item in self.actors}
        if fixed_target:
            existing.update((int(item.id), item)
                            for item in self.world.get_actors().filter("vehicle.*"))
        # Separate following traffic on a lane. Adjacent legal lanes are
        # allowed to carry cars side-by-side; CARLA checks their actual hulls.
        occupied = []
        if fixed_target:
            carla_map = self.world.get_map()
            for item in existing.values():
                location = item.get_location()
                waypoint = carla_map.get_waypoint(location)
                if waypoint is not None:
                    occupied.append((item, location, (int(waypoint.road_id), int(waypoint.lane_id))))
        attempted_positions = []
        actor = None
        spawn_shift_m = 0.0
        spawn_height_offset_m = 0.25
        for shift_m, candidate_route in route_candidates:
            start = candidate_route[0].transform
            blockers = [
                str(other.attributes.get("role_name", "")) or str(other.id)
                for other, location, lane in occupied
                if lane == (int(candidate_route[0].road_id), int(candidate_route[0].lane_id))
                and float(location.distance(start.location)) < 9.0
            ]
            details = {
                "shift_m": round(shift_m, 2),
                "xyz": [round(float(v), 3) for v in
                        (start.location.x, start.location.y, start.location.z)],
                "road_id": int(candidate_route[0].road_id),
                "lane_id": int(candidate_route[0].lane_id),
            }
            if blockers:
                attempted_positions.append({**details, "blocked_by": blockers})
                continue
            # The waypoint elevation is not a guarantee that a vehicle's
            # collision hull clears the road mesh. Use a small lift, then let
            # the normal warmup settle the vehicle under physics.
            for lift in ((0.25, 0.6, 1.0) if fixed_target else (0.25,)):
                transform = carla.Transform(
                    carla.Location(
                        x=float(start.location.x),
                        y=float(start.location.y),
                        z=float(start.location.z + lift),
                    ),
                    start.rotation,
                )
                actor = self.world.try_spawn_actor(blueprint, transform)
                attempted_positions.append({**details, "lift_m": lift, "spawned": actor is not None})
                if actor is not None:
                    route = candidate_route
                    spawn_shift_m = float(shift_m)
                    spawn_height_offset_m = lift
                    break
            if actor is not None:
                break

        if actor is None:
            message = (
                f"failed to spawn {role} ({blueprint.id}); "
                f"no collision-free legal start among {len(route_candidates)} route candidates "
                f"(forward_limit_m={spawn_forward_limit_m:g}, "
                f"minimum_remaining_m={spawn_minimum_remaining_m:g}); "
                f"attempts={attempted_positions}"
            )
            if required:
                raise RuntimeError(message)
            print(f"WARNING: {message}; continuing without this support vehicle")
            return
        if spawn_shift_m != 0.0 or spawn_height_offset_m != 0.25:
            print(
                f"Adjusted {role} spawn: upstream_shift={spawn_shift_m:.1f} m "
                f"(negative means forward), lift={spawn_height_offset_m:.2f} m; "
                f"road={route[0].road_id} lane={route[0].lane_id}"
            )
        if spawn_shift_m != 0.0 and tm_path is not None:
            from .lane_traffic import traffic_manager_path
            tm_path = traffic_manager_path(route)
        self.actors.append(actor)
        path = route_locations(route, spacing_m=2.0)
        actor.set_autopilot(True, int(self.cfg["carla"]["traffic_manager_port"]))
        self.tm.auto_lane_change(actor, False)
        if desired_speed_mps is None:
            self.tm.vehicle_percentage_speed_difference(actor, float(speed_difference))
        else:
            self.tm.set_desired_speed(actor, float(desired_speed_mps) * 3.6)
        self.tm.distance_to_leading_vehicle(actor, 3.0)
        try:
            if route_commands:
                # Traffic Manager otherwise chooses a random branch whenever
                # its local path reaches a junction.  Give Ego explicit
                # decisions for J1, J2 and the junctions beyond this clip.
                self.tm.set_route(actor, list(route_commands))
            else:
                self.tm.set_path(actor, tm_path if tm_path is not None else path[1:])
        except (AttributeError, RuntimeError) as error:
            if require_path:
                raise RuntimeError(f"TrafficManager could not set the configured route for {role}") from error
            if route_commands:
                print(f"WARNING: TrafficManager.set_route failed for {role}: {error}")
                print("         Falling back to the imported waypoint path.")
                try:
                    self.tm.set_path(actor, path[1:])
                except (AttributeError, RuntimeError) as path_error:
                    print(f"WARNING: TrafficManager.set_path failed for {role}: {path_error}")
            else:
                print(f"WARNING: TrafficManager.set_path failed for {role}: {error}")
                print("         Vehicle will continue with TrafficManager's default route.")
        self.routes[role] = VehicleRoute(
            role=role,
            actor=actor,
            path=path,
            color=self.COLORS.get(role, "#64748b"),
            waypoints=route,
            spawn_backoff_m=max(0.0, spawn_shift_m),
            spawn_forward_m=max(0.0, -spawn_shift_m),
            spawn_height_offset_m=spawn_height_offset_m,
        )

    def _configure_fixed_signal_plan(
        self,
        j1_green_routes: list[list[Any]],
        j2_green_routes: list[list[Any]],
    ) -> None:
        """Keep J1 open for Ego and switch J2 from transverse to corridor.

        Each phase is bound to concrete CARLA road/lane IDs from the routes
        used by TrafficManager. This avoids selecting a nearby pole group or
        inferring the controlled lane from traffic-light actor rotation.
        """
        regional_cfg = self.cfg["regional"]
        plan_cfg = regional_cfg.get("fixed_signal_plan", {})
        self._fixed_signal_states.clear()
        if not bool(plan_cfg.get("enabled", False)):
            return

        import carla

        tolerance = float(plan_cfg.get("route_heading_tolerance_deg", 25.0))
        groups: list[tuple[str, Any, list[list[Any]]]] = [
            ("J1_ego_green", self.corridor.first, j1_green_routes),
            ("J2_cross_green", self.corridor.second, j2_green_routes),
        ]
        seen_ids: set[int] = set()
        for label, junction_info, green_routes in groups:
            lights = _traffic_lights_in_junction(self.world, junction_info)
            group_ids = {int(light.id) for light in lights}
            overlap = seen_ids.intersection(group_ids)
            if overlap:
                raise RuntimeError(
                    f"fixed-signal junction groups overlap at traffic lights {sorted(overlap)}"
                )
            seen_ids.update(group_ids)
            green_count = 0
            red_count = 0
            for light in lights:
                stop_waypoints = list(light.get_stop_waypoints())
                is_green = any(
                    _light_controls_route(
                        stop_waypoints,
                        route,
                        heading_tolerance_deg=tolerance,
                    )
                    for route in green_routes
                )
                early_expected = (
                    carla.TrafficLightState.Green
                    if is_green
                    else carla.TrafficLightState.Red
                )
                late_expected = early_expected
                if label == "J2_cross_green":
                    late_expected = (
                        carla.TrafficLightState.Red
                        if is_green
                        else carla.TrafficLightState.Green
                    )
                green_count += int(is_green)
                red_count += int(not is_green)
                self._fixed_signal_states[int(light.id)] = {
                    "actor": light,
                    "expected": early_expected,
                    "early_expected": early_expected,
                    "late_expected": late_expected,
                    "junction": label,
                    "green_route_lane_keys": sorted(
                        {
                            (int(waypoint.road_id), int(waypoint.lane_id))
                            for route in green_routes
                            for waypoint in route
                        }
                    ),
                    "stop_lane_keys": [
                        (int(waypoint.road_id), int(waypoint.lane_id))
                        for waypoint in stop_waypoints
                    ],
                    "stop_yaws": [
                        float(waypoint.transform.rotation.yaw)
                        for waypoint in stop_waypoints
                    ],
                }
            if green_count == 0 or red_count == 0:
                raise RuntimeError(
                    f"{label} route-to-signal mapping is ambiguous: "
                    f"green={green_count}, red={red_count}"
                )
            early_green_ids = sorted(
                light_id
                for light_id, record in self._fixed_signal_states.items()
                if record["junction"] == label
                and record["early_expected"] == carla.TrafficLightState.Green
            )
            late_green_ids = sorted(
                light_id
                for light_id, record in self._fixed_signal_states.items()
                if record["junction"] == label
                and record["late_expected"] == carla.TrafficLightState.Green
            )
            if (
                label == "J1_ego_green"
                and bool(plan_cfg.get("j1_bidirectional_green", False))
                and (
                    len(early_green_ids) != 2
                    or early_green_ids != late_green_ids
                )
            ):
                raise RuntimeError(
                    "J1 bidirectional-green mapping failed: expected exactly "
                    "two longitudinal green lights for the whole clip, "
                    f"early={early_green_ids}, late={late_green_ids}"
                )
            print(
                f"Fixed signals {label}: early_green={early_green_ids}, "
                f"late_green={late_green_ids}"
            )

        # TrafficLight.get_state() exposes the state from the last server
        # tick. Do not assert here: these assignments have not reached a tick
        # yet. Preview/collection validate them immediately after the first
        # synchronous world.tick().
        self.apply_fixed_signal_plan(0.0)

    def _set_expected_signal_phase(self, elapsed_s: float) -> None:
        if not self._fixed_signal_states:
            return
        previous_phase = self._active_signal_phase
        phase = (
            "j2_corridor_green"
            if float(elapsed_s) >= self._signal_switch_time_s
            else "j2_cross_green"
        )
        self._active_signal_phase = phase
        if phase != previous_phase:
            print(
                f"Traffic-light phase switch at t={float(elapsed_s):.1f}s: "
                f"{previous_phase} -> {phase}"
            )
        for record in self._fixed_signal_states.values():
            early = record.get("early_expected", record.get("expected"))
            late = record.get("late_expected", early)
            record["expected"] = (
                late
                if phase == "j2_corridor_green"
                and record.get("junction") == "J2_cross_green"
                else early
            )

    def apply_fixed_signal_plan(self, elapsed_s: float = 0.0) -> None:
        self._set_expected_signal_phase(float(elapsed_s))
        if self._fixed_signal_states and not self._traffic_lights_frozen:
            # CARLA freezes every traffic light in the scene through any
            # TrafficLight actor.  This is intentional for this controlled
            # clip: otherwise the Unreal signal controller can advance a
            # manually assigned state to Yellow during the very next tick.
            anchor = next(iter(self._fixed_signal_states.values()))["actor"]
            if anchor.is_alive:
                anchor.freeze(True)
                self._traffic_lights_frozen = True
        for record in self._fixed_signal_states.values():
            light = record["actor"]
            if light.is_alive:
                light.set_state(record["expected"])

    def assert_fixed_signal_plan(self, elapsed_s: float = 0.0) -> None:
        self._set_expected_signal_phase(float(elapsed_s))
        mismatches: list[str] = []
        for light_id, record in self._fixed_signal_states.items():
            light = record["actor"]
            if not light.is_alive:
                mismatches.append(f"{light_id}:destroyed")
                continue
            actual = light.get_state()
            if actual != record["expected"]:
                mismatches.append(
                    f"{light_id}:{_traffic_light_state_name(actual)}!="
                    f"{_traffic_light_state_name(record['expected'])}"
                )
        if mismatches:
            raise RuntimeError("fixed traffic-light plan drifted: " + ", ".join(mismatches))

    def fixed_signal_metadata(self) -> list[dict[str, Any]]:
        return [
            {
                "traffic_light_id": int(light_id),
                "junction": str(record["junction"]),
                "expected_state": _traffic_light_state_name(record["expected"]),
                "early_expected_state": _traffic_light_state_name(
                    record.get("early_expected", record["expected"])
                ),
                "late_expected_state": _traffic_light_state_name(
                    record.get("late_expected", record["expected"])
                ),
                "switch_time_s": float(self._signal_switch_time_s),
                "green_route_lane_keys": [
                    [int(road_id), int(lane_id)]
                    for road_id, lane_id in record["green_route_lane_keys"]
                ],
                "stop_lane_keys": [
                    [int(road_id), int(lane_id)]
                    for road_id, lane_id in record["stop_lane_keys"]
                ],
                "stop_yaws": [float(yaw) for yaw in record["stop_yaws"]],
            }
            for light_id, record in sorted(self._fixed_signal_states.items())
        ]

    def fixed_signal_states(self) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for light_id, record in sorted(self._fixed_signal_states.items()):
            light = record["actor"]
            output.append(
                {
                    "traffic_light_id": int(light_id),
                    "junction": str(record["junction"]),
                    "expected_state": _traffic_light_state_name(record["expected"]),
                    "phase": str(self._active_signal_phase),
                    "switch_time_s": float(self._signal_switch_time_s),
                    "actual_state": (
                        _traffic_light_state_name(light.get_state())
                        if light.is_alive
                        else "Destroyed"
                    ),
                }
            )
        return output

    def native_signal_states(self) -> list[dict[str, Any]]:
        if "layout" not in (self.cfg["regional"].get("lane_traffic") or {}):
            return []
        return [
            {"traffic_light_id": int(light.id), "junction": None, "phase": "native",
             "actual_state": _traffic_light_state_name(light.get_state()) if light.is_alive else "Destroyed",
             "expected_state": None}
            for light, *_ in self._native_signal_times
        ]

    def release_fixed_signal_plan(self) -> None:
        if self._native_signal_times:
            for light, green, yellow, red in self._native_signal_times:
                light.set_green_time(green)
                light.set_yellow_time(yellow)
                light.set_red_time(red)
            self._native_signal_times.clear()
            self.world.reset_all_traffic_lights()
        if not self._fixed_signal_states:
            return
        if self._traffic_lights_frozen:
            try:
                anchor = next(iter(self._fixed_signal_states.values()))["actor"]
                if anchor.is_alive:
                    anchor.freeze(False)
            except RuntimeError:
                pass
            self._traffic_lights_frozen = False
        try:
            self.world.reset_all_traffic_lights()
        except RuntimeError:
            pass
        self._fixed_signal_states.clear()
        self._active_signal_phase = "j2_cross_green"

    def _spawn_background(self, requested: int) -> None:
        center = np.asarray(self.corridor.center[:2], dtype=np.float64)
        radius = float(self.cfg["regional"]["background_spawn_radius_m"])
        spawn_points = list(self.world.get_map().get_spawn_points())
        self._rng.shuffle(spawn_points)
        spawned = 0
        for transform in spawn_points:
            if spawned >= requested:
                break
            xy = np.asarray([transform.location.x, transform.location.y], dtype=np.float64)
            if float(np.linalg.norm(xy - center)) > radius:
                continue
            if any(transform.location.distance(item.actor.get_location()) < 10.0 for item in self.routes.values()):
                continue
            blueprint = self._blueprint(self.ORDINARY_VEHICLE_PATTERNS)
            self._set_role(blueprint, "regional_background")
            actor = self.world.try_spawn_actor(blueprint, transform)
            if actor is None:
                continue
            actor.set_autopilot(True, int(self.cfg["carla"]["traffic_manager_port"]))
            self.tm.vehicle_percentage_speed_difference(actor, float(self._rng.uniform(-8.0, 18.0)))
            self.tm.distance_to_leading_vehicle(actor, float(self._rng.uniform(2.5, 5.0)))
            self.actors.append(actor)
            spawned += 1
        print(f"Background traffic: requested={requested}, spawned={spawned}")
        minimum = int(self.cfg["regional"].get("minimum_background_spawned", 0))
        if spawned < minimum:
            raise RuntimeError(
                f"only {spawned}/{requested} background vehicles spawned; "
                f"the dense-scene minimum is {minimum}. Select another corridor or reduce the minimum."
            )

    def _blueprint(self, patterns: list[str]) -> Any:
        library = self.world.get_blueprint_library()
        for pattern in patterns:
            matches = [bp for bp in library.filter(pattern) if _safe_vehicle(bp)]
            if matches:
                matches.sort(key=lambda item: item.id)
                blueprint = matches[self._rng.randrange(len(matches))]
                if blueprint.has_attribute("color"):
                    colors = list(blueprint.get_attribute("color").recommended_values)
                    if colors:
                        blueprint.set_attribute("color", self._rng.choice(colors))
                return blueprint
        raise RuntimeError(f"no safe CARLA vehicle blueprint matches {patterns}")

    @staticmethod
    def _set_role(blueprint: Any, role: str) -> None:
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role)

    def _destroy_stale_owned_actors(self) -> None:
        for actor in self.world.get_actors():
            if actor.attributes.get("role_name", "").startswith("regional_"):
                try:
                    actor.destroy()
                except Exception:
                    pass



def _j1_opposing_green_routes(
    junction: Any, ego_route: list[Any], tolerance_deg: float = 25.0
) -> list[list[Any]]:
    """Return only the legal straight approach opposite to Ego at J1."""
    import carla

    straight_pairs = [
        (entry, exit_wp)
        for entry, exit_wp in junction.get_waypoints(carla.LaneType.Driving)
        if _directed_heading_error_deg(
            entry.transform.rotation.yaw, exit_wp.transform.rotation.yaw
        ) <= 35.0
    ]
    ego_pairs = [
        pair
        for pair in straight_pairs
        if _light_controls_route(
            [pair[0]], ego_route, heading_tolerance_deg=tolerance_deg
        )
    ]
    if not ego_pairs:
        raise RuntimeError("J1 bidirectional mapping: no straight entry matches Ego route")

    ego_yaw = float(ego_pairs[0][0].transform.rotation.yaw)
    if any(
        _directed_heading_error_deg(pair[0].transform.rotation.yaw, ego_yaw)
        > tolerance_deg
        for pair in ego_pairs
    ):
        raise RuntimeError("J1 bidirectional mapping: Ego matches multiple approaches")

    opposing_pairs = [
        pair
        for pair in straight_pairs
        if _directed_heading_error_deg(
            pair[0].transform.rotation.yaw, ego_yaw + 180.0
        ) <= tolerance_deg
    ]
    if not opposing_pairs:
        raise RuntimeError("J1 bidirectional mapping: no legal opposite approach")

    return [
        [waypoint_before(entry, 20.0), entry, exit_wp, waypoint_after(exit_wp, 20.0)]
        for entry, exit_wp in opposing_pairs
    ]


def _traffic_lights_in_junction(world: Any, junction_info: Any) -> list[Any]:
    """Return exactly the lights registered to one OpenDRIVE junction."""
    lights = list(
        world.get_traffic_lights_in_junction(int(junction_info.junction_id))
    )
    if not lights:
        raise RuntimeError(
            f"junction {junction_info.junction_id} has no registered traffic lights"
        )
    return sorted(lights, key=lambda light: int(light.id))


def _directed_heading_error_deg(candidate_yaw: float, route_yaw: float) -> float:
    return abs((float(candidate_yaw) - float(route_yaw) + 180.0) % 360.0 - 180.0)


def _light_controls_route(
    stop_waypoints: list[Any],
    route: list[Any],
    *,
    heading_tolerance_deg: float = 25.0,
    fallback_distance_m: float = 8.0,
) -> bool:
    """Match a traffic light's stop lanes to a concrete directed route."""
    route_lane_keys = {
        (int(waypoint.road_id), int(waypoint.lane_id))
        for waypoint in route
    }
    if any(
        (int(stop.road_id), int(stop.lane_id)) in route_lane_keys
        for stop in stop_waypoints
    ):
        return True

    # Some OpenDRIVE stop lines sit just across a road-section boundary and
    # therefore have a different road_id. Use a tight directed geometric
    # fallback; opposite lanes cannot match because heading is directional.
    for stop in stop_waypoints:
        stop_location = stop.transform.location
        stop_yaw = float(stop.transform.rotation.yaw)
        for waypoint in route:
            if (
                stop_location.distance(waypoint.transform.location)
                <= float(fallback_distance_m)
                and _directed_heading_error_deg(
                    stop_yaw,
                    float(waypoint.transform.rotation.yaw),
                )
                <= float(heading_tolerance_deg)
            ):
                return True
    return False

def _axis_heading_error_deg(candidate_yaw: float, axis_yaw: float) -> float:
    """Angular error to an undirected road axis (yaw and yaw+180 are equal)."""
    delta = abs((float(candidate_yaw) - float(axis_yaw) + 180.0) % 360.0 - 180.0)
    return min(delta, abs(180.0 - delta))


def _traffic_light_state_name(state: Any) -> str:
    return str(state).rsplit(".", 1)[-1]


def _route_yaw(route: tuple[Any, ...]) -> float:
    start = route[0].transform.location
    end = route[-1].transform.location
    return float(np.degrees(np.arctan2(end.y - start.y, end.x - start.x)))


def _route_suffix_after_distance(route: list[Any], distance_m: float) -> list[Any]:
    """Return the legal remainder starting at an exact metric route position.

    This is used only to distribute ordinary traffic along the already chosen
    Ego corridor. CARLA route anchors can be tens of metres apart, so selecting
    the next anchor would collapse several requested offsets onto one spawn
    point. We instead ask the starting waypoint for the legal waypoint at the
    residual distance inside that segment.
    """
    if len(route) < 2:
        raise ValueError("route requires at least two waypoints")
    target = max(0.0, float(distance_m))
    traveled = 0.0
    for index, (start, end) in enumerate(zip(route[:-1], route[1:])):
        segment_m = float(start.transform.location.distance(end.transform.location))
        if traveled + segment_m + 1e-6 < target:
            traveled += segment_m
            continue
        residual_m = min(max(target - traveled, 0.0), segment_m)
        if residual_m <= 0.25:
            exact = start
        elif segment_m - residual_m <= 0.25:
            exact = end
        else:
            options = list(start.next(residual_m))
            exact = (
                min(
                    options,
                    key=lambda waypoint: waypoint.transform.location.distance(
                        end.transform.location
                    ),
                )
                if options
                else end
            )
        return _deduplicate_route([exact, *route[index + 1 :]])
    return list(route[-2:])


def _deduplicate_route(route: list[Any]) -> list[Any]:
    output: list[Any] = []
    for waypoint in route:
        if (
            output
            and waypoint.transform.location.distance(output[-1].transform.location) < 0.5
        ):
            continue
        output.append(waypoint)
    return output


def _opposite_driving_lane(reference: Any, carla_map: Any) -> Any:
    """Find a nearby legal driving lane whose travel direction is opposite.

    Adjacent lanes are preferred. A local map search is used as a fallback for
    divided roads where CARLA's left/right lane links stop at a median.
    """
    import carla

    reference_yaw = float(reference.transform.rotation.yaw)
    candidates: list[Any] = []
    for accessor in ("get_left_lane", "get_right_lane"):
        current = reference
        for _ in range(8):
            current = getattr(current, accessor)()
            if current is None:
                break
            if (
                current.lane_type == carla.LaneType.Driving
                and _heading_is_opposite(reference_yaw, current.transform.rotation.yaw)
            ):
                candidates.append(current)
                break
    if not candidates:
        origin = reference.transform.location
        candidates = [
            waypoint
            for waypoint in carla_map.generate_waypoints(2.0)
            if not waypoint.is_junction
            and waypoint.lane_type == carla.LaneType.Driving
            and origin.distance(waypoint.transform.location) <= 18.0
            and _heading_is_opposite(reference_yaw, waypoint.transform.rotation.yaw)
        ]
    if not candidates:
        raise RuntimeError(
            "no legal oncoming lane found near the selected corridor; "
            "choose another corridor_rank"
        )
    origin = reference.transform.location
    return min(
        candidates,
        key=lambda waypoint: origin.distance(waypoint.transform.location),
    )


def _heading_is_opposite(reference_yaw: float, candidate_yaw: float) -> bool:
    delta = abs((float(candidate_yaw) - float(reference_yaw) + 180.0) % 360.0 - 180.0)
    return delta >= 135.0


def _safe_vehicle(blueprint: Any) -> bool:
    # ``str(ActorAttribute)`` is not stable across CARLA PythonAPI builds. In
    # some 0.9.16 packages it renders the whole attribute object rather than
    # just ``car``/``truck`` and consequently rejected every vehicle.*
    if not str(blueprint.id).startswith("vehicle."):
        return False
    if blueprint.has_attribute("number_of_wheels"):
        try:
            return int(blueprint.get_attribute("number_of_wheels").as_int()) >= 4
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return True
    return True
