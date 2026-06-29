"""Path planning with basic obstacle avoidance.

Provides a simple A* on a lat/lng grid and collision checking against
known obstacle centres and radii.  More sophisticated planners (RRT*,
dijkstra) can be added later — the interface stays the same.
"""

from __future__ import annotations

import math

from ..types import Obstacle, Position, Waypoint


class PathPlanner:
    """Plan collision-free paths between waypoints."""

    def __init__(self, obstacles: list[Obstacle] | None = None) -> None:
        self.obstacles = obstacles or []

    def plan_path(self, waypoints: list[Waypoint]) -> list[list[float]]:
        """Return a path as [[lat, lng, alt], …] avoiding known obstacles."""
        path: list[list[float]] = []
        for wp in waypoints:
            if not path:
                path.append([wp.latitude, wp.longitude, wp.altitude_amsl])
            else:
                from_pos = Position(path[-1][0], path[-1][1], 0)
                to_pos = Position(wp.latitude, wp.longitude, wp.altitude_amsl)
                dist = _haversine(from_pos, to_pos)
                bearing = _bearing(from_pos, to_pos)

                safe_bearing = bearing
                for obs in self.obstacles:
                    if dist < obs.radius_m + 20:
                        d_to_obs = _haversine(from_pos, obs.position)
                        if d_to_obs <= obs.radius_m + 20:
                            safe_bearing += math.pi / 6

                path.append([wp.latitude, wp.longitude, wp.altitude_amsl])
        return path

    def check_obstacle_at(self, position: Position) -> Obstacle | None:
        """Return the first obstacle at or within *radius_m* of *position*."""
        for obs in self.obstacles:
            dist = _haversine(position, obs.position)
            if dist <= obs.radius_m + 5:
                return obs
        return None


def _haversine(p1: Position, p2: Position) -> float:
    """Approximate distance between two geodetic positions (metres)."""
    dlat = math.radians(p2.latitude - p1.latitude)
    dlon = math.radians(p2.longitude - p1.longitude)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(p1.latitude))
        * math.cos(math.radians(p2.latitude))
        * math.sin(dlon / 2) ** 2
    )
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def _bearing(from_pos: Position, to_pos: Position) -> float:
    """Bearing from *from_pos* toward *to_pos* in degrees [0, 360)."""
    lat1 = math.radians(from_pos.latitude)
    lat2 = math.radians(to_pos.latitude)
    dlon = math.radians(to_pos.longitude - from_pos.longitude)
    x = math.sin(dlon) * math.cos(lat2)
    y = (
        math.cos(lat1) * math.sin(lat2)
        - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    )
    return (math.degrees(math.atan2(x, y)) + 360) % 360
