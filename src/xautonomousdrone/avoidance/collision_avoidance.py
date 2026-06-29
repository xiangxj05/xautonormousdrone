"""Collision detection and avoidance logic.

Checks the drone's projected path against known obstacles (buildings,
terrain, no-fly zones) and commands evasive maneuvers when necessary.
"""

from __future__ import annotations

import math

from ..types import Position


class Obstacle:
    """Known obstacle in WGS84 space."""

    def __init__(self, position: Position, radius_m: float) -> None:
        self.position = position
        self.radius_m = radius_m


class CollisionAvoidance:
    """Evaluate collision risk and generate avoidance commands."""

    def __init__(self, min_separation: float = 10.0) -> None:
        """Initialize with a minimum safe separation distance (metres)."""
        self.min_separation = min_separation

    def assess_risk(self, current_pos: Position, heading_deg: float,
                    obstacles: list[Obstacle] | None) -> tuple[str, float]:
        """Assess collision risk. Returns (severity, min_distance)."""
        if obstacles is None:
            obstacles = []
        min_dist: float = float("inf")
        severity: str = "none"

        for obs in obstacles:
            dist = _haversine(current_pos, obs.position)
            if dist < min_dist:
                min_dist = dist
            if dist <= self.min_separation + obs.radius_m:
                if dist <= self.min_separation * 0.5:
                    severity = "critical"
                elif dist <= self.min_separation and severity != "critical":
                    severity = "warning"

        return severity, min_dist

    def generate_avoidance_heading(self, current_pos: Position, heading_deg: float,
                                   obstacle: Obstacle) -> float:
        """Compute a new heading that steers away from *obstacle*."""
        if _haversine(current_pos, obstacle.position) > obstacle.radius_m + 50:
            return heading_deg

        current_bearing = float(heading_deg)
        obstacle_bearing = _bearing(current_pos, obstacle.position)

        left_clearance = abs((obstacle_bearing + 90) - current_bearing) % 360
        right_clearance = abs((obstacle_bearing - 90) - current_bearing) % 360

        turn_dir: float = -30 if left_clearance < right_clearance else 30
        return (current_bearing + turn_dir) % 360


def _haversine(p1: Position, p2: Position) -> float:
    """Haversine distance in metres."""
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
