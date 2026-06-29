"""Core data structures for the autonomous drone system.

All cross-module contracts flow through these types — if a module needs
to talk about position, waypoints, or flight state it should use one of
these classes rather than passing raw lat/lng/tuple objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto


@dataclass(frozen=True)
class Obstacle:
    """Known obstacle in WGS84 space."""

    position: Position
    radius_m: float  # safety margin around the obstacle centre


# ---------------------------------------------------------------------------
# Position helpers
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Position:
    """WGS84 geographic position."""

    latitude: float  # degrees
    longitude: float  # degrees
    altitude_amsl: float  # metres above mean sea level

    def distance_to(self, other: Position) -> float:
        """Approximate haversine distance in metres.

        Uses the spherical law of cosines — good enough for
        intra-mission distances (< 50 km).
        """
        dlat = math.radians(other.latitude - self.latitude)
        dlon = math.radians(other.longitude - self.longitude)
        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(math.radians(self.latitude))
            * math.cos(math.radians(other.latitude))
            * math.sin(dlon / 2) ** 2
        )
        return 2 * 6_371_000 * math.asin(math.sqrt(a))

    def bearing_to(self, other: Position) -> float:
        """Bearing in degrees from self toward *other*.

        Returns a value in ``[0, 360)`` measured clockwise from north.
        """
        lat1 = math.radians(self.latitude)
        lat2 = math.radians(other.latitude)
        dlon = math.radians(other.longitude - self.longitude)
        x = math.sin(dlon) * math.cos(lat2)
        y = (
            math.cos(lat1) * math.sin(lat2)
            - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        )
        return (math.degrees(math.atan2(x, y)) + 360) % 360


# ---------------------------------------------------------------------------
# State estimate
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class StateEstimate:
    """Current fusion of GPS, IMU, and other sensor data."""

    position: Position
    velocity_ned: tuple[float, float, float] = field(default_factory=lambda: (0.0, 0.0, 0.0))
    heading_deg: float = 0.0  # magnetic heading
    fix_type: int = 0  # GPS fix type (1=no fix .. 6=RTK)
    satellites_visible: int = 0
    battery_voltage: float = 0.0
    battery_remaining_pct: float = 0.0


# ---------------------------------------------------------------------------
# Mission primitives
# ---------------------------------------------------------------------------

class FlightMode(Enum):
    """High-level autonomous flight modes."""

    MANUAL = auto()
    RTH = auto()
    STABILIZE = auto()
    ALT_HOLD = auto()
    LOITER = auto()
    AUTO = auto()  # ArduPilot "Auto" — waypoint following


class Command(Enum):
    """High-level commands the autonomy stack can issue."""

    TAKEOFF = auto()
    LAND = auto()
    SET_WAYPOINT = auto()
    SET_LOITER = auto()
    SET_ALTITUDE = auto()
    RTH = auto()
    ARM = auto()
    DISARM = auto()
    KILL = auto()


@dataclass(slots=True)
class Waypoint:
    """A single mission waypoint."""

    latitude: float
    longitude: float
    altitude_amsl: float  # metres AMSL (ArduPilot convention)
    param1: float = 0.0  # hold time at waypoint (seconds), or speed for some modes
    param2: float = 0.0
    param3: float = 0.0
    param4: float = 0.0


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SafetyStatus:
    """Current safety assessment of the vehicle."""

    battery_remaining_pct: float
    geofence_clear: bool
    signal_strength: float  # 0-100 %
    home_position_known: bool
    gps_accuracy: str = "unknown"  # "good", "fair", "poor"

    @property
    def is_safe(self) -> bool:
        """Return True if all critical safety criteria are met."""
        return (
            self.battery_remaining_pct >= 15.0
            and self.geofence_clear
            and self.signal_strength >= 30.0
            and self.home_position_known
            and self.gps_accuracy != "poor"
        )

    @property
    def needs_rth(self) -> bool:
        """Return True if a return-to-home should be triggered."""
        return (
            self.battery_remaining_pct < 25.0
            or not self.geofence_clear
            or self.signal_strength < 10.0
            or not self.home_position_known
        )
