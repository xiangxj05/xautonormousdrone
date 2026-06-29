"""State estimation — fusion of raw sensor data into a clean pose estimate.

The state estimator receives raw GPS and IMU readings (from the
``GPSHandler``) and produces a smoothed ``StateEstimate`` that is
safe to feed to the planner.  Filtering can be added later (Kalman,
complementary) without changing the interface — the estimator always
returns the same ``StateEstimate`` dataclass.
"""

from __future__ import annotations

import collections
from typing import Any

from ..types import Position, StateEstimate


class StateEstimator:
    """Fuse sensor readings into a clean state estimate.

    Currently performs simple low-pass filtering on GPS position and
    velocity to reduce noise.  The filter coefficients are stored as
    class attributes so they can be tuned from configuration.

    Usage::

        estimator = StateEstimator()
        for raw in gps_stream():
            estimate = estimator.update(raw)
            # feed `estimate` to the planner / state machine
    """

    def __init__(self, pos_filter: float = 0.3, vel_filter: float = 0.2) -> None:
        self._pos_filter = pos_filter
        self._vel_filter = vel_filter
        self._last_pos: Position | None = None
        self._last_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        # Circular buffer for median altitude filtering (reject outliers).
        self._alt_buffer: collections.deque[float] = collections.deque(maxlen=10)

    def update(self, raw_data: dict[str, Any]) -> StateEstimate:
        """Process a raw sensor data dict and return a smoothed estimate.

        Expected keys in *raw_data*::

            lat, lon (or lng), alt (altitude_amsl)
            vx, vy, vz (velocity NED, metres/s)
            heading_deg, fix_type, satellites_visible
            battery_voltage, battery_remaining_pct

        Any missing keys default to zero or sensible values.
        """
        lat = float(raw_data.get("lat", raw_data.get("latitude", 0)))
        lng = float(raw_data.get("lng", raw_data.get("lon", raw_data.get("longitude", 0))))
        alt = float(raw_data.get("alt", raw_data.get("altitude_amsl", 0)))

        vx = float(raw_data.get("vx", 0))
        vy = float(raw_data.get("vy", 0))
        vz = float(raw_data.get("vz", 0))

        heading_deg = float(raw_data.get("heading_deg", 0))
        fix_type = int(raw_data.get("fix_type", 0))
        satellites_visible = int(raw_data.get("satellites_visible", 0))
        battery_voltage = float(raw_data.get("battery_voltage", 0))
        battery_remaining_pct = float(raw_data.get("battery_remaining_pct", 0))

        # Low-pass filter position.
        if self._last_pos is not None:
            lat = self._pos_filter * lat + (1 - self._pos_filter) * self._last_pos.latitude
            lng = self._pos_filter * lng + (1 - self._pos_filter) * self._last_pos.longitude

        # Low-pass filter velocity.
        vx_f = self._vel_filter * vx + (1 - self._vel_filter) * self._last_vel[0]
        vy_f = self._vel_filter * vy + (1 - self._vel_filter) * self._last_vel[1]
        vz_f = self._vel_filter * vz + (1 - self._vel_filter) * self._last_vel[2]

        position = Position(lat, lng, alt)
        self._last_pos = position
        self._last_vel = (vx_f, vy_f, vz_f)

        # Altitude median filter — reject gross outliers.
        self._alt_buffer.append(alt)
        if len(self._alt_buffer) >= 3:
            med_alt = sorted(self._alt_buffer)[len(self._alt_buffer) // 2]
            if abs(alt - med_alt) > 50:  # 50m jump = likely bad reading
                alt = med_alt

        return StateEstimate(
            position=position,
            velocity_ned=(vx_f, vy_f, vz_f),
            heading_deg=heading_deg,
            fix_type=fix_type,
            satellites_visible=satellites_visible,
            battery_voltage=battery_voltage,
            battery_remaining_pct=battery_remaining_pct,
        )
