"""Sensor fusion — combining data from multiple sensor sources.

The sensor fuser ingests raw readings from GPS, IMU, LiDAR, optical flow,
and visual odometry and produces a single fused state vector that is more
reliable than any individual source.
"""

from __future__ import annotations



class SensorFusion:
    """Simple weighted fusion of multiple sensor readings.

    Each sensor type has an associated confidence weight (0-1).  The fuser
    computes a weighted average of position and velocity estimates, with
    lower-confidence sensors contributing less to the final result.

    This is intentionally simple — a full EKF would be added later when
    the project needs better accuracy.
    """

    # Default confidence weights per sensor type.  These can be tuned
    # from configuration (see ``config/parameters.yaml``).
    DEFAULT_WEIGHTS: dict[str, float] = {
        "gps": 0.8,
        "imu": 0.3,       # IMU drifts quickly — low confidence for position
        "optical_flow": 0.4,
        "visual_odom": 0.5,
        "lidar": 0.9,     # LiDAR is very accurate but limited range
    }

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self._weights = weights or self.DEFAULT_WEIGHTS
        self._readings: dict[str, list[tuple[float, float]]] = {
            k: [] for k in self._weights
        }

    def add_reading(self, sensor_type: str, position: tuple[float, float]) -> None:
        """Add a position reading from *sensor_type*.

        *position* is ``(lat, lng)`` in degrees.
        """
        if sensor_type not in self._weights:
            raise ValueError(f"Unknown sensor type: {sensor_type}. "
                             f"Expected one of {sorted(self._weights)}")
        self._readings[sensor_type].append(position)

    def get_fused_position(self) -> tuple[float, float] | None:
        """Return the weighted-fusion position if at least two sensors agree.

        Returns ``(lat, lng)`` or ``None`` if fewer than two sensor types
        have readings available.
        """
        active = {k for k, v in self._readings.items() if v}
        if len(active) < 2:
            return None

        lat_weights: dict[str, float] = {}
        lng_weights: dict[str, float] = {}
        total_weight = 0.0

        for sensor_type in active:
            w = self._weights[sensor_type]
            # Average all readings from this sensor.
            lats = [r[0] for r in self._readings[sensor_type]]
            lngs = [r[1] for r in self._readings[sensor_type]]
            avg_lat = sum(lats) / len(lats)
            avg_lng = sum(lngs) / len(lngs)

            lat_weights[sensor_type] = w * avg_lat
            lng_weights[sensor_type] = w * avg_lng
            total_weight += w

        if total_weight == 0:
            return None

        fused_lat = sum(lat_weights.values()) / total_weight
        fused_lng = sum(lng_weights.values()) / total_weight
        return (fused_lat, fused_lng)
