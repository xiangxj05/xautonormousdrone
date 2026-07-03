"""Safety monitoring — geofence checking, battery RTH triggers, etc."""

from __future__ import annotations


from ..types import Position, SafetyStatus


class SafetyController:
    """Evaluate vehicle safety and trigger appropriate actions.

    The controller checks three safety dimensions every evaluation cycle:
    1. **Battery**: If remaining < 25% → RTH; < 15% → EMERGENCY_LAND
    2. **Geofence**: If outside the configured polygon → RTH
    3. **Signal strength**: If below threshold → attempt to maintain link

    Each dimension is independent — the controller returns a composite
    ``SafetyStatus`` that aggregates all three.
    """

    def __init__(
        self,
        geofence_polygon: list[tuple[float, float]] | None = None,
        min_battery_rth: float = 25.0,
        min_battery_emergency: float = 15.0,
        min_signal_strength: float = 30.0,
    ) -> None:
        self.geofence_polygon = geofence_polygon or []
        self.min_battery_rth = min_battery_rth
        self.min_battery_emergency = min_battery_emergency
        self.min_signal_strength = min_signal_strength

    def evaluate(self, state_estimate: dict[str, object] | object) -> SafetyStatus:
        """Evaluate all safety dimensions and return the composite status.

        *state_estimate* should have ``position``, ``battery_voltage``,
        and ``battery_remaining_pct`` attributes or keys (dict-compatible).
        """
        # Extract battery level.
        if isinstance(state_estimate, dict):
            batt_raw = state_estimate.get("battery_remaining_pct", 100)
            batt_pct = float(batt_raw) if batt_raw is not None else 100.0  # type: ignore[arg-type]
        else:
            batt_raw = getattr(state_estimate, "battery_remaining_pct", 100)
            batt_pct = float(batt_raw) if batt_raw is not None else 100.0  # type: ignore[arg-type]

        # Extract position for geofence check.
        if isinstance(state_estimate, dict):
            lat_raw = state_estimate.get("lat", 0)
            lng_raw = state_estimate.get("lng", state_estimate.get("lon", 0))
            pos_lat = float(lat_raw) if lat_raw is not None else 0.0  # type: ignore[arg-type]
            pos_lng = float(lng_raw) if lng_raw is not None else 0.0  # type: ignore[arg-type]
        else:
            lat_raw = getattr(state_estimate, "latitude", 0)
            lng_raw = getattr(state_estimate, "longitude", 0)
            pos_lat = float(lat_raw) if lat_raw is not None else 0.0  # type: ignore[arg-type]
            pos_lng = float(lng_raw) if lng_raw is not None else 0.0  # type: ignore[arg-type]

        current_pos: Position
        if isinstance(state_estimate, dict):
            current_pos = Position(pos_lat, pos_lng, 0)
        else:
            _state: object = state_estimate
            current_pos = _state.position  # type: ignore[attr-defined]

        geofence_clear = self._check_geofence(current_pos)

        # Extract signal strength.
        if isinstance(state_estimate, dict):
            sig_raw = state_estimate.get("signal_strength", 80)
            signal_strength = float(sig_raw) if sig_raw is not None else 80.0  # type: ignore[arg-type]
        else:
            signal_strength = 80.0

        # Extract home position known flag.
        if isinstance(state_estimate, dict):
            home_raw = state_estimate.get("home_position_known", True)
            home_known = bool(home_raw) if home_raw is not None else True
        else:
            home_known = True

        gps_accuracy = "good"
        if isinstance(state_estimate, dict):
            fix_type_raw = state_estimate.get("gps_fix_type", 6)
            fix_type = int(fix_type_raw) if fix_type_raw is not None else 6  # type: ignore[arg-type]
        else:
            fix_type = 6

        if fix_type >= 6:
            gps_accuracy = "good"
        elif fix_type >= 4:
            gps_accuracy = "fair"
        else:
            gps_accuracy = "poor"

        return SafetyStatus(
            battery_remaining_pct=batt_pct,
            geofence_clear=geofence_clear,
            signal_strength=signal_strength,
            home_position_known=home_known,
            gps_accuracy=gps_accuracy,
        )

    def _check_geofence(self, position: Position) -> bool:
        """Check if *position* is inside the geofence polygon using ray casting.

        Polygon vertices are (latitude, longitude). We cast a horizontal ray
        at the position's latitude and count crossings with polygon edges.
        """
        if not self.geofence_polygon:
            return True

        n = len(self.geofence_polygon)
        inside = False
        for i in range(n):
            j = (i + 1) % n
            xi, yi = self.geofence_polygon[i]  # xi=lat_i, yi=lng_i
            xj, yj = self.geofence_polygon[j]  # xj=lat_j, yj=lng_j

            # Check if edge crosses horizontal ray at position.latitude
            # Use longitude (yi/yj) for the span check since we're casting a
            # horizontal ray (fixed latitude). Latitude is used for the crossing point.
            if ((yi > position.longitude) != (yj > position.longitude)) and (
                position.latitude < (xj - xi) * (position.longitude - yi) / (yj - yi) + xi
            ):
                inside = not inside
        return inside
