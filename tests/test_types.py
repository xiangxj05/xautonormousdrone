"""Tests for core data types (Position, SafetyStatus)."""

import pytest

from src.xautonomousdrone.types import Position, SafetyStatus


class TestPositionDistance:
    """Test the haversine distance helper on Position."""

    def test_same_position(self) -> None:
        pos = Position(37.0, -122.0, 100)
        dist = pos.distance_to(pos)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_equator_distance_approx(self) -> None:
        """Two points 1 degree apart at the equator ~111 km."""
        a = Position(0.0, 0.0, 0)
        b = Position(0.5, 0.0, 0)
        dist = a.distance_to(b)
        assert dist == pytest.approx(55_767, rel=0.01)

    def test_north_south(self) -> None:
        """Moving along a meridian by 1 degree ~111 km."""
        north = Position(38.0, -122.0, 0)
        south = Position(37.0, -122.0, 0)
        dist = south.distance_to(north)
        assert dist == pytest.approx(111_300, rel=0.01)


class TestPositionBearing:
    """Test the bearing helper on Position."""

    def test_north_bearing(self) -> None:
        a = Position(37.0, -122.0, 0)
        b = Position(38.0, -122.0, 0)
        bearing = a.bearing_to(b)
        assert bearing == pytest.approx(0.0, abs=0.5)

    def test_east_bearing(self) -> None:
        a = Position(37.0, -122.0, 0)
        b = Position(37.0, -121.0, 0)
        bearing = a.bearing_to(b)
        assert bearing == pytest.approx(90.0, rel=0.05)

    def test_self_bearing(self) -> None:
        a = Position(37.0, -122.0, 0)
        bearing = a.bearing_to(a)
        assert bearing == pytest.approx(0.0, abs=0.5)


class TestSafetyStatus:
    """Test the SafetyStatus composite."""

    def test_safe_baseline(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=50.0,
            geofence_clear=True,
            signal_strength=80.0,
            home_position_known=True,
            gps_accuracy="good",
        )
        assert status.is_safe is True

    def test_battery_below_threshold(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=10.0,
            geofence_clear=True,
            signal_strength=80.0,
            home_position_known=True,
            gps_accuracy="good",
        )
        assert status.is_safe is False
        assert status.needs_rth is True

    def test_geofence_breach(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=50.0,
            geofence_clear=False,
            signal_strength=80.0,
            home_position_known=True,
            gps_accuracy="good",
        )
        assert status.is_safe is False

    def test_needs_rth_when_critical(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=10.0,
            geofence_clear=False,
            signal_strength=5.0,
            home_position_known=False,
            gps_accuracy="poor",
        )
        assert status.needs_rth is True
