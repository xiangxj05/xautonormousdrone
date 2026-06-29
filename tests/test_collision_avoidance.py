"""Tests for collision avoidance and sensor fusion."""

import pytest

from src.xautonomousdrone.avoidance.collision_avoidance import CollisionAvoidance
from src.xautonomousdrone.avoidance.sensor_fusion import SensorFusion
from src.xautonomousdrone.types import Obstacle, Position


class TestCollisionAvoidance:
    """Test risk assessment and avoidance heading generation."""

    def test_no_obstacles(self) -> None:
        ca = CollisionAvoidance()
        current_pos = Position(37.4219, -122.0840, 30)
        severity, dist = ca.assess_risk(current_pos, heading_deg=45, obstacles=[])
        assert severity in ("none", "warning")

    def test_clear_obstacle(self) -> None:
        ca = CollisionAvoidance(min_separation=10.0)
        obs = Obstacle(position=Position(37.5, -122.2, 30), radius_m=50.0)
        current_pos = Position(37.4219, -122.0840, 30)
        severity, dist = ca.assess_risk(current_pos, heading_deg=45, obstacles=[obs])
        assert severity in ("none", "warning")

    def test_close_obstacle_warning(self) -> None:
        ca = CollisionAvoidance(min_separation=10.0)
        obs = Obstacle(position=Position(37.4219, -122.0839, 30), radius_m=5.0)
        current_pos = Position(37.4219, -122.0840, 30)
        severity, dist = ca.assess_risk(current_pos, heading_deg=90, obstacles=[obs])
        assert severity in ("warning", "critical")

    def test_generate_avoidance_heading(self) -> None:
        ca = CollisionAvoidance()
        obs = Obstacle(position=Position(37.4219, -122.0839, 30), radius_m=5.0)
        current_pos = Position(37.4219, -122.0840, 30)
        new_heading = ca.generate_avoidance_heading(current_pos, heading_deg=90, obstacle=obs)
        assert isinstance(new_heading, float)


class TestSensorFusion:
    """Test multi-sensor position fusion."""

    def test_single_sensor_returns_none(self) -> None:
        sf = SensorFusion()
        sf.add_reading("gps", (37.4219, -122.0840))
        fused = sf.get_fused_position()
        assert fused is None

    def test_two_sensors_fuse(self) -> None:
        sf = SensorFusion(weights={"gps": 1.0, "optical_flow": 1.0})
        sf.add_reading("gps", (37.4219, -122.0840))
        sf.add_reading("optical_flow", (37.4220, -122.0841))
        result = sf.get_fused_position()
        assert result is not None
        lat, lng = result
        assert 37.4219 <= lat <= 37.4220
        assert -122.0841 <= lng <= -122.0840

    def test_invalid_sensor_raises(self) -> None:
        sf = SensorFusion()
        with pytest.raises(ValueError):
            sf.add_reading("unknown_sensor", (37.0, -122.0))
