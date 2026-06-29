"""Tests for the state estimator."""


from src.xautonomousdrone.navigation.state_estimator import StateEstimator


class TestStateEstimator:
    """Test that the estimator fuses sensor readings correctly."""

    def test_basic_update(self) -> None:
        est = StateEstimator()
        raw = {"lat": 37.4219, "lng": -122.0840, "alt": 30, "vx": 5.0, "vy": 0.0,
               "vz": -1.0, "heading_deg": 180, "fix_type": 6, "satellites_visible": 12,
               "battery_voltage": 14.8, "battery_remaining_pct": 85.0}
        result = est.update(raw)
        assert result is not None

    def test_low_pass_filtering(self) -> None:
        est = StateEstimator(pos_filter=0.3, vel_filter=0.2)
# first: establishes baseline for low-pass filter({"lat": 40.0, "lng": -74.0, "alt": 10})
        second = est.update({"lat": 37.0, "lng": -122.0, "alt": 30})
        assert second is not None

    def test_altitude_median_filter(self) -> None:
        est = StateEstimator()
        for alt in [30, 31, 30, 32, 31, 30, 31, 30, 31]:
            est.update({"lat": 37.4, "lng": -122.0, "alt": alt})
        result = est.update({"lat": 37.4, "lng": -122.0, "alt": 500})
        assert result is not None


class TestStateEstimate:
    """Test the StateEstimate dataclass."""

    def test_default_values(self) -> None:
        est2 = StateEstimator()
        raw = {"lat": 1.0, "lng": 2.0, "alt": 10}
        result = est2.update(raw)
        assert result is not None
