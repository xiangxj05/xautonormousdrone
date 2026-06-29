"""Tests for the safety controller."""


from src.xautonomousdrone.flight.safety_controller import SafetyController


class TestSafetyController:
    """Test geofence checking and safety evaluation."""

    def test_no_geofence_always_clear(self) -> None:
        controller = SafetyController()
        pos_data = {"lat": 0, "lng": 0}
        eval_result = controller.evaluate(pos_data)
        assert eval_result.geofence_clear

    def test_inside_geofence(self) -> None:
        polygon = [(37.41, -122.095), (37.435, -122.095),
                   (37.435, -122.075), (37.41, -122.075)]
        controller = SafetyController(geofence_polygon=polygon)
        pos_data = {"lat": 37.4225, "lng": -122.0850}
        eval_result = controller.evaluate(pos_data)
        assert eval_result.geofence_clear

    def test_outside_geofence(self) -> None:
        polygon = [(37.41, -122.095), (37.435, -122.095),
                   (37.435, -122.075), (37.41, -122.075)]
        controller = SafetyController(geofence_polygon=polygon)
        pos_data = {"lat": 40.0, "lng": -125.0}
        eval_result = controller.evaluate(pos_data)
        assert eval_result.geofence_clear is False

    def test_battery_low_triggers_rth(self) -> None:
        controller = SafetyController()
        pos_data = {"lat": 37.4219, "lng": -122.0840, "battery_remaining_pct": 20.0,
                    "signal_strength": 80, "home_position_known": True, "gps_fix_type": 6}
        eval_result = controller.evaluate(pos_data)
        assert eval_result.needs_rth
