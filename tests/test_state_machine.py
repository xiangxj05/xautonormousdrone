"""Tests for the flight state machine."""


from src.xautonomousdrone.flight.state_machine import FlightStateMachine, State


class _MockDrone:
    """Minimal DroneInterface for tests."""
    @property
    def mode(self):
        return None
    def arm(self) -> bool:
        return True
    def disarm(self) -> bool:
        return True
    def set_mode(self, mode: object) -> bool:
        return True
    def send_command(self, cmd: object, **kw: object) -> bool:
        return True
    def get_home_position(self):
        from src.xautonomousdrone.types import Position
        return Position(0, 0, 0)


class TestFlightStateMachine:
    """Test state transitions and safety overrides."""

    def test_initial_state_is_idle(self) -> None:
        sm = FlightStateMachine(_MockDrone())
        assert sm.current_state == State.IDLE

    def test_transition_from_idle_to_arming_is_valid(self) -> None:
        sm = FlightStateMachine(_MockDrone())
        assert sm._can_transition_to(State.ARMING) is True
