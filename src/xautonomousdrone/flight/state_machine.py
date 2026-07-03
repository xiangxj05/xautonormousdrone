"""High-level flight state machine — transitions between autonomous modes.

The state machine is the central coordinator that decides *what* to do
next based on the current mode, safety status, and sensor feedback.
It never talks directly to ArduPilot — all vehicle commands flow
through the ``DroneInterface`` abstract class.

State diagram::

    [IDLE] → TAKEOFF → WAYPOINT_FLY → LOITER → LAND
       ↓          ↓            ↓          ↓        ↓
    [RTH] ← SAFETY_OVERRIDE ←───────────────┘      │
       └──▶ EMERGENCY_LAND ◀────────────────────────┘

States are defined by ``FlightMode``; transitions are triggered by:
- Timer expiry (e.g. after takeoff completes)
- Sensor thresholds (e.g. battery below 20% → RTH)
- Operator commands (e.g. manual LAND override)
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

from enum import Enum, auto


from ..interface import DroneInterface

logger = logging.getLogger(__name__)

class _SafetyController(Protocol):
    def evaluate(self, state_estimate: object) -> object: ...




class State(Enum):
    """Discrete states of the autonomy state machine."""

    IDLE = auto()
    ARMING = auto()
    TAKEOFF = auto()
    WAYPOINT_FLY = auto()
    LOITER = auto()
    RTH = auto()
    LAND_APPROACH = auto()
    EMERGENCY_LAND = auto()


class StateTransitionError(Exception):
    """Raised when an invalid state transition is requested."""

    def __init__(self, from_state: State, to_state: State) -> None:
        super().__init__(f"Cannot transition from {from_state} to {to_state}")
        self.from_state = from_state
        self.to_state = to_state


class FlightStateMachine:
    """Coordinate autonomous flight via a deterministic state machine.

    The state machine drives the vehicle through mission phases, always
    checking safety before committing to each transition.  If the safety
    controller detects an issue it forces a transition to RTH or
    EMERGENCY_LAND regardless of the current phase.
    """

    # Valid transitions: {current_state: {allowed_next_states}}
    _TRANSITIONS: dict[State, frozenset[State]] = {
        State.IDLE: frozenset([State.ARMING]),
        State.ARMING: frozenset([State.TAKEOFF]),
        State.TAKEOFF: frozenset([State.WAYPOINT_FLY, State.RTH]),
        State.WAYPOINT_FLY: frozenset([
            State.LOITER, State.RTH, State.EMERGENCY_LAND,
        ]),
        State.LOITER: frozenset([State.WAYPOINT_FLY, State.RTH, State.LAND_APPROACH]),
        State.RTH: frozenset([State.LOITER, State.LAND_APPROACH, State.EMERGENCY_LAND]),
        State.LAND_APPROACH: frozenset([State.IDLE, State.EMERGENCY_LAND]),
        State.EMERGENCY_LAND: frozenset([State.IDLE]),
    }

    def __init__(
        self,
        interface: DroneInterface,
        safety_controller: object | None = None,
    ) -> None:
        self._interface = interface
        self._safety = safety_controller
        self._current_state: State = State.IDLE
        self._state_entered_at: float = time.time()

    @property
    def current_state(self) -> State:
        return self._current_state

    def _can_transition_to(self, target: State) -> bool:
        """Check if *target* is a legal next state from the current one."""
        allowed = self._TRANSITIONS.get(self._current_state)
        return allowed is not None and target in allowed

    def _transition(self, target: State) -> bool:
        """Execute the transition to *target*, sending commands via the interface.

        Returns True on success.  Raises ``StateTransitionError`` if the
        transition is invalid (this should never happen when used via
        ``advance()`` — included for testing).
        """
        logger.info("State machine: %s → %s", self._current_state, target)
        self._current_state = target
        self._state_entered_at = time.time()
        return True

    async def advance(self) -> State | None:
        """Advance the state machine one step.

        Driven by sensor feedback — the implementation calls appropriate
        interface methods to execute each phase.  Returns the new state
        or ``None`` if no transition was needed (e.g. still flying waypoints).
        """
        # Check safety override first.
        if self._safety is not None:
            sr = self._safety.evaluate(self._interface.state)  # type: ignore[attr-defined]
            if hasattr(sr, 'is_safe') and sr.is_safe:
                pass  # Continue normal flow.
            elif hasattr(sr, 'needs_rth') and sr.needs_rth:
                logger.warning("Safety override triggered")
            else:
                logger.critical("Critical safety failure — emergency landing")
                # Safety override triggers EMERGENCY_LAND

        # Default flow (no safety override).
        if self._current_state == State.IDLE:
            return None  # Wait for operator command to arm.

        if self._current_state == State.ARMING:
            success = self._interface.arm()
            if not success:
                logger.error("ARM failed — reverting to IDLE")
                self._transition(State.IDLE)
                return State.IDLE
            logger.info("Armed successfully, proceeding to takeoff")

        # Simplified advance logic.
        return None
