"""xautonomousdrone — autonomous flight algorithms built on ArduPilot.

This package provides the high-level autonomy stack that sits **above**
ArduPilot's low-level flight controller.  It handles mission planning,
state estimation, obstacle avoidance, and safety monitoring — translating
human intents into MAVLink commands that ArduPilot executes.

Usage::

    from xautonomousdrone.interface import DroneInterface
    from xautonomousdrone.flight.state_machine import FlightStateMachine

    interface = DroneInterface(target_system=1)
    sm = FlightStateMachine(interface)
    await sm.run()
"""

from .types import StateEstimate, Waypoint, Command, FlightMode, SafetyStatus

__all__ = [
    "StateEstimate",
    "Waypoint",
    "Command",
    "FlightMode",
    "SafetyStatus",
]
