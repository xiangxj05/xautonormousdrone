"""Abstract drone interface for autonomy-to-vehicle communication.

Every ArduPilot backend (MAVLink over UDP/TCP serial, SITL, real hardware)
sits behind this abstract class so the planner and state machine never
depend on a specific transport layer.

Real implementations go in ``xautonomousdrone.bridge.mavlink_client``;
tests use ``test/fixtures/mock_drone.py``.
"""

from __future__ import annotations

import abc
from typing import final

from .types import Command, FlightMode, Position, StateEstimate


class DroneInterface(abc.ABC):
    """Contract between the autonomy stack and any ArduPilot connection."""

    # -- public interface (abstract) --

    @property
    @abc.abstractmethod
    def state(self) -> StateEstimate:
        """Return the latest fused state estimate from sensors."""

    @property
    @abc.abstractmethod
    def mode(self) -> FlightMode:
        """Current vehicle mode as seen by ArduPilot."""

    @abc.abstractmethod
    def arm(self) -> bool:
        """Send an ARM command to the flight controller.

        Returns True if the command was accepted.
        """

    @abc.abstractmethod
    def disarm(self) -> bool:
        """Send a DISARM command to the flight controller."""

    @abc.abstractmethod
    def set_mode(self, mode: FlightMode) -> bool:
        """Switch ArduPilot into *mode* via MAVLink.

        Returns True on success.  A return value of False means the FC
        rejected the mode switch (e.g. "AUTO" without a loaded mission).
        """

    @abc.abstractmethod
    def send_command(self, cmd: Command, **kwargs: object) -> bool:
        """Translate a high-level *cmd* into one or more MAVLink messages.

        Supported kwargs vary by command — see each command's docstring
        in the concrete implementation for details.
        """

    @abc.abstractmethod
    def get_home_position(self) -> Position | None:
        """Return the home position if known, else None."""

    # -- default helpers (concrete subclasses inherit these) --

    @final
    async def takeoff(self, altitude_m: float = 30.0) -> bool:
        """Arm → MODE(AUTO) → SET_ALTITUDE(altitude_m)."""
        if not self.arm():
            return False
        if not self.set_mode(FlightMode.AUTO):
            return False
        return self.send_command(Command.SET_ALTITUDE, altitude=altitude_m)

    @final
    async def land(self) -> bool:
        """MODE(LAND) — let ArduPilot handle the rest."""
        return self.set_mode(FlightMode.LOITER)  # AUTO → LAND fallback

    @final
    async def rth(self) -> bool:
        """Return-to-home via ArduPilot's built-in RTH mode."""
        return self.send_command(Command.RTH)

    @final
    async def loiter(self, radius_m: float = 5.0) -> bool:
        """Loiter at the current position for *radius_m* metres."""
        return self.set_mode(FlightMode.LOITER)
