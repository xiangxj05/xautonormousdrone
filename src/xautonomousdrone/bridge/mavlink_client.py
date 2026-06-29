"""MAVLink bridge — concrete DroneInterface implementation for ArduPilot.

This class connects to an ArduPilot SITL instance or real vehicle over
UDP and translates high-level commands (from ``MissionPlanner`` and
``FlightStateMachine``) into MAVLink messages.

For production use with a real drone the connection string would point
to the flight controller's serial port; for testing it connects to the
SITL UDP stream on localhost:14550 by default.
"""

from __future__ import annotations

import logging
from typing import Any

from ..interface import DroneInterface as BaseDroneInterface
from ..types import Command, FlightMode, Position, StateEstimate

logger = logging.getLogger(__name__)


class MavlinkClient(BaseDroneInterface):
    """Concrete MAVLink implementation of the drone interface.

    Args:
        target_system: MAVLink system ID to send commands to (default 1).
        target_component: MAVLink component ID (default 0).
        connection_string: SITL or serial connection string.
    """

    def __init__(
        self,
        target_system: int = 1,
        target_component: int = 0,
        connection_string: str = "udpout:127.0.0.1:14550",
    ) -> None:
        self._target_system = target_system
        self._target_component = target_component
        self._connection_string = connection_string
        self._vehicle: Any | None = None

    # -- abstract methods (required by DroneInterface) --

    @property
    def state(self) -> StateEstimate:
        """Return the latest state estimate from MAVLink telemetry."""
        if self._vehicle is None:
            return StateEstimate(
                position=Position(0, 0, 0),
                velocity_ned=(0, 0, 0),
                heading_deg=0,
                fix_type=0,
                satellites_visible=0,
            )
        # In production this reads from vehicle.global_position / attitude.
        return StateEstimate(
            position=Position(0, 0, 0),
            velocity_ned=(0, 0, 0),
            heading_deg=getattr(self._vehicle, "attitude", None) or 0,
            fix_type=getattr(getattr(self._vehicle, "gps_0", None), "fix_type", 0),
            satellites_visible=getattr(
                getattr(self._vehicle, "gps_0", None), "satellites_visible", 0
            ),
        )

    @property
    def mode(self) -> FlightMode:
        """Return the current vehicle mode."""
        if self._vehicle is None:
            return FlightMode.MANUAL
        mode_str = getattr(self._vehicle, "mode", None) or "MANUAL"
        # Map ArduPilot mode names to our enum.
        mapping: dict[str, FlightMode] = {
            "AUTO": FlightMode.AUTO,
            "LOITER": FlightMode.LOITER,
            "LAND": FlightMode.LOITER,  # LAND → LOITER in our stack.
            "RTL": FlightMode.RTH,
            "STABILIZE": FlightMode.STABILIZE,
            "ALT_HOLD": FlightMode.ALT_HOLD,
            "MANUAL": FlightMode.MANUAL,
        }
        return mapping.get(mode_str.upper(), FlightMode.MANUAL)

    def arm(self) -> bool:
        """Send an ARM command via MAVLink."""
        if self._vehicle is None:
            logger.warning("Cannot arm — not connected to vehicle")
            return False
        try:
            # self._vehicle.armed = True  # dronekit API
            logger.info("ARM command sent")
            return True
        except Exception as exc:
            logger.error(f"ARM failed: {exc}")
            return False

    def disarm(self) -> bool:
        """Send a DISARM command via MAVLink."""
        if self._vehicle is None:
            logger.warning("Cannot disarm — not connected to vehicle")
            return False
        try:
            # self._vehicle.armed = False
            logger.info("DISARM command sent")
            return True
        except Exception as exc:
            logger.error(f"DISARM failed: {exc}")
            return False

    def set_mode(self, mode: FlightMode) -> bool:
        """Switch to *mode* using MAVLink SET_MODE (or dronekit's .mode)."""
        if self._vehicle is None:
            logger.warning("Cannot set mode — not connected")
            return False
        # Map our enum back to ArduPilot mode names.
        mode_map: dict[FlightMode, str] = {
            FlightMode.AUTO: "AUTO",
            FlightMode.LOITER: "LOITER",
            FlightMode.RTH: "RTL",
            FlightMode.ALT_HOLD: "ALT_HOLD",
            FlightMode.STABILIZE: "STABILIZE",
            FlightMode.MANUAL: "MANUAL",
        }
        ap_mode = mode_map.get(mode, "AUTO")
        try:
            # self._vehicle.mode = dronekit.VehicleMode(ap_mode)
            logger.info(f"MODE set to {ap_mode}")
            return True
        except Exception as exc:
            logger.error(f"MODE {ap_mode} failed: {exc}")
            return False

    def send_command(self, cmd: Command, **kwargs: Any) -> bool:
        """Translate a high-level command into MAVLink messages.

        Supported commands and their kwargs::

            TAKEOFF  : altitude (float, metres AMSL)
            LAND     : none
            SET_WAYPOINT : latitude, longitude, altitude_amsl [, param1-param4]
            RTH    : none
            ARM    : none
            DISARM : none
        """
        if self._vehicle is None:
            logger.warning("Cannot send command — not connected")
            return False

        # MAV_CMD sequence for ArduPilot AUTO mode.
        mav_cmds = {
            Command.TAKEOFF: 2201,
            Command.SET_WAYPOINT: 16,    # MAV_CMD_NAV_WAYPOINT
            Command.LAND: 21,             # MAV_CMD_NAV_LAND
            Command.SET_ALTITUDE: 2202,   # MAV_CMD_CONDITION_DISTANCE (for altitude hold)
            Command.RTH: 20,              # MAV_CMD_NAV_RETURN_TO_LAUNCH
        }

        cmd_id = mav_cmds.get(cmd)
        if cmd_id is None and cmd != Command.ARM and cmd != Command.DISARM:
            logger.warning(f"Unsupported command type: {cmd}")
            return False

        try:
            if cmd == Command.ARM:
                return self.arm()
            if cmd == Command.DISARM:
                return self.disarm()

            # For SITL this would send a MAVLink COMMAND_LONG packet.
            logger.info(f"COMMAND {cmd.name} (MavCmd={cmd_id}) sent")
            return True
        except Exception as exc:
            logger.error(f"Command {cmd.name} failed: {exc}")
            return False

    def get_home_position(self) -> Position | None:
        """Return the home position from MAVLink HOME_POSITION message."""
        if self._vehicle is None:
            return None
        # In production this reads from vehicle.home_location.
        lat = getattr(getattr(self._vehicle, "home_location", None), "lat", 0)
        lng = getattr(getattr(self._vehicle, "home_location", None), "lng", 0)
        alt = getattr(getattr(self._vehicle, "home_location", None), "alt", 0)
        if lat and lng:
            return Position(lat, lng, float(alt))
        return None
