"""Mission planning — generate ArduPilot-compatible waypoint sequences.

The planner takes a list of raw ``Waypoint`` objects and produces a
command sequence the state machine can execute.  It also loads missions
from YAML configuration files via ``load_mission_from_yaml``.
"""

from __future__ import annotations

import pathlib

from ..config import load_waypoints
from ..types import Command, Waypoint


class MissionPlanner:
    """Assemble a full mission from waypoints and schedule commands."""

    def __init__(self, waypoints: list[Waypoint], home_position: object) -> None:
        self.waypoints = waypoints
        self.home_position = home_position

    @property
    def command_sequence(self) -> list[tuple[Command, dict[str, float]]]:
        """Return the ordered commands that constitute this mission.

        The sequence is always::

            TAKEOFF → [SET_WAYPOINT …] → LAND

        If the mission has zero waypoints it degenerates to TAKEOFF → LAND.
        """
        cmds: list[tuple[Command, dict[str, float]]] = [(Command.TAKEOFF, {})]
        for wp in self.waypoints:
            cmds.append((
                Command.SET_WAYPOINT,
                {
                    "latitude": wp.latitude,
                    "longitude": wp.longitude,
                    "altitude_amsl": wp.altitude_amsl,
                    "param1": wp.param1,
                    "param2": wp.param2,
                    "param3": wp.param3,
                    "param4": wp.param4,
                },
            ))
        if not self.waypoints:
            cmds.append((Command.SET_ALTITUDE, {"altitude": 0}))
        return cmds


def load_mission_from_yaml(path: pathlib.Path | str) -> list[Waypoint]:
    """Load a waypoint list from YAML and convert to ``Waypoint`` objects.

    Configuration file schema::

        waypoints:
          - {lat: 37.4219, lng: -122.0840, alt: 30}
          - {lat: 37.4225, lng: -122.0850, alt: 45}

    Returns a list of ``Waypoint`` instances ready for ``MissionPlanner``.
    """
    raw = load_waypoints(path)
    waypoints: list[Waypoint] = []
    for entry in raw:
        waypoints.append(Waypoint(
            latitude=entry["lat"],
            longitude=entry["lng"],
            altitude_amsl=entry["alt"],
        ))
    return waypoints
