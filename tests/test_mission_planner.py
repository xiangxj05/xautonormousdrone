"""Tests for mission planning and config loading."""

import pathlib
import tempfile

import pytest

from src.xautonomousdrone.config import load_geofence, load_parameters, load_waypoints
from src.xautonomousdrone.planner.mission_planner import MissionPlanner, load_mission_from_yaml
from src.xautonomousdrone.types import Command, Waypoint


class TestMissionPlanner:
    """Test command generation from waypoint lists."""

    def test_empty_mission(self) -> None:
        planner = MissionPlanner([], home_position=None)
        cmds = planner.command_sequence
        assert cmds[0] == (Command.TAKEOFF, {})
        assert len(cmds) >= 1

    def test_three_waypoint_mission(self) -> None:
        wps = [
            Waypoint(37.4219, -122.0840, 30),
            Waypoint(37.4225, -122.0850, 45),
            Waypoint(37.4230, -122.0835, 60),
        ]
        planner = MissionPlanner(wps, home_position=None)
        cmds = planner.command_sequence

        # First command is always TAKEOFF.
        assert cmds[0] == (Command.TAKEOFF, {})

        set_wp_count = sum(1 for c, _ in cmds if c == Command.SET_WAYPOINT)
        assert set_wp_count == len(wps)

    def test_load_mission_from_yaml(self, repo_root: pathlib.Path) -> None:
        path = repo_root / "config" / "waypoints" / "default.yaml"
        wps = load_mission_from_yaml(path)
        assert len(wps)


class TestConfigLoaders:
    """Test YAML configuration loading helpers."""

    def test_load_waypoints(self, repo_root: pathlib.Path) -> None:
        path = repo_root / "config" / "waypoints" / "default.yaml"
        wps = load_waypoints(path)
        assert len(wps) == 4
        assert wps[0]["lat"]

    def test_load_geofence(self, repo_root: pathlib.Path) -> None:
        path = repo_root / "config" / "geofence" / "polygon.yaml"
        poly = load_geofence(path)
        assert len(poly) == 4
        assert poly[0] == pytest.approx([37.4200, -122.0900], abs=1e-6)

    def test_load_parameters(self, repo_root: pathlib.Path) -> None:
        path = repo_root / "config" / "parameters.yaml"
        params = load_parameters(path)
        assert isinstance(params, dict)


class TestConfigValidation:
    """Test that invalid configs raise ValueError."""

    def test_missing_lat_raises(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("waypoints:\n  - {lng: -122, alt: 30}\n")
            f.flush()
            with pytest.raises(ValueError):
                load_waypoints(f.name)

    def test_missing_geofence_list_raises(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("geofence: bad_data\n")
            f.flush()
            with pytest.raises(ValueError):
                load_geofence(f.name)
