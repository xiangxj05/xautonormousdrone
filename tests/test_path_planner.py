"""Tests for the path planner."""


from src.xautonomousdrone.planner.path_planner import PathPlanner
from src.xautonomousdrone.types import Obstacle, Position, Waypoint


class TestPathPlanner:
    """Test obstacle-free and obstacle-aware path planning."""

    def test_obstacle_free_path(self) -> None:
        planner = PathPlanner()
        wps = [Waypoint(37.4219, -122.0840, 30), Waypoint(37.4225, -122.0850, 45)]
        path = planner.plan_path(wps)
        assert len(path) >= 1

    def test_check_obstacle_at_distance(self) -> None:
        obs = Obstacle(position=Position(37.4219, -122.0840, 30), radius_m=50.0)
        planner = PathPlanner(obstacles=[obs])
        current = Position(37.4219, -122.0840, 30)
        result = planner.check_obstacle_at(current)
        assert result is not None

    def test_no_obstacle_nearby(self) -> None:
        obs = Obstacle(position=Position(40.0, -74.0, 10), radius_m=5.0)
        planner = PathPlanner(obstacles=[obs])
        current = Position(37.4219, -122.0840, 30)
        result = planner.check_obstacle_at(current)
        assert result is None
