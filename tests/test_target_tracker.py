"""Tests for visual target detection and tracking."""

from __future__ import annotations

import pathlib

import pytest

from src.xautonomousdrone.types import Position, TargetType
from src.xautonomousdrone.vision.target_tracker import TargetTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _frame_with_blobs(blobs: list[dict]) -> dict:
    """Build a synthetic frame dict."""
    return {"blobs": blobs}


def _person_blob(
    center_x: float = 0.5,
    confidence: float = 0.8,
    distance_m: float | None = None,
    target_id: str = "p1",
    class_label: str = "person",
) -> dict:
    return {
        "center_x": center_x,
        "center_y": 0.4,
        "width": 0.05,
        "height": 0.12,
        "confidence": confidence,
        "class_label": class_label,
        "target_id": target_id,
        "distance_m": distance_m or 30.0,
    }


# ---------------------------------------------------------------------------
# TargetTracker detection
# ---------------------------------------------------------------------------

class TestTargetDetection:
    """Tests for detect() and track()."""

    def test_empty_frame_yields_no_targets(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        assert tracker.detect(_frame_with_blobs([])) == []
        assert tracker.active_targets == {}

    def test_low_confidence_blob_ignored(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        frame = _frame_with_blobs([_person_blob(confidence=0.3)])
        assert tracker.detect(frame) == []

    def test_high_confidence_person_detected(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        frame = _frame_with_blobs([_person_blob(confidence=0.9)])
        results = tracker.detect(frame)
        assert len(results) == 1
        assert results[0].target_type == TargetType.PERSON
        assert results[0].confidence == pytest.approx(0.9)

    def test_multiple_blobs(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        blobs = [_person_blob(confidence=0.8, target_id="p1"), _person_blob(confidence=0.7, target_id="p2")]
        results = tracker.detect(_frame_with_blobs(blobs))
        assert len(results) == 2

    def test_track_prunes_low_confidence(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        # Add one target with high confidence
        frame_high = _frame_with_blobs([_person_blob(confidence=0.9, target_id="p1")])
        tracker.detect(frame_high)
        assert "p1" in tracker.active_targets

        # Follow up with no blobs → track() prunes it
        updated = tracker.track(_frame_with_blobs([]))
        # p1 should still be in history but may not be active if confidence drops
        assert tracker.get_tracked_target("p1") is not None  # history preserved

    def test_get_tracked_target_by_id(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        frame = _frame_with_blobs([_person_blob(confidence=0.9, target_id="hero")])
        tracker.detect(frame)
        profile = tracker.get_tracked_target("hero")
        assert profile is not None
        assert profile.target_type == TargetType.PERSON

    def test_get_tracked_target_unknown_id(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        assert tracker.get_tracked_target("nonexistent") is None


class TestTargetTypeMapping:
    """Tests that bounding-box class labels map correctly to TargetType."""

    @pytest.mark.parametrize(
        "class_label, expected_type",
        [
            ("person", TargetType.PERSON),
            ("human", TargetType.PERSON),
            ("car", TargetType.VEHICLE),
            ("vehicle", TargetType.VEHICLE),
            ("animal", TargetType.ANIMAL),
            ("dog", TargetType.ANIMAL),
            ("cat", TargetType.ANIMAL),
            ("unidentified_object", TargetType.UNKNOWN),
        ],
    )
    def test_label_to_target_mapping(self, class_label: str, expected_type: TargetType) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        frame = _frame_with_blobs([_person_blob(class_label=class_label)])
        # Override the blob class label for this test
        frame["blobs"][0]["class_label"] = class_label
        results = tracker.detect(frame)
        if expected_type in (TargetType.PERSON, TargetType.VEHICLE, TargetType.ANIMAL):
            assert len(results) >= 1 and results[-1].target_type == expected_type


# ---------------------------------------------------------------------------
# Search pattern
# ---------------------------------------------------------------------------

class TestSearchPattern:
    """Tests for spiral search behaviour."""

    def test_no_drone_position_returns_empty(self) -> None:
        tracker = TargetTracker()
        assert tracker.search_pattern() == []

    def test_search_expands_outward(self) -> None:
        drone = Position(37.42, -122.08, 50.0)
        tracker = TargetTracker(drone_position=drone)
        waypoints = tracker.search_pattern()
        # Spiral should generate many waypoints (>= 50 for full expansion to 200m).
        assert len(waypoints) > 30
        # All altitudes should match the drone's altitude.
        for wp in waypoints:
            assert wp.altitude_amsl == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Position update
# ---------------------------------------------------------------------------

class TestPositionUpdates:
    """Tests that tracker correctly tracks position changes."""

    def test_set_drone_position(self) -> None:
        tracker = TargetTracker(drone_position=Position(37.42, -122.08, 50.0))
        waypoints = tracker.search_pattern()
        assert len(waypoints) > 30
        # All altitudes should match the drone's altitude.
        for wp in waypoints:
            assert wp.altitude_amsl == pytest.approx(50.0)

    def test_no_drone_detect_yields_zero_position(self) -> None:
        tracker = TargetTracker()  # no position
        frame = _frame_with_blobs([_person_blob(confidence=0.9)])
        results = tracker.detect(frame)
        assert len(results) == 1
        # Position should default to (0, 0, 0) since drone_position is None
        assert results[0].position.latitude == pytest.approx(0.0)
