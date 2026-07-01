"""Visual target detection and tracking.

``TargetTracker`` ingests frames (represented as ``dict`` blobs in the
test harness) and produces ``TargetProfile`` objects with estimated
WGS84 positions derived from visual odometry + GPS overlay.  Production
code would wrap OpenCV / YOLO or a similar model here.
"""

from __future__ import annotations

import logging
import math
import uuid
from typing import Any

from ..types import Position, TargetProfile, TargetType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Visual blob representation (test-friendly)
# ---------------------------------------------------------------------------

class _VisualBlob:
    """A detected visual object in a frame."""

    def __init__(
        self,
        center_x: float,  # pixel coordinates, [0, 1]
        center_y: float,
        width: float,     # fraction of frame
        height: float,
        confidence: float,
        class_label: str,
    ) -> None:
        self.center_x = center_x
        self.center_y = center_y
        self.width = width
        self.height = height
        self.confidence = confidence
        self.class_label = class_label


_LABEL_TO_TARGET: dict[str, TargetType] = {
    "person": TargetType.PERSON,
    "human": TargetType.PERSON,
    "car": TargetType.VEHICLE,
    "vehicle": TargetType.VEHICLE,
    "animal": TargetType.ANIMAL,
    "dog": TargetType.ANIMAL,
    "cat": TargetType.ANIMAL,
}


# ---------------------------------------------------------------------------
# Target tracker
# ---------------------------------------------------------------------------

class TargetTracker:
    """Detect and track targets from camera frames.

    In production this wraps a detection model (e.g. YOLOv8) on live
    frames.  The test implementation uses a simple blob-confidence API.
    """

    # Minimum confidence to accept a detection as a real target.
    MIN_CONFIDENCE: float = 0.5

    def __init__(self, drone_position: Position | None = None) -> None:
        self._drone_position = drone_position
        self._track_history: dict[str, list[TargetProfile]] = {}
        self._active_targets: dict[str, TargetProfile] = {}

    @property
    def active_targets(self) -> dict[str, TargetProfile]:
        """Return currently tracked target profiles."""
        return dict(self._active_targets)

    def set_drone_position(self, position: Position) -> None:
        """Update the drone's GPS position for visual-odometry alignment."""
        self._drone_position = position

    def detect(self, frame: dict[str, Any]) -> list[TargetProfile]:
        """Run detection on *frame* and return new targets.

        *frame* is a dict compatible with either the test harness::

            {"blobs": [{"center_x": 0.5, "center_y": 0.5, ...}]}

        or a production wrapper around a vision model output.
        """
        blobs_raw = frame.get("blobs", [])
        new_targets: list[TargetProfile] = []

        for blob_raw in blobs_raw:
            confidence = blob_raw.get("confidence", 0.0)
            if confidence < self.MIN_CONFIDENCE:
                continue

            class_label = blob_raw.get("class_label", "unknown")
            target_type = _LABEL_TO_TARGET.get(class_label, TargetType.UNKNOWN)

            # Estimate position from visual centroid + drone heading.
            center_x = blob_raw.get("center_x", 0.5)
            center_y = blob_raw.get("center_y", 0.5)
            estimated_position = self._estimate_target_position(
                center_x, center_y, blob_raw.get("distance_m"),
            )

            target_id = blob_raw.get("target_id") or str(uuid.uuid4())[:8]
            profile = TargetProfile(
                target_id=target_id,
                target_type=target_type,
                position=estimated_position,
                confidence=confidence,
            )
            new_targets.append(profile)

            self._active_targets[target_id] = profile
            if target_id not in self._track_history:
                self._track_history[target_id] = []
            self._track_history[target_id].append(profile)

        logger.info("Detection found %d targets", len(new_targets))
        return new_targets

    def track(self, frame: dict[str, Any]) -> dict[str, TargetProfile]:
        """Run detection + tracking update.  Returns updated active targets."""
        self.detect(frame)

        # Prune targets that haven't been seen for more than 5 frames (simulated).
        stale_ids = []
        for tid, history in self._track_history.items():
            if len(history) > 0 and history[-1].confidence < 0.2:
                stale_ids.append(tid)
        for tid in stale_ids:
            del self._active_targets[tid]
            del self._track_history[tid]

        return dict(self._active_targets)

    def get_tracked_target(self, target_id: str) -> TargetProfile | None:
        """Return the latest position estimate for *target_id*, or None."""
        profile = self._active_targets.get(target_id)
        if profile is None and self._track_history:
            history = self._track_history.get(target_id, [])
            if history:
                profile = history[-1]
        return profile

    def search_pattern(self) -> list[Position]:
        """Generate a spiral-search waypoint pattern for FIND_TARGET.

        Returns waypoints expanding outward from the drone's current
        position in a square-spiral, starting at 5 m spacing and
        increasing by 5 m each step (capped at 200 m total radius).
        """
        if self._drone_position is None:
            return []

        waypoints: list[Position] = []
        radius = 5.0
        max_radius = 200.0
        dx, dy = 1.0, 0.0

        while radius <= max_radius:
            steps = int(radius / 5)
            for _ in range(steps):
                pos = Position(
                    latitude=self._drone_position.latitude + dy * radius * 0.00001,
                    longitude=self._drone_position.longitude + dx * radius * 0.00001,
                    altitude_amsl=self._drone_position.altitude_amsl,
                )
                waypoints.append(pos)
            # Rotate direction clockwise: (dx, dy) → (-dy, dx)
            dx, dy = -dy, dx
            radius += 5.0

        return waypoints

    # -- internal helpers ---

    def _estimate_target_position(
        self,
        center_x: float,
        center_y: float,
        distance_m: float | None,
    ) -> Position:
        """Estimate WGS84 position of a visual target from frame centroid.

        *center_x* and *center_y* are normalized pixel coords ``[0, 1]``.
        ``distance_m`` is the depth estimate; if absent, defaults to
        altitude_amsl (assuming ground-level target).
        """
        pos = self._drone_position
        if pos is None:
            return Position(latitude=0.0, longitude=0.0, altitude_amsl=0.0)

        # Simple offset model — production would use camera intrinsic params.
        dist = distance_m or pos.altitude_amsl

        # Approximate metres-per-degree at this latitude (cos(lat) correction).
        DEGREES_PER_METRE = 1.0 / 637_100.0  # ~0.000009 deg/metre
        cos_lat = max(math.cos(math.radians(pos.latitude)), 0.1)

        lat_offset = dist * DEGREES_PER_METRE
        lng_offset = dist * DEGREES_PER_METRE / cos_lat

        return Position(
            latitude=pos.latitude + lat_offset * (0.5 - center_y),
            longitude=pos.longitude + lng_offset * (0.5 - center_x),
            altitude_amsl=max(0, pos.altitude_amsl - dist * center_y),
        )
