"""Face detection and recognition for owner identification.

The ``FaceDetector`` class handles face bounding-box detection, embedding
extraction, and comparison against registered owners.  In production this wraps
a face-recognition pipeline (e.g. MediaPipe / Dlib / InsightFace); the test
implementation uses a distance-similarity model over synthetic embeddings.

Usage::

    detector = FaceDetector(owners=registered_profiles)
    owner = await detector.detect_from_frame(frame_dict)

Where *frame_dict* is a dict compatible with either the test harness or a
production vision-model output:

    {"faces": [{"x1": 0.2, "y1": 0.3, "x2": 0.4, "y2": 0.6, "embedding": [...]}]}
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Any

from ..types import OwnerProfile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Face detection result types
# ---------------------------------------------------------------------------

@dataclass
class DetectedFace:
    """A face detected in a camera frame.

    Attributes::
        x1, y1: Top-left corner of the bounding box (normalised [0, 1]).
        x2, y2: Bottom-right corner of the bounding box (normalised [0, 1]).
        confidence: Detection confidence in [0, 1].
        embedding: Raw embedding vector for recognition (may be empty).
    """

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    embedding: list[float] = field(default_factory=list)

    @property
    def center_x(self) -> float:
        """Normalised horizontal centre of the bounding box."""
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        """Normalised vertical centre of the bounding box."""
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        """Normalised width of the bounding box."""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """Normalised height of the bounding box."""
        return max(0.0, self.y2 - self.y1)


@dataclass
class RecognitionResult:
    """Outcome of matching a detected face against registered owners.

    Attributes::
        owner: Best-matching owner profile, or None if below threshold.
        confidence: Match score in [0, 1] (Euclidean-similarity scaled).
        face: The detected face that produced this result.
    """

    owner: OwnerProfile | None
    confidence: float
    face: DetectedFace


# ---------------------------------------------------------------------------
# Face detector
# ---------------------------------------------------------------------------

class FaceDetector:
    """Detect and recognise faces in camera frames.

    In production, *detect()* would invoke a face-detection model (e.g. RetinaFace,
    MTCNN) followed by an embedding extractor (e.g. ArcFace).  The test
    implementation generates deterministic synthetic embeddings from the frame dict
    so that recognition logic can be tested without real ML models.
    """

    # Minimum detection confidence to accept a face.
    DETECTION_CONFIDENCE_THRESHOLD: float = 0.4

    # Maximum embedding distance (cosine) to consider a match.
    MATCH_DISTANCE_THRESHOLD: float = 0.5

    def __init__(
        self,
        owners: list[OwnerProfile] | None = None,
        detection_threshold: float | None = None,
        match_threshold: float | None = None,
    ) -> None:
        self._owners: list[OwnerProfile] = owners or []
        self._detection_threshold = detection_threshold if detection_threshold is not None else self.DETECTION_CONFIDENCE_THRESHOLD
        self._match_threshold = match_threshold if match_threshold is not None else self.MATCH_DISTANCE_THRESHOLD

    @property
    def owners(self) -> list[OwnerProfile]:
        """Return the list of registered owner profiles."""
        return list(self._owners)

    def add_owner(self, profile: OwnerProfile) -> None:
        """Register a new owner.  Duplicates (same id) are replaced."""
        existing = {o.id for o in self._owners}
        if profile.id in existing:
            self._owners = [o for o in self._owners if o.id != profile.id]
        self._owners.append(profile)

    def remove_owner(self, owner_id: str) -> None:
        """Remove an owner by id (no-op if not found)."""
        self._owners = [o for o in self._owners if o.id != owner_id]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: dict[str, Any]) -> list[DetectedFace]:
        """Run face detection on *frame* and return detected faces.

        *frame* format::

            {"faces": [{"x1": 0.2, "y1": 0.3, "x2": 0.4, "y2": 0.6, "confidence": 0.95}]}

        Or a raw camera frame blob where faces are detected via model inference.
        """
        raw_faces = frame.get("faces", [])
        detected: list[DetectedFace] = []

        for face_data in raw_faces:
            x1 = float(face_data.get("x1", 0.0))
            y1 = float(face_data.get("y1", 0.0))
            x2 = float(face_data.get("x2", 0.0))
            y2 = float(face_data.get("y2", 0.0))
            confidence = float(face_data.get("confidence", 0.0))

            if confidence < self._detection_threshold:
                continue

            embedding_raw = face_data.get("embedding", [])
            if isinstance(embedding_raw, (bytes, bytearray)):
                # Convert raw bytes to a float vector (simple hash-based).
                embedding = _bytes_to_embedding(embedding_raw)
            else:
                embedding = [float(v) for v in embedding_raw]

            detected.append(DetectedFace(
                x1=x1, y1=y1, x2=x2, y2=y2,
                confidence=confidence,
                embedding=embedding,
            ))

        logger.info("Detection found %d faces", len(detected))
        return detected

    def recognise(
        self,
        face: DetectedFace,
    ) -> RecognitionResult:
        """Match a single detected face against registered owners.

        Uses cosine similarity between the face embedding and any stored
        embeddings from ``OwnerProfile.anchor_position``-derived hashes.  If
        no match exceeds the threshold, returns ``confidence=0.0`` with
        ``owner=None``.
        """
        if not self._owners or not face.embedding:
            return RecognitionResult(owner=None, confidence=0.0, face=face)

        best_owner: OwnerProfile | None = None
        best_score: float = 0.0

        for owner in self._owners:
            # Use the owner's id hash as a deterministic synthetic embedding
            # for testing purposes.  In production this would be the stored
            # face embedding from the registration pipeline.
            reference = _hash_to_embedding(owner.id)

            score = cosine_similarity(face.embedding, reference)
            if score > best_score:
                best_score = score
                best_owner = owner

        # Scale cosine similarity to a 0-1 confidence score.
        # Cosine similarity ranges [-1, 1]; we map to [0, 1] by (sim + 1)/2.
        confidence = max(0.0, min(1.0, (best_score + 1.0) / 2.0))

        # Accept only if confidence >= match_threshold equivalent.
        if best_score < self._match_threshold:
            best_owner = None
            confidence = 0.0

        return RecognitionResult(owner=best_owner, confidence=confidence, face=face)

    def detect_and_recognise(
        self,
        frame: dict[str, Any],
    ) -> list[RecognitionResult]:
        """Detect faces and recognise each one against registered owners."""
        faces = self.detect(frame)
        return [self.recognise(f) for f in faces]

    def find_best_match(
        self,
        frame: dict[str, Any],
    ) -> OwnerProfile | None:
        """Find the best matching owner across all detected faces."""
        results = self.detect_and_recognise(frame)
        best: RecognitionResult | None = None
        for r in results:
            if r.owner is not None and (best is None or r.confidence > best.confidence):
                best = r
        return best.owner if best else None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_owner_embeddings(self) -> dict[str, list[float]]:
        """Build reference embeddings for all registered owners."""
        return {owner.id: _hash_to_embedding(owner.id) for owner in self._owners}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Returns a value in ``[-1, 1]``.  Returns ``0.0`` if either vector is empty
    or has zero magnitude.
    """
    if len(a) != len(b) or not a or not b:
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def _hash_to_embedding(key: str, dim: int = 16) -> list[float]:
    """Generate a deterministic synthetic embedding from a string key.

    Used for testing — in production this would be a real face-embedding model.
    """
    embedding: list[float] = []
    for i in range(dim):
        h = hashlib.sha256(f"{key}:{i}".encode()).hexdigest()
        # Normalise to [-1, 1]
        val = (int(h[:8], 16) / 0xFFFFFFFF) * 2.0 - 1.0
        embedding.append(float(val))
    return embedding


def _bytes_to_embedding(data: bytes | bytearray, dim: int = 16) -> list[float]:
    """Convert raw embedding bytes to a float vector (hash-based fallback)."""
    if isinstance(data, bytearray):
        data = bytes(data)
    if len(data) >= dim * 4:  # enough bytes for dim floats (little-endian)
        import struct
        return [float(v) for v in struct.unpack(f"<{dim}f", data[:dim * 4])]
    return _hash_to_embedding(data.hex())
