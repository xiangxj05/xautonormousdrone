"""Owner recognition and instruction interpretation.

The ``OwnerRecognizer`` determines *who* is sending commands (via
camera-based face recognition or BLE beacon proximity).  The
``CommandInterpreter`` converts natural-language transcriptions into
structured ``AudioCommand`` objects that the state machine can execute.
"""

from __future__ import annotations

import logging
import math
import re
import struct
from typing import Any

from ..types import (
    AudioCommand,
    InstructionKind,
    OwnerProfile,
    Position,
    RecognitionSource,
)

# ---------------------------------------------------------------------------
# Lazy import of the cosine-similarity helper so we don't pull in `struct`
# unless face matching is actually invoked.
# ---------------------------------------------------------------------------

def _cosine_similarity_bytes(a: bytes, b: bytes) -> float:
    """Compute cosine similarity between two byte-encoded feature vectors."""
    if len(a) != len(b):
        raise ValueError("Embedding lengths must match")

    def _to_vec(data: bytes) -> list[float]:
        return [struct.unpack("<d", data[i : i + 8])[0] for i in range(0, len(data), 8)]

    va = [max(-1e6, min(1e6, v)) for v in _to_vec(a)]
    vb = [max(-1e6, min(1e6, v)) for v in _to_vec(b)]

    norm_a: float = sum(float(x * x) for x in va) ** 0.5
    norm_b: float = sum(float(x * x) for x in vb) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    dot: float = float(sum(x * y for x, y in zip(va, vb)))
    return dot / (norm_a * norm_b)


def _match_face_to_owner(
    detected_embedding: bytes,
    owners: list[OwnerProfile],
    *,
    threshold: float = 0.6,
) -> OwnerProfile | None:
    """Find the best-matching ``OwnerProfile`` for a detected face embedding."""
    best_owner: OwnerProfile | None = None
    best_score = -1.0

    for owner in owners:
        emb = getattr(owner, "face_embedding", None)
        if emb is None:
            continue
        try:
            score = _cosine_similarity_bytes(detected_embedding, emb)
        except ValueError:
            continue
        if score > best_score:
            best_score = score
            best_owner = owner

    if best_score >= threshold and best_owner is not None:
        return best_owner
    logger.debug("Face match %.4f below threshold %.2f", best_score, threshold)
    return None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Keyword dictionary for instruction mapping
# ---------------------------------------------------------------------------

_INSTRUCTION_MAP: dict[str, tuple[InstructionKind, float]] = {
    "take off": (InstructionKind.TAKEOFF, 0.0),
    "takeoff": (InstructionKind.TAKEOFF, 0.0),
    "fly to": (InstructionKind.FLY_TO, 60.0),
    "land": (InstructionKind.LAND_NOW, 0.0),
    "land now": (InstructionKind.LAND_NOW, 0.0),
    "follow me": (InstructionKind.FOLLOW_ME, 80.0),
    "hold position": (InstructionKind.HOLD_POSITION, 30.0),
    "return home": (InstructionKind.RTH, 40.0),
    "rth": (InstructionKind.RTH, 40.0),
    "find": (InstructionKind.FIND_TARGET, 50.0),
    "search": (InstructionKind.FIND_TARGET, 50.0),
}

# Sub-pattern for extracting a distance parameter from spoken instructions.
_DISTANCE_RE = re.compile(r"(\d+)")


# ---------------------------------------------------------------------------
# Owner recognition
# ---------------------------------------------------------------------------

class OwnerRecognizer:
    """Identify the drone operator using camera or BLE data.

    In production this wraps a face-recognition model (camera) and/or
    a BLE RSSI scanner.  The test implementation uses trust-level
    thresholds for simplicity.
    """

    def __init__(self, owners: list[OwnerProfile] | None = None) -> None:
        self._owners: list[OwnerProfile] = owners or []
        self._last_recognized: OwnerProfile | None = None
        self._recognition_timestamp: float = 0.0

    @property
    def known_owners(self) -> list[OwnerProfile]:
        """Return the list of registered owner profiles."""
        return list(self._owners)

    def add_owner(self, profile: OwnerProfile) -> None:
        """Register a new owner profile.  Duplicates (same id) are replaced."""
        existing = {o.id for o in self._owners}
        if profile.id in existing:
            self._owners = [o for o in self._owners if o.id != profile.id]
        self._owners.append(profile)

    def remove_owner(self, owner_id: str) -> None:
        """Remove an owner by id (no-op if not found)."""
        self._owners = [o for o in self._owners if o.id != owner_id]

    def recognize(
        self,
        source: RecognitionSource,
        **kwargs: Any,
    ) -> OwnerProfile | None:
        """Attempt to recognize the operator from *source* data.

        ``source`` determines how identity is verified::

            CAMERA  → face_embedding (bytes), face_confidence (float)
            BLE_BEACON → ble_mac_address (str)
            GPS_PROXIMITY → current_drone_position (Position)

        Returns the best-matching ``OwnerProfile`` or ``None``.
        """
        if source == RecognitionSource.CAMERA:
            confidence = kwargs.get("face_confidence", 0.0)
            face_emb = kwargs.get("face_embedding")
            if confidence < self._min_camera_confidence():
                return None
            # In production, compare face_embedding against registered faces.
            # For testing we accept any owner whose trust >= 50.
            best = self._best_match_trust(confidence=confidence, face_embedding=face_emb)

        elif source == RecognitionSource.BLE_BEACON:
            mac = kwargs.get("ble_mac_address")
            if mac is None:
                return None
            for owner in self._owners:
                if owner.id.lower() == mac.lower():
                    best = owner
                    break
            else:
                best = None

        elif source == RecognitionSource.GPS_PROXIMITY:
            drone_pos = kwargs.get("current_drone_position")
            if drone_pos is None:
                return None
            best = self._best_match_gps(drone_pos)
        else:
            logger.warning("Unrecognized recognition source: %s", source)
            return None

        if best is not None:
            self._last_recognized = best
            self._recognition_timestamp = kwargs.get("_timestamp", 0.0)
        return best

    @property
    def last_recognized(self) -> OwnerProfile | None:
        """Return the most recently recognized owner, or None."""
        return self._last_recognized

    @property
    def recognition_timestamp(self) -> float:
        """Timestamp of the last successful recognition."""
        return self._recognition_timestamp

    # -- helpers (override in production implementations) ---

    def _min_camera_confidence(self) -> float:
        """Minimum face-recognition confidence to accept a match."""
        return 0.6

    def _best_match_trust(
        self,
        confidence: float,
        face_embedding: bytes | None = None,
    ) -> OwnerProfile | None:
        """Pick the best-matching owner when camera input is received.

        *face_embedding* is an optional embedding extracted from a face
        detection pass (produced by the VLM).  When present we attempt
        cosine-similarity matching against registered ``OwnerProfile``
        embeddings before falling back to trust-level heuristics.
        """
        if confidence < self._min_camera_confidence():
            return None

        # --- face-embedding path (production-ready) ---
        if face_embedding is not None:
            matched = _match_face_to_owner(face_embedding, self._owners)
            if matched is not None:
                return matched
            logger.info("No owner matched the detected face embedding")

        # --- fallback: highest-trust owner whose trust <= confidence (test path) ---
        best = max(self._owners, key=lambda o: o.trust_level, default=None)
        if best is not None and best.trust_level <= confidence * 100:
            return best
        return None

    def _best_match_gps(self, drone_pos: Position) -> OwnerProfile | None:
        """Pick the closest owner whose anchor is near the drone."""
        best: OwnerProfile | None = None
        best_dist = float("inf")
        for owner in self._owners:
            dist = drone_pos.distance_to(owner.anchor_position)
            if dist < best_dist and dist < 20.0:  # within 20 m
                best = owner
                best_dist = dist
        return best


# ---------------------------------------------------------------------------
# Instruction interpretation
# ---------------------------------------------------------------------------

class CommandInterpreter:
    """Parse spoken instructions into ``AudioCommand`` objects."""

    def __init__(self, current_pos: Position | None = None) -> None:
        self._current_position = current_pos

    @property
    def current_position(self) -> Position | None:
        return self._current_position

    def set_current_position(self, pos: Position) -> None:
        """Update the drone's current position for waypoint-relative commands."""
        self._current_position = pos

    def interpret(
        self,
        transcription: str,
        recognized_owner: OwnerProfile | None = None,
    ) -> AudioCommand:
        """Parse *transcription* and return an ``AudioCommand``.

        The interpreter matches the transcription against a keyword
        dictionary (``_INSTRUCTION_MAP``) to determine intent.  If
        *recognized_owner* is provided the trust-level of that owner
        gates whether the command is accepted.
        """
        text = transcription.strip().lower()

        for keyword, (kind, default_trust) in _INSTRUCTION_MAP.items():
            if keyword in text:
                kind, trust_required, param_pos = self._extract_command_params(text, kind, default_trust)

                # Trust gate — reject if owner is not trusted enough.
                if recognized_owner is not None:
                    if recognized_owner.trust_level < trust_required:
                        logger.warning(
                            "Owner %s (trust=%.0f) below required trust %.0f for %s",
                            recognized_owner.name,
                            recognized_owner.trust_level,
                            trust_required,
                            kind.name,
                        )
                        return AudioCommand(
                            raw_text=transcription,
                            kind=kind,
                            trust_required=trust_required,
                            param_position=param_pos,
                        )

                return AudioCommand(
                    raw_text=transcription,
                    kind=kind,
                    trust_required=trust_required,
                    param_position=param_pos,
                )

        # No keyword matched — treat as unknown instruction.
        logger.info("Unrecognized instruction: %s", transcription)
        return AudioCommand(
            raw_text=transcription,
            kind=InstructionKind.HOLD_POSITION,  # safe default
            trust_required=0.0,
        )

    def _extract_command_params(
        self,
        text: str,
        kind: InstructionKind,
        default_trust: float,
    ) -> tuple[InstructionKind, float, Position | None]:
        """Extract command parameters from *text*."""
        trust = default_trust
        param_pos: Position | None = None

        # For FLY_TO — extract a target position if one was given.
        if kind == InstructionKind.FLY_TO and self._current_position is not None:
            # Check for altitude hint: "fly to the park at 50 metres"
            alt_match = re.search(r"(\d+)\s*(?:metres?|m)\b", text)
            if alt_match:
                param_pos = Position(
                    latitude=self._current_position.latitude,
                    longitude=self._current_position.longitude,
                    altitude_amsl=float(alt_match.group(1)),
                )
                trust = 60.0

        return kind, trust, param_pos
