"""Core data structures for the autonomous drone system.

All cross-module contracts flow through these types — if a module needs
to talk about position, waypoints, or flight state it should use one of
these classes rather than passing raw lat/lng/tuple objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto


@dataclass(frozen=True)
class Obstacle:
    """Known obstacle in WGS84 space."""

    position: Position
    radius_m: float  # safety margin around the obstacle centre


# ---------------------------------------------------------------------------
# Position helpers
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Position:
    """WGS84 geographic position."""

    latitude: float  # degrees
    longitude: float  # degrees
    altitude_amsl: float  # metres above mean sea level

    def distance_to(self, other: Position) -> float:
        """Approximate haversine distance in metres.

        Uses the spherical law of cosines — good enough for
        intra-mission distances (< 50 km).
        """
        dlat = math.radians(other.latitude - self.latitude)
        dlon = math.radians(other.longitude - self.longitude)
        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(math.radians(self.latitude))
            * math.cos(math.radians(other.latitude))
            * math.sin(dlon / 2) ** 2
        )
        return 2 * 6_371_000 * math.asin(math.sqrt(a))

    def bearing_to(self, other: Position) -> float:
        """Bearing in degrees from self toward *other*.

        Returns a value in ``[0, 360)`` measured clockwise from north.
        """
        lat1 = math.radians(self.latitude)
        lat2 = math.radians(other.latitude)
        dlon = math.radians(other.longitude - self.longitude)
        x = math.sin(dlon) * math.cos(lat2)
        y = (
            math.cos(lat1) * math.sin(lat2)
            - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        )
        return (math.degrees(math.atan2(x, y)) + 360) % 360


# ---------------------------------------------------------------------------
# State estimate
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class StateEstimate:
    """Current fusion of GPS, IMU, and other sensor data."""

    position: Position
    velocity_ned: tuple[float, float, float] = field(default_factory=lambda: (0.0, 0.0, 0.0))
    heading_deg: float = 0.0  # magnetic heading
    fix_type: int = 0  # GPS fix type (1=no fix .. 6=RTK)
    satellites_visible: int = 0
    battery_voltage: float = 0.0
    battery_remaining_pct: float = 0.0


# ---------------------------------------------------------------------------
# Mission primitives
# ---------------------------------------------------------------------------

class FlightMode(Enum):
    """High-level autonomous flight modes."""

    MANUAL = auto()
    RTH = auto()
    STABILIZE = auto()
    ALT_HOLD = auto()
    LOITER = auto()
    AUTO = auto()  # ArduPilot "Auto" — waypoint following


class Command(Enum):
    """High-level commands the autonomy stack can issue."""

    TAKEOFF = auto()
    LAND = auto()
    SET_WAYPOINT = auto()
    SET_LOITER = auto()
    SET_ALTITUDE = auto()
    RTH = auto()
    ARM = auto()
    DISARM = auto()
    KILL = auto()


@dataclass(slots=True)
class Waypoint:
    """A single mission waypoint."""

    latitude: float
    longitude: float
    altitude_amsl: float  # metres AMSL (ArduPilot convention)
    param1: float = 0.0  # hold time at waypoint (seconds), or speed for some modes
    param2: float = 0.0
    param3: float = 0.0
    param4: float = 0.0


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SafetyStatus:
    """Current safety assessment of the vehicle."""

    battery_remaining_pct: float
    geofence_clear: bool
    signal_strength: float  # 0-100 %
    home_position_known: bool
    gps_accuracy: str = "unknown"  # "good", "fair", "poor"

    @property
    def is_safe(self) -> bool:
        """Return True if all critical safety criteria are met."""
        return (
            self.battery_remaining_pct >= 15.0
            and self.geofence_clear
            and self.signal_strength >= 30.0
            and self.home_position_known
            and self.gps_accuracy != "poor"
        )

    @property
    def needs_rth(self) -> bool:
        """Return True if a return-to-home should be triggered."""
        return (
            self.battery_remaining_pct < 25.0
            or not self.geofence_clear
            or self.signal_strength < 10.0
            or not self.home_position_known
        )


# ---------------------------------------------------------------------------
# Owner recognition and interaction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OwnerProfile:
    """Profile of a trusted drone operator.

    Attributes::
        name: Human-readable label for the owner.
        id: Unique identifier (e.g., BLE MAC address or GPS anchor).
        anchor_position: Last known position of this owner.
        trust_level: 0-100, higher = more trusted (affects which commands are accepted).
        face_embedding: Optional byte array from a face-recognition model.
            When present the CAMERA recognition source can match the
            operator by comparing embeddings rather than relying on
            heuristics.
    """

    name: str
    id: str
    anchor_position: Position
    trust_level: float = 50.0
    face_embedding: bytes | None = None


class RecognitionSource(Enum):
    """How a target/owner was identified."""

    CAMERA = auto()       # Visual recognition from onboard camera
    BLE_BEACON = auto()   # Proximity detection via BLE signal
    GPS_PROXIMITY = auto()  # Positional proximity to known anchor


class TargetType(Enum):
    """Known categories of trackable targets."""

    PERSON = auto()
    VEHICLE = auto()
    ANIMAL = auto()
    UNKNOWN = auto()


@dataclass(slots=True)
class TargetProfile:
    """A tracked target (person, vehicle, animal, etc.)."""

    target_id: str  # unique identifier from the vision pipeline
    target_type: TargetType
    position: Position  # last known position from visual odometry
    confidence: float = 0.0  # detection confidence in [0, 1]
    recognition_source: RecognitionSource = RecognitionSource.CAMERA


class InstructionKind(Enum):
    """Semantic categories of owner instructions."""

    FLY_TO = auto()         # "fly to the park" → SET_WAYPOINT
    FOLLOW_ME = auto()      # "follow me" → track owner anchor
    LAND_NOW = auto()       # "land now" → LAND
    TAKEOFF = auto()        # "take off" → TAKEOFF
    FIND_TARGET = auto()    # "find the red car" → SEARCH then TRACK
    HOLD_POSITION = auto()  # "hold position" → LOITER
    RTH = auto()            # "return home" → RTH


@dataclass(slots=True)
class AudioCommand:
    """Parsed command from an audio/instruction input.

    Attributes::
        raw_text: The original transcription string.
        kind: Semantic command category.
        target: Optional TargetProfile if the command identified a specific target.
        param_position: Optional target position (e.g. for FLY_TO).
        trust_required: Minimum trust_level needed to execute this command (0-100).
    """

    raw_text: str
    kind: InstructionKind
    trust_required: float = 0.0
    target: TargetProfile | None = None
    param_position: Position | None = None


class FollowBehavior(Enum):
    """How the drone maintains distance when following a target."""

    CONSTANT_DISTANCE = auto()   # Maintain fixed offset from target
    ADAPTIVE_DISTANCE = auto()   # Adjust based on terrain/safety
    TERRAIN_FLOOR = auto()       # Stay at constant altitude while tracking


# ---------------------------------------------------------------------------
# VLM (Vision Language Model) output types
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class VLMResponse:
    """Structured result from a Vision-Language Model analysis pass.

    Attributes::
        description: Natural-language summary of the frame content.
        detected_objects: List of objects the model identified with their
            bounding-box centre in normalised image coordinates ``[0, 1]``
            and estimated class label.
        faces: Face detections with optional embeddings for matching.
        confidence: Overall model confidence (0-1).
    """

    description: str
    detected_objects: list[DetectedObject] = field(default_factory=list)
    faces: list[FaceDetection] = field(default_factory=list)
    confidence: float = 0.0


@dataclass(slots=True)
class DetectedObject:
    """A single object identified by a VLM or detection model."""

    label: str
    centre_x: float  # normalised image coordinate [0, 1]
    centre_y: float
    confidence: float


@dataclass(slots=True)
class FaceDetection:
    """Face detected in an image frame with optional embedding.

    Attributes::
        bounding_box: ``(top_left_x, top_left_y, width, height)`` in pixels.
        landmark_5p: Optional list of 5 facial landmarks (x, y).
        embedding: Optional face-encoding bytes for downstream matching.
        confidence: Detection confidence (0-1).
    """

    bounding_box: tuple[float, float, float, float]
    landmark_5p: list[tuple[float, float]] | None = None
    embedding: bytes | None = None
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# ASR (Automatic Speech Recognition) output types
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class VoiceInput:
    """Audio capture + transcription result passed to the command pipeline.

    Attributes::
        raw_audio: Raw audio bytes (PCM) or None if only text is available.
        transcription: Text produced by the ASR model.
        confidence: ASR confidence score for the transcription (0-1).
        duration_s: Duration of the captured audio segment.
    """

    transcription: str
    confidence: float = 0.0
    raw_audio: bytes | None = None
    duration_s: float = 0.0


# ---------------------------------------------------------------------------
# TTS (Text-to-Speech) output types
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class VoiceOutput:
    """Synthesised speech response from the drone.

    Attributes::
        text: The original text that was synthesised.
        audio_bytes: Synthesised PCM audio bytes.
        language: BCP-47 language tag used for synthesis.
    """

    text: str
    audio_bytes: bytes | None = None
    language: str = "en"


@dataclass(slots=True)
class VLMFeature:
    """Which VLM sub-capabilities are enabled (for configuration)."""

    face_detection: bool = True
    scene_description: bool = True
    object_detection: bool = True
    embedding_extraction: bool = True
