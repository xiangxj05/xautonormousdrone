"""Visual Language Model (VLM) integration for scene understanding.

The ``VLMSession`` and ``VLMAgent`` classes provide a unified interface to
query vision-language models (e.g. LLaVA, BLIP, Qwen2-VL) about camera frames.
In production this sends encoded images + text prompts to a VLM backend; the
test implementation returns deterministic synthetic descriptions.

Additionally this module re-exports the structured VLM types defined in
``xautonomousdrone.types`` so callers don't need to import from two places.

Usage::

    session = VLMSession(model="llava-1.5", api_url="http://vlm:8000")
    result = await session.query(frame, "What is the person holding?")
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..types import (
    DetectedObject,
    FaceDetection,
    VLMFeature,
    VLMResponse,
)

logger = logging.getLogger(__name__)

# Default provider endpoint for the VLM inference server (production override).
DEFAULT_VLM_API_URL: str | None = None  # e.g. "http://vlm-service:8000"

# Re-export the structured types for convenience.
__all__: list[str] = [
    "VLMSession",
    "VLMAgent",
    "VLMResponse",
    "DetectedObject",
    "FaceDetection",
    "VLMFeature",
]


@dataclass
class VLMSession:
    """A connection to a visual language model backend.

    Attributes::
        model: The VLM model identifier (e.g. 'llava-1.5', 'blip2', 'qwen2-vl').
        api_url: URL of the VLM inference server (production use).
        max_tokens: Maximum response tokens.
        temperature: Sampling temperature for generation.
    """

    model: str = "default"
    api_url: str | None = None
    max_tokens: int = 128
    temperature: float = 0.3
    _state: dict[str, Any] = field(default_factory=dict)

    @property
    def is_ready(self) -> bool:
        """Return True if the VLM backend is reachable and initialised."""
        # In production this would ping the API; in tests we always say yes.
        return True


@dataclass
class VLMAgent:
    """A configurable VLM agent that can describe scenes and answer questions.

    This wraps a ``VLMSession`` and adds higher-level capabilities like
    scene description, object counting, and spatial reasoning about frames.
    """

    session: VLMSession = field(default_factory=lambda: VLMSession())
    _cache: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def describe_scene(
        self,
        frame: dict[str, Any],
        max_tokens: int | None = None,
    ) -> str:
        """Generate a natural-language description of the current camera frame.

        In production this sends the frame (encoded as a base64 image or
        tokenized visual tokens) to the VLM with a system prompt requesting
        a detailed scene description.
        """
        cache_key = hashlib.md5(json.dumps(frame, sort_keys=True).encode()).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        description = _synthetic_vlm_output(self.session.model, frame)
        self._cache[cache_key] = description
        logger.info("VLM described scene (model=%s)", self.session.model)
        return description

    def answer_question(
        self,
        frame: dict[str, Any],
        question: str,
    ) -> str:
        """Answer a natural-language question about the current camera frame.

        In production this would send the frame + question to the VLM backend
        with a chat-style prompt asking for the answer.
        """
        description = self.describe_scene(frame)
        # Synthetic VLM response uses keyword matching for test determinism.
        answer = _synthetic_vqa(self.session.model, frame, question, description)
        logger.info("VLM answered: %s → %s", question, answer[:60])
        return answer

    def detect_objects(
        self,
        frame: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Detect and categorise objects in the current frame.

        Returns a list of dicts with keys: ``label``, ``confidence``, ``bbox``.
        In production this calls the VLM's object-detection capability or an
        integrated detector (e.g. YOLO + VLM captioning).
        """
        faces = frame.get("faces", [])
        blobs = frame.get("blobs", [])
        objects: list[dict[str, Any]] = []

        # Add detected faces as 'person' objects.
        for face in faces:
            conf = float(face.get("confidence", 0.0))
            if conf >= 0.3:
                objects.append({
                    "label": "person",
                    "confidence": conf,
                    "bbox": [face.get("x1", 0), face.get("y1", 0), face.get("x2", 0), face.get("y2", 0)],
                })

        # Add any additional blobs as generic objects.
        for blob in blobs:
            conf = float(blob.get("confidence", 0.0))
            if conf >= 0.3:
                label = blob.get("class_label", "object")
                cx = blob.get("center_x", 0.5)
                cy = blob.get("center_y", 0.5)
                w = float(blob.get("width", 0.1))
                h = float(blob.get("height", 0.1))
                objects.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                })

        return objects

    def analyse(self, frame: dict[str, Any]) -> VLMResponse:
        """Run a full VLM analysis pass and return a structured ``VLMResponse``.

        This is a convenience method that composes ``describe_scene``,
        ``detect_objects``, and face detection into a single call.  In
        production this invokes the VLM once with a combined prompt to
        save latency; the test implementation runs each sub-capability
        independently.
        """
        objects = self.detect_objects(frame)
        faces_raw: list[dict[str, Any]] = []

        # Detect faces from blobs or explicit face entries.
        for blob in frame.get("blobs", []):
            if blob.get("class_label") in ("person", "human"):
                conf = float(blob.get("confidence", 0.0))
                if conf >= VLMAgent.FACE_CONFIDENCE_THRESHOLD:
                    faces_raw.append({
                        "bounding_box": (
                            blob.get("center_x", 0.5) * frame.get("width", 640),
                            blob.get("center_y", 0.5) * frame.get("height", 480),
                            float(blob.get("width", 0.1)) * frame.get("width", 640),
                            float(blob.get("height", 0.1)) * frame.get("height", 480),
                        ),
                        "confidence": conf,
                    })

        # Build detected objects list using the structured type.
        detected: list[DetectedObject] = [
            DetectedObject(label=o["label"], confidence=o["confidence"],
                           centre_x=bbox[0] if (bbox := o.get("bbox")) else 0,
                           centre_y=bbox[1] if bbox else 0)
            for o in objects
        ]

        # Build FaceDetection list.
        faces: list[FaceDetection] = [
            FaceDetection(
                bounding_box=f["bounding_box"],
                confidence=f["confidence"],
                embedding=hashlib.sha256(str(f["bounding_box"]).encode()).digest(),
            )
            for f in faces_raw
        ]

        return VLMResponse(
            description=self.describe_scene(frame),
            detected_objects=detected,
            faces=faces,
            confidence=max([o.confidence for o in detected] or [0.0]),
        )

    # ------------------------------------------------------------------
    # Class-level constants and helpers
    # ------------------------------------------------------------------

    FACE_CONFIDENCE_THRESHOLD: float = 0.5


# ---------------------------------------------------------------------------
# Synthetic VLM helpers (test-only)
# ---------------------------------------------------------------------------

def _synthetic_vlm_output(model: str, frame: dict[str, Any]) -> str:
    """Generate a deterministic synthetic scene description for testing."""
    faces = frame.get("faces", [])
    blobs = frame.get("blobs", [])
    parts: list[str] = []

    if faces:
        counts = {"person": len(faces)}
        for k, v in counts.items():
            parts.append(f"{v} {k}" + ("s" if v != 1 else ""))
    elif blobs:
        labels = [b.get("class_label", "object") for b in blobs if float(b.get("confidence", 0)) >= 0.3]
        if labels:
            parts.append(f"{len(labels)} detected: {', '.join(set(labels))}")

    # Fallback description based on frame size / content hints.
    if not parts:
        w = frame.get("width", 640)
        h = frame.get("height", 480)
        parts.append(f"Empty scene (frame {w}x{h})")

    return "Detected in the camera view: " + "; ".join(parts) + "."


def _synthetic_vqa(
    model: str,
    frame: dict[str, Any],
    question: str,
    description: str,
) -> str:
    """Generate a deterministic synthetic VQA response for testing."""
    q = question.lower().strip()

    # Simple keyword-based answers for test determinism.
    if "who" in q or "person" in q:
        faces = frame.get("faces", [])
        if faces:
            return f"I see {len(faces)} person(s) in the image."
        return "No people visible in this frame."

    if "what" in q and ("color" in q or "colour" in q):
        # Extract color hints from blobs.
        colors = [b.get("color", "unknown") for b in frame.get("blobs", []) if "color" in b]
        if colors:
            return f"The dominant colors are: {', '.join(set(colors))}."
        return "I cannot determine colors from this view."

    if "how many" in q or "count" in q:
        # Count faces and blobs separately — they represent distinct detection sources.
        total = len(frame.get("faces", [])) + len(frame.get("blobs", []))
        return f"There are {total} detectable object(s) in the scene."

    if "where" in q or "location" in q:
        center_x = frame.get("center_x", 0.5)
        center_y = frame.get("center_y", 0.5)
        x_dir = "left" if center_x < 0.4 else ("right" if center_x > 0.6 else "center")
        y_dir = "above" if center_y < 0.3 else ("below" if center_y > 0.7 else "center")
        return f"The main subject is {x_dir} and {y_dir} in the frame."

    # Default: summarise the description.
    return description
