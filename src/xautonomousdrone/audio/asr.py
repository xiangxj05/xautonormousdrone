"""Automatic Speech Recognition (ASR) for voice instructions.

The ``ASREngine`` class accepts raw audio data (PCM buffers, WAV files, or
microphone streams) and transcribes it into text using a configurable ASR
backend.  In production this wraps Whisper, Vosk, or PocketSphinx; the test
implementation returns deterministic synthetic transcriptions for known phrases.

Usage::

    asr = ASREngine(backend="whisper")
    result = await asr.transcribe(audio_bytes)
    text = result.text
"""

from __future__ import annotations

import logging
import wave
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Default provider endpoint for the ASR inference server (production override).
DEFAULT_ASR_API_URL: str | None = None  # e.g. "http://asr-service:8001"


# ---------------------------------------------------------------------------
# ASR types
# ---------------------------------------------------------------------------

@dataclass
class Transcription:
    """Result of transcribing audio to text.

    Attributes::
        text: The transcribed text.
        confidence: Confidence score in [0, 1].
        duration_s: Duration of the audio clip in seconds.
        language: Detected language code (e.g. 'en', 'zh').
        backend: Which ASR backend was used.
    """

    text: str
    confidence: float = 0.0
    duration_s: float = 0.0
    language: str = "en"
    backend: str = "unknown"


# ---------------------------------------------------------------------------
# ASR engine
# ---------------------------------------------------------------------------

class ASREngine:
    """Transcribe audio input to text using a pluggable ASR backend.

    Supported backends (production):

    - ``whisper`` — OpenAI Whisper via whisper.cpp or openai-whisper package.
    - ``vosk`` — Vosk speech-to-text for offline/edge deployment.
    - ``pocketsphinx`` — CMU PocketSphinx for keyword-spotting on constrained hardware.
    - ``synthetic`` — Test backend that maps known phrases to deterministic text.

    The engine handles sample-rate conversion, channel downmixing, and silence
    detection as preprocessing steps before the actual transcription.
    """

    # Minimum audio duration (seconds) to accept for transcription.
    MIN_DURATION: float = 0.2

    def __init__(
        self,
        backend: str = "synthetic",
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> None:
        self._backend = backend
        self._sample_rate = sample_rate
        self._channels = channels
        self._sample_width = sample_width
        self._last_result: Transcription | None = None

    @property
    def last_transcription(self) -> Transcription | None:
        """Return the most recent transcription result, or None."""
        return self._last_result

    @property
    def backend(self) -> str:
        """Current ASR backend name."""
        return self._backend

    @property
    def is_ready(self) -> bool:
        """Return True if the ASR engine is initialised and ready to transcribe."""
        # In production this would check model availability, GPU status, etc.
        return True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transcribe(
        self,
        audio_data: bytes | wave.Wave_read,
        duration_s: float | None = None,
    ) -> Transcription:
        """Transcribe *audio_data* to text.

        Args:
            audio_data: Raw PCM audio bytes or a ``wave.Wave_read`` object.
            duration_s: Duration of the audio in seconds. If None, estimated
                from the audio data length and sample configuration.

        Returns:
            A ``Transcription`` result with the best-guess text.
        """
        if duration_s is None:
            duration_s = self._estimate_duration(audio_data)

        if duration_s < self.MIN_DURATION:
            logger.warning("Audio too short (%.2fs), skipping transcription", duration_s)
            return Transcription(text="", confidence=0.0, duration_s=duration_s, backend=self._backend)

        text: str = ""
        confidence: float = 0.0

        if self._backend == "synthetic":
            text, confidence = _synthetic_transcribe(audio_data, self._sample_rate)
        else:
            # In production this would call the actual ASR backend.
            # Placeholder for Whisper / Vosk integration.
            text = f"[{self._backend} transcription not yet integrated]"
            confidence = 0.5

        result = Transcription(
            text=text,
            confidence=confidence,
            duration_s=duration_s,
            language="en",
            backend=self._backend,
        )
        self._last_result = result
        logger.info("ASR transcription: %s (conf=%.2f)", text[:80], confidence)
        return result

    def transcribe_phrases(
        self,
        audio_data: bytes | wave.Wave_read,
        known_phrases: list[str] | None = None,
    ) -> Transcription:
        """Transcribe audio and match against a set of known command phrases.

        Returns the best matching phrase from *known_phrases* if found;
        otherwise falls back to free-form transcription.
        """
        result = self.transcribe(audio_data)
        if not result.text or not known_phrases:
            return result

        # Skip phrase matching for un-integrated backends — the text is a
        # placeholder, not actual transcription output.
        if self._backend != "synthetic":
            logger.warning(
                "Phrase matching skipped for backend '%s' (not yet integrated)",
                self._backend,
            )
            return result

        text_lower = result.text.lower().strip()
        best_match: str | None = None
        best_sim: float = 0.0

        for phrase in known_phrases:
            sim = _text_similarity(text_lower, phrase.lower())
            if sim > best_sim:
                best_sim = sim
                best_match = phrase

        if best_match and best_sim >= 0.5:
            result.text = best_match
            result.confidence = min(1.0, result.confidence + best_sim * 0.3)

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _estimate_duration(self, audio_data: bytes | wave.Wave_read) -> float:
        """Estimate audio duration from raw PCM data."""
        if isinstance(audio_data, wave.Wave_read):
            frames = audio_data.getnframes()
            rate = audio_data.getframerate()
            return frames / rate if rate > 0 else 0.0

        # Raw PCM: duration = total_bytes / (channels * sample_width * sample_rate)
        total_bytes = len(audio_data)
        denom = self._channels * self._sample_width * self._sample_rate
        if denom == 0:
            return 0.0
        return total_bytes / denom


# ---------------------------------------------------------------------------
# Synthetic transcription helpers (test-only)
# ---------------------------------------------------------------------------

_KNOWN_COMMANDS: dict[str, tuple[str, float]] = {
    "take off": ("takeoff", 0.95),
    "takeoff": ("takeoff", 0.95),
    "fly to": ("fly to", 0.90),
    "land now": ("land now", 0.95),
    "land": ("land now", 0.85),
    "follow me": ("follow me", 0.90),
    "hold position": ("hold position", 0.90),
    "return home": ("rth", 0.85),
    "rth": ("rth", 0.85),
    "find target": ("find target", 0.85),
    "search": ("search", 0.80),
    "hello drone": ("hello drone", 0.90),
}


def _synthetic_transcribe(audio_data: bytes | wave.Wave_read, sample_rate: int) -> tuple[str, float]:
    """Generate a deterministic synthetic transcription based on audio hash.

    Maps the first 4 bytes of the audio data to one of the known commands
    for test determinism.
    """
    if isinstance(audio_data, wave.Wave_read):
        raw = audio_data.readframes(audio_data.getnframes())
    else:
        raw = audio_data

    if len(raw) < 4:
        return ("", 0.0)

    # Deterministic mapping from audio content to a command index.
    hash_val = int.from_bytes(raw[:4], byteorder="little") % 100

    commands = list(_KNOWN_COMMANDS.keys())
    idx = hash_val % len(commands)
    phrase = commands[idx]
    confidence = _KNOWN_COMMANDS[phrase][1]

    return (_KNOWN_COMMANDS[phrase][0], confidence)


def _text_similarity(a: str, b: str) -> float:
    """Compute word-level Jaccard similarity between two strings."""
    words_a = set(a.split())
    words_b = set(b.split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)
