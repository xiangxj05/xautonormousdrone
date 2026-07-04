"""Text-to-Speech (TTS) for drone voice responses.

The ``TTSEngine`` class converts text back into spoken audio so the drone can
verbally respond to commands (e.g. "Okay, landing now" or "Takeoff completed").
In production this wraps pyttsx3, espeak-ng, piper, or a cloud TTS API; the
test implementation returns deterministic synthetic audio bytes.

Usage::

    tts = TTSEngine(backend="piper")
    audio_bytes = await tts.synthesize("Takeoff completed", volume=0.8)
"""

from __future__ import annotations

import logging
import math
import re
import struct
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Default provider endpoint for the TTS inference server (production override).
DEFAULT_TTS_API_URL: str | None = None  # e.g. "http://tts-service:8002"


# ---------------------------------------------------------------------------
# TTS types
# ---------------------------------------------------------------------------

@dataclass
class SynthesizedAudio:
    """Result of text-to-speech synthesis.

    Attributes::
        audio_bytes: PCM audio data (16-bit, mono, at the engine's sample rate).
        duration_s: Duration of the generated audio in seconds.
        text: The original input text.
        backend: Which TTS backend was used.
    """

    audio_bytes: bytes
    duration_s: float = 0.0
    text: str = ""
    backend: str = "unknown"


# ---------------------------------------------------------------------------
# TTS engine
# ---------------------------------------------------------------------------

class TTSEngine:
    """Synthesise spoken audio responses for the drone to broadcast.

    Supported backends (production):

    - ``piper`` — fast, high-quality offline TTS based on VITS.
    - ``espeak-ng`` — lightweight speech synthesis for embedded systems.
    - ``pyttsx3`` — cross-platform text-to-speech using SAPI5/NSSpeech.
    - ``cloud`` — cloud-based TTS API (Google Cloud, AWS Polly, etc.).
    - ``synthetic`` — test backend that generates deterministic PCM wave data.

    The engine normalises the input text (lowercase, strip punctuation) and
    configures voice parameters (pitch, speed, volume) before synthesis.
    """

    # Default audio output configuration.
    DEFAULT_SAMPLE_RATE: int = 16000
    DEFAULT_CHANNELS: int = 1
    DEFAULT_SAMPLE_WIDTH: int = 2  # 16-bit PCM

    def __init__(
        self,
        backend: str = "synthetic",
        sample_rate: int | None = None,
        voice: str = "default",
        speed: int = 150,       # words-per-minute (espeak-ng scale)
        pitch: int = 50,         # 0-99, centre = 50
        volume: float = 0.75,   # 0.0-1.0
    ) -> None:
        self._backend = backend
        self._sample_rate = sample_rate or self.DEFAULT_SAMPLE_RATE
        self._voice = voice
        self._speed = speed
        self._pitch = pitch
        self._volume = volume
        self._last_result: SynthesizedAudio | None = None

    @property
    def last_synthesis(self) -> SynthesizedAudio | None:
        """Return the most recent synthesis result, or None."""
        return self._last_result

    @property
    def backend(self) -> str:
        """Current TTS backend name."""
        return self._backend

    @property
    def is_ready(self) -> bool:
        """Return True if the TTS engine is initialised and ready to synthesise."""
        return True

    @property
    def sample_rate(self) -> int:
        """Audio output sample rate in Hz."""
        return self._sample_rate

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        volume: float | None = None,
        pitch: int | None = None,
        speed: int | None = None,
    ) -> SynthesizedAudio:
        """Synthesise *text* into spoken audio.

        Args:
            text: The text to convert to speech.
            volume: Override the default volume (0.0-1.0).
            pitch: Override the default pitch (0-99).
            speed: Override the default speed (words per minute).

        Returns:
            A ``SynthesizedAudio`` result with PCM audio bytes.
        """
        vol = volume if volume is not None else self._volume
        pit = pitch if pitch is not None else self._pitch
        spd = speed if speed is not None else self._speed

        # Normalise input text.
        clean_text = text.strip().lower()
        clean_text = _strip_punctuation(clean_text)

        audio_bytes: bytes
        if self._backend == "synthetic":
            audio_bytes = _synthesize_pcm(clean_text, self._sample_rate, vol, spd, pit)
        else:
            # In production this would call the actual TTS backend.
            logger.info("TTS synthesising (backend=%s): %s", self._backend, clean_text[:60])
            audio_bytes = _synthetic_pcm_for_backend(self._backend, len(clean_text), self._sample_rate)

        # Estimate duration: synthetic PCM is ~1 word per 0.3s + filler.
        word_count = len(clean_text.split()) if clean_text else 0
        duration_s = max(0.1, word_count * 0.3 / (spd / 150.0))

        result = SynthesizedAudio(
            audio_bytes=audio_bytes,
            duration_s=duration_s,
            text=text.strip(),
            backend=self._backend,
        )
        self._last_result = result
        logger.info("TTS synthesized %.1fs of audio for '%s'", duration_s, clean_text[:40])
        return result

    def speak(
        self,
        text: str,
        volume: float | None = None,
    ) -> SynthesizedAudio:
        """Synthesise and 'speak' the text (convenience wrapper for testing)."""
        audio = self.synthesize(text, volume=volume)

        # In production this would play the audio through a speaker.
        # For now, just store and return the result.
        logger.info("TTS speak: %s (%.1fs)", audio.text[:60], audio.duration_s)
        return audio


# ---------------------------------------------------------------------------
# Synthetic TTS helpers (test-only)
# ---------------------------------------------------------------------------

def _strip_punctuation(text: str) -> str:
    """Remove common punctuation for synthetic TTS processing."""
    return re.sub(r"[^\w\s]", "", text).strip()


def _synthetic_pcm_for_backend(backend: str, text_len: int, sample_rate: int) -> bytes:
    """Generate deterministic PCM bytes based on backend and text length."""
    # Each character maps to ~0.1s of audio at the given sample rate.
    frames = max(int(text_len * 10), 160)  # minimum 10ms (160 samples @ 16kHz)
    return bytes([0x80] * frames * 2)  # silence (PCM mid-point for 16-bit)


def _synthesize_pcm(
    text: str,
    sample_rate: int,
    volume: float,
    speed: int,
    pitch: int,
) -> bytes:
    """Generate deterministic synthetic PCM audio for testing.

    Produces a 16-bit PCM WAV-like byte stream where the frequency and amplitude
    of the tone encode aspects of the input text for test-deterministic output.
    """
    if not text:
        return b"\x80\x00" * 160  # silence

    # Duration scales with text length; speed adjusts it.
    word_count = len(text.split())
    duration_samples = max(160, int(word_count * 480 / (speed / 150.0)))

    # Use text hash to determine tone frequency (for deterministic variation).
    text_hash = sum(ord(c) for c in text) % 100 + 100  # frequency range: 100-200 Hz
    amplitude = int(32767 * volume)

    samples: list[int] = []
    phase = 0.0
    phase_step = (text_hash * 2 * 3.14159) / sample_rate

    for _ in range(duration_samples):
        # Sine wave at the text-derived frequency, scaled by amplitude.
        value = int(amplitude * math.sin(phase))
        # Clamp to 16-bit range.
        value = max(-32768, min(32767, value & 0xFFFF))
        samples.append(value)
        phase += phase_step

    # Pack as little-endian 16-bit PCM.
    return struct.pack(f"<{len(samples)}h", *samples)


