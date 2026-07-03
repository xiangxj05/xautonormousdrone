"""Audio processing for voice instructions — ASR (speech-to-text) and TTS (text-to-speech).

This package provides:

- ``ASREngine`` — captures audio from a microphone or raw audio buffer,
  transcribes it via an ASR backend (Whisper, Vosk, PocketSphinx), and returns
  a text transcription.
- ``TTSEngine`` — synthesises spoken responses for the drone to broadcast
  back to the operator.

Both engines use a configurable backend so they work in tests without real
hardware or model dependencies.
"""

from .asr import ASREngine, Transcription
from .tts import TTSEngine

__all__ = ["ASREngine", "TTSEngine", "Transcription"]
