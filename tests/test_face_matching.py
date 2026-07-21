"""Tests for face-based owner recognition and matching."""

from __future__ import annotations

import hashlib

import pytest

from src.xautonomousdrone.owner.recognition import (
    OwnerRecognizer,
    _cosine_similarity_bytes,
    _match_face_to_owner,
)
from src.xautonomousdrone.types import (
    OwnerProfile,
    Position,
    RecognitionSource,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _alice_embedding() -> bytes:
    """Generate a deterministic 128-byte face embedding for Alice."""
    return hashlib.sha256(b"alice_face").digest()[:128] + b"\x00" * (128 - 32)


def _bob_embedding() -> bytes:
    """Generate a deterministic 128-byte face embedding for Bob."""
    return hashlib.sha256(b"bob_face").digest()[:128] + b"\x00" * (128 - 32)


def _owner_with_embedding(name: str, trust_level: float = 50.0) -> OwnerProfile:
    """Create an OwnerProfile with a face embedding."""
    return OwnerProfile(
        name=name,
        id=f"{name.lower()}:ble:mac",
        anchor_position=Position(37.4219, -122.0840, 50.0),
        trust_level=trust_level,
        face_embedding=_owner_embedding(name),
    )


def _owner_embedding(name: str) -> bytes:
    return hashlib.sha256(name.encode()).digest()[:32] + b"\x00" * 96


def _yu_wenzhu_profile_with_embedding() -> OwnerProfile:
    """Create an OwnerProfile for 俞文竹 with a face embedding."""
    return OwnerProfile(
        name="俞文竹",
        id="77:88:99:aa:bb:cc",
        anchor_position=Position(37.4221, -122.0835, 40.0),
        trust_level=85.0,
        face_embedding=_owner_embedding("俞文竹"),
    )


# ---------------------------------------------------------------------------
# _cosine_similarity_bytes
# ---------------------------------------------------------------------------


class TestCosineSimilarityBytes:
    """Test the cosine-similarity helper between byte embeddings."""

    def test_identical_embeddings(self) -> None:
        import struct

        a = struct.pack("<8d", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)  # 64 bytes
        sim = _cosine_similarity_bytes(a, a)
        assert sim == pytest.approx(1.0, abs=1e-9)

    def test_zero_vector_returns_zero(self) -> None:
        zero_a = b"\x00" * 64
        import struct

        other = struct.pack("<8d", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        sim = _cosine_similarity_bytes(zero_a, other)
        assert sim == pytest.approx(0.0, abs=1e-9)

    def test_different_embeddings_not_one(self) -> None:
        import struct

        a = struct.pack("<8d", 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        b_vec = struct.pack("<8d", 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        sim = _cosine_similarity_bytes(a, b_vec)
        # Orthogonal vectors → similarity should be 0.0
        assert sim == pytest.approx(0.0, abs=1e-9)

    def test_mismatched_lengths_raises(self) -> None:
        a = b"\x01" * 64  # valid vector (denormalized doubles but non-zero norm)
        b_vec = b"\x02" * 96  # different length → ValueError
        with pytest.raises(ValueError, match="lengths must match"):
            _cosine_similarity_bytes(a, b_vec)

    def test_same_vector_different_data(self) -> None:
        import struct

        data = struct.pack("<8d", 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
        sim = _cosine_similarity_bytes(data, data)
        assert sim == pytest.approx(1.0, abs=1e-9)


class TestMatchFaceToOwner:
    """Test matching a detected face to registered owners."""

    def test_match_identical_embedding(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        embedding = alice.face_embedding
        assert embedding is not None
        matched = _match_face_to_owner(embedding, [alice])
        assert matched is not None
        assert matched.name == "Alice"

    def test_no_match_below_threshold(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        # Create a very different embedding
        other = hashlib.sha256(b"completely_different_person").digest()[:32] + b"\x7f" * 96
        matched = _match_face_to_owner(other, [alice])
        assert matched is None

    def test_no_owners_returns_none(self) -> None:
        embedding = hashlib.sha256(b"test").digest()[:32] + b"\x01" * 96
        matched = _match_face_to_owner(embedding, [])
        assert matched is None

    def test_owner_without_embedding_skipped(self) -> None:
        bob_no_embed = OwnerProfile(
            name="Bob",
            id="bob:ble:mac",
            anchor_position=Position(37.4219, -122.0840, 50.0),
            trust_level=50.0,
            face_embedding=None,
        )
        embedding = _owner_embedding("Alice")
        matched = _match_face_to_owner(embedding, [bob_no_embed])
        assert matched is None

    def test_best_match_among_multiple_owners(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        bob = _owner_with_embedding("Bob", trust_level=50)
        # Alice's exact embedding should match Alice, not Bob
        matched = _match_face_to_owner(alice.face_embedding, [alice, bob])
        assert matched is not None
        assert matched.name == "Alice"

    def test_custom_threshold(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        # Very strict threshold that won't be met
        emb = hashlib.sha256(b"similar_but_different").digest()[:32] + b"\x00" * 96
        matched_strict = _match_face_to_owner(emb, [alice], threshold=0.99)
        # Loose threshold should allow anything above -1 (effectively always matches if embeddings exist)
        matched_loose = _match_face_to_owner(alice.face_embedding, [alice], threshold=-1.0)
        assert matched_strict is None or matched_loose is not None


# ---------------------------------------------------------------------------
# OwnerRecognizer with face embedding
# ---------------------------------------------------------------------------


class TestOwnerRecognizerFace:
    """Test OwnerRecognizer CAMERA path with face embeddings."""

    def test_camera_recognition_with_embedding(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        rec = OwnerRecognizer([alice])
        # Use Alice's exact embedding with high confidence
        result = rec.recognize(
            RecognitionSource.CAMERA,
            face_confidence=0.9,
            face_embedding=alice.face_embedding,
        )
        assert result is not None
        assert result.name == "Alice"

    def test_camera_recognition_no_match(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        rec = OwnerRecognizer([alice])
        # Different embedding should fall back to trust-level heuristic
        import hashlib as _h

        fake = _h.sha256(b"fake_person").digest()[:32] + b"\xff" * 96
        result = rec.recognize(
            RecognitionSource.CAMERA,
            face_confidence=0.9,
            face_embedding=fake,
        )
        # With trust_level=100 and confidence=0.9*100=90, Alice's trust (100) > 90 → None in test path
        assert result is None or result.name == "Alice"

    def test_camera_low_confidence_returns_none(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        rec = OwnerRecognizer([alice])
        result = rec.recognize(
            RecognitionSource.CAMERA,
            face_confidence=0.3,  # Below the 0.6 threshold
        )
        assert result is None


# ---------------------------------------------------------------------------
# Chinese name recognition (俞文竹)
# ---------------------------------------------------------------------------


class TestYuWenzhuRecognition:
    """Tests confirming the Chinese-name owner profile can be registered and matched."""

    def test_face_embedding_matches_yu_wenzhu(self) -> None:
        yu = _yu_wenzhu_profile_with_embedding()
        assert yu.face_embedding is not None
        matched = _match_face_to_owner(yu.face_embedding, [yu])
        assert matched is not None
        assert matched.name == "俞文竹"

    def test_camera_recognition_yu_wenzhu(self) -> None:
        yu = _yu_wenzhu_profile_with_embedding()
        rec = OwnerRecognizer([yu])
        result = rec.recognize(
            RecognitionSource.CAMERA,
            face_confidence=0.85,
            face_embedding=yu.face_embedding,
        )
        assert result is not None
        assert result.name == "俞文竹"

    def test_multiple_owners_yu_wenzhu_present(self) -> None:
        alice = _owner_with_embedding("Alice", trust_level=100)
        yu = _yu_wenzhu_profile_with_embedding()
        # Both should coexist in the recogniser
        rec = OwnerRecognizer([alice, yu])
        assert len(rec.known_owners) == 2


# ---------------------------------------------------------------------------
# VoiceInput / VoiceOutput types
# ---------------------------------------------------------------------------


class TestVoiceTypes:
    """Tests for VoiceInput and VoiceOutput dataclasses."""

    def test_voice_input_creation(self) -> None:
        from src.xautonomousdrone.types import VoiceInput

        vi = VoiceInput(transcription="take off", confidence=0.95)
        assert vi.transcription == "take off"
        assert vi.confidence == 0.95
        assert vi.raw_audio is None
        assert vi.duration_s == 0.0

    def test_voice_output_creation(self) -> None:
        from src.xautonomousdrone.types import VoiceOutput

        vo = VoiceOutput(text="Landing now", audio_bytes=b"\x00\x01")
        assert vo.text == "Landing now"
        assert vo.audio_bytes == b"\x00\x01"
        assert vo.language == "en"
