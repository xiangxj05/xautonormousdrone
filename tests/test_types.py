"""Tests for core data types (Position, SafetyStatus, VLM/ASR/TTS types)."""


import pytest

from src.xautonomousdrone.types import Position, SafetyStatus


class TestPositionDistance:
    """Test the haversine distance helper on Position."""

    def test_same_position(self) -> None:
        pos = Position(37.0, -122.0, 100)
        dist = pos.distance_to(pos)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_equator_distance_approx(self) -> None:
        """Two points 1 degree apart at the equator ~111 km."""
        a = Position(0.0, 0.0, 0)
        b = Position(0.5, 0.0, 0)
        dist = a.distance_to(b)
        assert dist == pytest.approx(55_767, rel=0.01)

    def test_north_south(self) -> None:
        """Moving along a meridian by 1 degree ~111 km."""
        north = Position(38.0, -122.0, 0)
        south = Position(37.0, -122.0, 0)
        dist = south.distance_to(north)
        assert dist == pytest.approx(111_300, rel=0.01)


class TestPositionBearing:
    """Test the bearing helper on Position."""

    def test_north_bearing(self) -> None:
        a = Position(37.0, -122.0, 0)
        b = Position(38.0, -122.0, 0)
        bearing = a.bearing_to(b)
        assert bearing == pytest.approx(0.0, abs=0.5)

    def test_east_bearing(self) -> None:
        a = Position(37.0, -122.0, 0)
        b = Position(37.0, -121.0, 0)
        bearing = a.bearing_to(b)
        assert bearing == pytest.approx(90.0, rel=0.05)

    def test_self_bearing(self) -> None:
        a = Position(37.0, -122.0, 0)
        bearing = a.bearing_to(a)
        assert bearing == pytest.approx(0.0, abs=0.5)


class TestSafetyStatus:
    """Test the SafetyStatus composite."""

    def test_safe_baseline(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=50.0,
            geofence_clear=True,
            signal_strength=80.0,
            home_position_known=True,
            gps_accuracy="good",
        )
        assert status.is_safe is True

    def test_battery_below_threshold(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=10.0,
            geofence_clear=True,
            signal_strength=80.0,
            home_position_known=True,
            gps_accuracy="good",
        )
        assert status.is_safe is False
        assert status.needs_rth is True

    def test_geofence_breach(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=50.0,
            geofence_clear=False,
            signal_strength=80.0,
            home_position_known=True,
            gps_accuracy="good",
        )
        assert status.is_safe is False

    def test_needs_rth_when_critical(self) -> None:
        status = SafetyStatus(
            battery_remaining_pct=10.0,
            geofence_clear=False,
            signal_strength=5.0,
            home_position_known=False,
            gps_accuracy="poor",
        )
        assert status.needs_rth is True


# ---------------------------------------------------------------------------
# VLM / ASR / TTS type tests
# ---------------------------------------------------------------------------


class TestVLMTypes:
    """Tests for VLM output types."""

    def test_vlm_response(self) -> None:
        from src.xautonomousdrone.types import VLMResponse

        resp = VLMResponse(description="test scene", confidence=0.85)
        assert resp.description == "test scene"
        assert resp.confidence == 0.85
        assert len(resp.detected_objects) == 0
        assert len(resp.faces) == 0

    def test_detected_object(self) -> None:
        from src.xautonomousdrone.types import DetectedObject

        obj = DetectedObject(label="car", centre_x=0.2, centre_y=0.6, confidence=0.75)
        assert obj.label == "car"
        assert obj.centre_x == 0.2

    def test_face_detection(self) -> None:
        from src.xautonomousdrone.types import FaceDetection

        fd = FaceDetection(bounding_box=(10, 20, 30, 40), confidence=0.9)
        assert fd.bounding_box == (10, 20, 30, 40)


class TestVoiceTypes:
    """Tests for VoiceInput and VoiceOutput types."""

    def test_voice_input(self) -> None:
        from src.xautonomousdrone.types import VoiceInput

        vi = VoiceInput(transcription="take off", confidence=0.95, duration_s=1.2)
        assert vi.transcription == "take off"
        assert vi.confidence == 0.95
        assert vi.duration_s == pytest.approx(1.2)

    def test_voice_output(self) -> None:
        from src.xautonomousdrone.types import VoiceOutput

        vo = VoiceOutput(text="Landing now", audio_bytes=b"\\x00\\x01", language="en")
        assert vo.text == "Landing now"
        assert vo.language == "en"


class TestVLMFeatureConfig:
    """Tests for VLMFeature capability configuration."""

    def test_default_all_enabled(self) -> None:
        from src.xautonomousdrone.types import VLMFeature

        feat = VLMFeature()
        assert feat.face_detection is True
        assert feat.scene_description is True
        assert feat.object_detection is True
        assert feat.embedding_extraction is True


class TestOwnerProfileFaceEmbedding:
    """Tests for OwnerProfile with face_embedding field."""

    def test_owner_without_face_embedding(self) -> None:
        from src.xautonomousdrone.types import OwnerProfile, Position

        owner = OwnerProfile(
            name="Alice",
            id="aa:bb:cc",
            anchor_position=Position(37.0, -122.0, 50),
        )
        assert owner.face_embedding is None

    def test_owner_with_face_embedding(self) -> None:
        from src.xautonomousdrone.types import OwnerProfile, Position

        emb = b"\xab\xcd\xef" * 10
        owner = OwnerProfile(
            name="Bob",
            id="dd:ee:ff",
            anchor_position=Position(37.5, -122.1, 40),
            face_embedding=emb,
        )
        assert owner.face_embedding is not None
        assert len(owner.face_embedding) == 30
