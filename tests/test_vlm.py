"""Tests for Vision-Language Model (VLM) integration."""

from __future__ import annotations


from src.xautonomousdrone.types import DetectedObject, FaceDetection, VLMFeature, VLMResponse
from src.xautonomousdrone.vision.vlm import VLMAgent, VLMSession


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_frame(**overrides: object) -> dict:  # type: ignore[no-any-explicit]
    return {
        "width": 640,
        "height": 480,
        "faces": [],
        "blobs": [
            {"class_label": "person", "center_x": 0.5, "center_y": 0.4, "confidence": 0.85},
        ],
        **overrides,
    }


# ---------------------------------------------------------------------------
# VLMSession
# ---------------------------------------------------------------------------


class TestVLMSession:
    """Tests for the VLM session object."""

    def test_ready_by_default(self) -> None:
        session = VLMSession()
        assert session.is_ready is True

    def test_custom_model(self) -> None:
        session = VLMSession(model="llava-1.5")
        assert session.model == "llava-1.5"


# ---------------------------------------------------------------------------
# VLMAgent
# ---------------------------------------------------------------------------


class TestVLMAgentSceneDescription:
    """Tests for the VLM scene description capability."""

    def test_describe_with_faces(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(faces=[{"confidence": 0.9}])
        desc = agent.describe_scene(frame)
        assert "Detected" in desc
        assert "person" in desc

    def test_describe_with_blobs(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(faces=[])
        desc = agent.describe_scene(frame)
        assert "Detected" in desc

    def test_describe_empty_frame(self) -> None:
        agent = VLMAgent()
        desc = agent.describe_scene({})
        assert "Empty scene" in desc or "Detected" in desc


class TestVLMAgentVQA:
    """Tests for the VLM question-answering capability."""

    def test_answer_who(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(faces=[{"confidence": 0.9}])
        answer = agent.answer_question(frame, "Who is in the image?")
        assert "person" in answer.lower()

    def test_answer_how_many(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(faces=[{"confidence": 0.9}], blobs=[])
        answer = agent.answer_question(frame, "How many objects?")
        assert "1" in answer

    def test_answer_default_returns_description(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(faces=[])
        answer = agent.answer_question(frame, "What is this?")
        # Should return a description rather than a specific answer
        assert len(answer) > 0


class TestVLMAgentObjectDetection:
    """Tests for the VLM object detection capability."""

    def test_detect_returns_objects(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(faces=[])
        objects = agent.detect_objects(frame)
        assert len(objects) >= 1
        assert any(o["label"] == "person" for o in objects)

    def test_detect_faces_as_person(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(faces=[{"confidence": 0.8, "x1": 100, "y1": 50, "x2": 180, "y2": 130}])
        objects = agent.detect_objects(frame)
        assert any(o["label"] == "person" for o in objects)


class TestVLMAgentAnalyse:
    """Tests for the full VLM analyse() pipeline."""

    def test_analyse_returns_response(self) -> None:
        agent = VLMAgent()
        result = agent.analyse(_mock_frame(faces=[]))
        assert isinstance(result, VLMResponse)
        assert len(result.description) > 0

    def test_analyse_includes_detected_objects(self) -> None:
        agent = VLMAgent()
        result = agent.analyse(_mock_frame(faces=[]))
        assert len(result.detected_objects) >= 1

    def test_analyse_faces_have_embeddings(self) -> None:
        agent = VLMAgent()
        frame = _mock_frame(
            blobs=[{
                "class_label": "person",
                "center_x": 0.5,
                "center_y": 0.4,
                "confidence": 0.85,
                "width": 0.1,
                "height": 0.2,
            }],
        )
        result = agent.analyse(frame)
        # Should have at least one face detected from the person blob
        assert len(result.faces) >= 1
        for face in result.faces:
            assert isinstance(face, FaceDetection)
            assert face.bounding_box is not None
            assert face.confidence > 0

    def test_analyse_confidence_computed(self) -> None:
        agent = VLMAgent()
        result = agent.analyse(_mock_frame(faces=[]))
        assert isinstance(result.confidence, float)
        assert 0 <= result.confidence <= 1


class TestVLMFeatureConfig:
    """Tests for VLMFeature configuration."""

    def test_all_features_enabled_by_default(self) -> None:
        feat = VLMFeature()
        assert feat.face_detection is True
        assert feat.scene_description is True
        assert feat.object_detection is True
        assert feat.embedding_extraction is True

    def test_can_disable_face_detection(self) -> None:
        feat = VLMFeature(face_detection=False)
        assert feat.face_detection is False


# ---------------------------------------------------------------------------
# VLMResponse / DetectedObject dataclasses
# ---------------------------------------------------------------------------


class TestVLMTypes:
    """Tests for VLM output types."""

    def test_vlm_response_creation(self) -> None:
        resp = VLMResponse(description="test scene", confidence=0.9)
        assert resp.description == "test scene"
        assert resp.confidence == 0.9
        assert resp.detected_objects == []
        assert resp.faces == []

    def test_detected_object_creation(self) -> None:
        obj = DetectedObject(label="car", centre_x=0.2, centre_y=0.6, confidence=0.75)
        assert obj.label == "car"
        assert obj.centre_x == 0.2

    def test_face_detection_creation(self) -> None:
        fd = FaceDetection(
            bounding_box=(10, 20, 30, 40),
            landmark_5p=[(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)],
            confidence=0.9,
        )
        assert fd.bounding_box == (10, 20, 30, 40)
        assert len(fd.landmark_5p) == 5
