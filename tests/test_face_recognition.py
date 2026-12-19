import numpy as np

from face_recognition import FaceRecognizer, chi_square_distance, extract_features
from preprocessing import preprocess_face


def test_preprocess_face_returns_normalized_grayscale_image():
    face = np.full((80, 60, 3), 120, dtype=np.uint8)

    result = preprocess_face(face)

    assert result.shape == (128, 128)
    assert result.dtype == np.uint8


def test_identical_face_features_have_zero_distance():
    face = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
    features = extract_features(face)

    assert features.shape == (16 * 256,)
    assert chi_square_distance(features, features) == 0


def test_recognizer_round_trip_and_unknown_result(tmp_path):
    face = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
    features = extract_features(face)
    model_path = tmp_path / "face_model.pkl"
    recognizer = FaceRecognizer(
        samples=[{"name": "Alex", "features": features}],
        threshold=4.0,
    )
    recognizer.save(model_path)

    restored = FaceRecognizer.load(model_path)

    assert restored.predict(face)[0] == "Alex"
    assert FaceRecognizer().predict(face)[0] is None
