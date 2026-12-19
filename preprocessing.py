"""Image preprocessing for face detection and recognition."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Correct local lighting and reduce noise in a BGR or grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty.")

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    corrected = clahe.apply(gray)
    return cv2.bilateralFilter(corrected, d=5, sigmaColor=50, sigmaSpace=50)


def preprocess_face(face: np.ndarray, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Normalize a face crop to the size and contrast used by the recognizer."""
    if face is None or face.size == 0:
        raise ValueError("Face image must not be empty.")
    processed = preprocess_image(face)
    return cv2.resize(processed, size, interpolation=cv2.INTER_AREA)
