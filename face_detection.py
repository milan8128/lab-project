"""OpenCV Haar-cascade face detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from preprocessing import preprocess_image


class FaceDetector:
    def __init__(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load OpenCV face cascade: {cascade_path}")

    def detect(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return face rectangles as (x, y, width, height)."""
        gray = preprocess_image(image)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )
        return [tuple(map(int, face)) for face in faces]
