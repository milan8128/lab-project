"""Lightweight Local Binary Pattern face descriptor and nearest-sample matcher."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from preprocessing import preprocess_face


def extract_features(face: np.ndarray) -> np.ndarray:
    """Create a spatial LBP histogram descriptor from a face image."""
    gray = preprocess_face(face)
    center = gray[1:-1, 1:-1]
    neighbors = (
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2],
    )
    codes = np.zeros(center.shape, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        codes |= ((neighbor >= center).astype(np.uint8) << bit)

    features: list[np.ndarray] = []
    for row in np.array_split(codes, 4, axis=0):
        for cell in np.array_split(row, 4, axis=1):
            histogram = np.bincount(cell.ravel(), minlength=256).astype(np.float32)
            histogram /= max(float(histogram.sum()), 1.0)
            features.append(histogram)
    return np.concatenate(features)


def chi_square_distance(first: np.ndarray, second: np.ndarray) -> float:
    denominator = first + second + 1e-10
    return float(0.5 * np.sum(np.square(first - second) / denominator))


class FaceRecognizer:
    def __init__(
        self,
        samples: list[dict[str, Any]] | None = None,
        threshold: float = 4.0,
    ) -> None:
        self.samples = samples or []
        self.threshold = threshold

    @classmethod
    def load(cls, model_path: str | Path, threshold: float = 4.0) -> "FaceRecognizer":
        path = Path(model_path)
        if not path.exists():
            return cls(threshold=threshold)
        with path.open("rb") as model_file:
            data = pickle.load(model_file)
        if not isinstance(data, dict) or data.get("format_version") != 1:
            raise ValueError(f"Unsupported face model format: {path}")
        return cls(samples=data["samples"], threshold=threshold)

    def save(self, model_path: str | Path) -> None:
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as model_file:
            pickle.dump(
                {"format_version": 1, "samples": self.samples},
                model_file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    def predict(self, face: np.ndarray) -> tuple[str | None, float]:
        """Return (identity, distance); identity is None when no match is confident."""
        if not self.samples:
            return None, float("inf")

        features = extract_features(face)
        best_name: str | None = None
        best_distance = float("inf")
        for sample in self.samples:
            distance = chi_square_distance(features, sample["features"])
            if distance < best_distance:
                best_name = sample["name"]
                best_distance = distance
        if best_distance > self.threshold:
            return None, best_distance
        return best_name, best_distance
