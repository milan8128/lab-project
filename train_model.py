"""Train the local face matcher from dataset/lfw image folders."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import cv2

from database import get_user
from face_detection import FaceDetector
from face_recognition import FaceRecognizer, extract_features

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "lfw"
MODEL_PATH = BASE_DIR / "models" / "face_model.pkl"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
LOGGER = logging.getLogger(__name__)


def _label_for_image(image_path: Path) -> str:
    relative = image_path.relative_to(DATASET_DIR)
    if len(relative.parts) > 1:
        folder = relative.parts[0]
        match = re.fullmatch(r"user_(\d+)", folder)
        if match:
            user = get_user(int(match.group(1)))
            if user:
                return user["name"]
        return folder.replace("_", " ")
    return re.sub(r"_\d+$", "", image_path.stem).replace("_", " ")


def train_model(dataset_dir: Path = DATASET_DIR, model_path: Path = MODEL_PATH) -> int:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    detector = FaceDetector()
    samples: list[dict[str, object]] = []
    skipped = 0
    for image_path in sorted(dataset_dir.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            LOGGER.warning("Skipping unreadable image: %s", image_path)
            skipped += 1
            continue
        faces = detector.detect(image)
        if not faces:
            LOGGER.warning("No face found; skipping: %s", image_path)
            skipped += 1
            continue
        x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
        face = image[y : y + height, x : x + width]
        samples.append(
            {"name": _label_for_image(image_path), "features": extract_features(face)}
        )

    if not samples:
        raise ValueError(
            f"No usable faces found in {dataset_dir}. Add clear, labeled face images."
        )

    FaceRecognizer(samples=samples).save(model_path)
    LOGGER.info("Saved %d face samples; skipped %d images.", len(samples), skipped)
    return len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    count = train_model(args.dataset, args.model)
    print(f"Trained on {count} face images. Model saved to {args.model}")


if __name__ == "__main__":
    main()
