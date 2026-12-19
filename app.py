"""Flask dashboard and local webcam access-control demo."""

from __future__ import annotations

import logging
import os
import platform
import sqlite3
import time
from pathlib import Path
from threading import Lock
from typing import Iterator

import cv2
import numpy as np
from flask import Flask, Response, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import database
from face_detection import FaceDetector
from face_recognition import FaceRecognizer
from train_model import BASE_DIR, MODEL_PATH, train_model

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SMARTFACE_SECRET_KEY", "local-demo-change-me")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = BASE_DIR / "dataset" / "lfw"
app.config["ALLOWED_EXTENSIONS"] = {"jpg", "jpeg", "png"}
LOGGER = logging.getLogger(__name__)
DETECTOR = FaceDetector()
MODEL_LOCK = Lock()
LOG_COOLDOWN_SECONDS = 5

database.initialize_database()


def _load_recognizer() -> FaceRecognizer:
    threshold = float(os.environ.get("FACE_MATCH_THRESHOLD", "4.0"))
    return FaceRecognizer.load(MODEL_PATH, threshold=threshold)


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config[
        "ALLOWED_EXTENSIONS"
    ]


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    if platform.system() == "Windows":
        return cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(camera_index)


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/dashboard")
def dashboard() -> str:
    return render_template("dashboard.html", data=database.dashboard_data())


@app.get("/users")
def users() -> str:
    return render_template("users.html", users=database.list_users())


@app.post("/users")
def create_user() -> Response:
    name = request.form.get("name", "").strip()
    files = request.files.getlist("images")
    if not name or len(name) > 80:
        flash("Enter a name between 1 and 80 characters.", "error")
        return redirect(url_for("users"))
    valid_files = [file for file in files if file and file.filename and _allowed_file(file.filename)]
    if not valid_files:
        flash("Choose at least one JPG or PNG face image.", "error")
        return redirect(url_for("users"))

    try:
        user_id = database.add_user(name)
    except sqlite3.IntegrityError:
        flash("A user with that name already exists.", "error")
        return redirect(url_for("users"))

    user_dir = Path(app.config["UPLOAD_FOLDER"]) / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for index, file in enumerate(valid_files):
        safe_name = secure_filename(file.filename or "") or f"face-{index}.jpg"
        suffix = Path(safe_name).suffix.lower()
        destination = user_dir / f"{index:03d}_{safe_name}"
        if suffix not in {".jpg", ".jpeg", ".png"}:
            continue
        file.save(destination)
        saved += 1
    if not saved:
        database.delete_user(user_id)
        user_dir.rmdir()
        flash("No supported images were uploaded.", "error")
        return redirect(url_for("users"))

    flash(f"Added {name}. Train the model to enable recognition.", "success")
    return redirect(url_for("users"))


@app.post("/users/<int:user_id>/delete")
def remove_user(user_id: int) -> Response:
    user_dir = Path(app.config["UPLOAD_FOLDER"]) / f"user_{user_id}"
    if not database.delete_user(user_id):
        flash("User not found.", "error")
        return redirect(url_for("users"))
    if user_dir.exists():
        for path in user_dir.iterdir():
            if path.is_file():
                path.unlink()
        user_dir.rmdir()
    flash("User removed. Retrain the model to apply the change.", "success")
    return redirect(url_for("users"))


@app.post("/train")
def train() -> Response:
    try:
        with MODEL_LOCK:
            sample_count = train_model()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        LOGGER.exception("Face model training failed.")
        flash(f"Training failed: {error}", "error")
        return redirect(url_for("dashboard"))
    flash(f"Model trained using {sample_count} face images.", "success")
    return redirect(url_for("dashboard"))


def _video_frames(camera: cv2.VideoCapture) -> Iterator[bytes]:
    last_event: dict[str, float] = {}
    try:
        with MODEL_LOCK:
            recognizer = _load_recognizer()
        while True:
            success, frame = camera.read()
            if not success:
                LOGGER.error("The camera stopped returning video frames.")
                break
            for x, y, width, height in DETECTOR.detect(frame):
                face = frame[y : y + height, x : x + width]
                name, distance = recognizer.predict(face)
                decision = "GRANTED" if name else "DENIED"
                label = name if name else "Unknown"
                color = (40, 180, 90) if name else (40, 60, 220)
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                cv2.putText(
                    frame,
                    f"{label} | {decision}",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
                event_key = name or "Unknown"
                now = time.monotonic()
                if now - last_event.get(event_key, 0) >= LOG_COOLDOWN_SECONDS:
                    database.log_access(
                        name or "Unknown",
                        decision,
                        distance if np.isfinite(distance) else None,
                    )
                    last_event[event_key] = now

            encoded, buffer = cv2.imencode(".jpg", frame)
            if not encoded:
                raise RuntimeError("Could not encode a camera frame.")
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )
    finally:
        camera.release()


@app.get("/video_feed")
def video_feed() -> Response:
    camera_index = int(os.environ.get("CAMERA_INDEX", "0"))
    camera = _open_camera(camera_index)
    if not camera.isOpened():
        camera.release()
        return Response(
            f"Camera {camera_index} is unavailable. Check your camera and CAMERA_INDEX.",
            status=503,
            mimetype="text/plain",
        )
    return Response(
        _video_frames(camera),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
        threaded=True,
    )
