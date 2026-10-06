"""Fetches the MediaPipe model files the first time they're needed."""
from __future__ import annotations

import urllib.request
from pathlib import Path

_BASE = "https://storage.googleapis.com/mediapipe-models"
URLS = {
    "gesture_recognizer.task":
        f"{_BASE}/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
    "face_landmarker.task":
        f"{_BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "selfie_segmenter_landscape.tflite":
        f"{_BASE}/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
    "selfie_segmenter.tflite":
        f"{_BASE}/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}


def ensure_model(models_dir: Path, name: str) -> Path:
    path = models_dir / name
    if path.is_file() and path.stat().st_size > 0:
        return path
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} (first run only)...")
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(URLS[name], part)
    part.replace(path)
    return path
