"""Reading video files with OpenCV."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def open_video(path: str | Path) -> tuple[cv2.VideoCapture, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    return capture, capture.get(cv2.CAP_PROP_FPS) or 30.0


def iter_frames(path: str | Path) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame index, timestamp in seconds, image). Assumes a constant frame rate."""
    capture, fps = open_video(path)
    index = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                return
            yield index, index / fps, image
            index += 1
    finally:
        capture.release()


def frame_at(path: str | Path, seconds: float) -> np.ndarray:
    for _, timestamp, image in iter_frames(path):
        if timestamp >= seconds:
            return image
    raise SystemExit(f"The video is shorter than {seconds} s")
