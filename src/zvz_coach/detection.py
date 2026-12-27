"""Detection and tracking. The only module that depends on Ultralytics.

To swap the detector or tracker, provide another object with the same `track` method.
"""
from __future__ import annotations

import numpy as np

from .schema import Character


class YoloByteTracker:
    def __init__(self, config: dict):
        from ultralytics import YOLO  # imported late: slow, and not needed for analysis

        self.model = YOLO(config["weights"])
        self.config = config

    def _options(self) -> dict:
        return {
            "conf": self.config["confidence"],
            "imgsz": self.config["image_size"],
            "verbose": False,
        }

    def track(self, image: np.ndarray) -> list[Character]:
        result = self.model.track(
            image,
            persist=True,
            tracker=self.config["tracker"],
            classes=self.config["classes"],
            **self._options(),
        )[0]
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [
            Character(track_id=track_id, bbox=[round(v, 1) for v in box], confidence=round(conf, 3))
            for track_id, box, conf in zip(ids, boxes.xyxy.tolist(), boxes.conf.tolist())
        ]

    def probe(self, image: np.ndarray) -> np.ndarray:
        """Image annotated with every class the model knows, for judging a baseline."""
        return self.model.predict(image, **self._options())[0].plot()
