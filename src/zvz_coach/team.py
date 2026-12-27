"""Team classification from the colour of the health bar above each character.

This is a hypothesis to test on real footage, not a confirmed fact about the game UI.
"""
from __future__ import annotations

import cv2
import numpy as np

from .schema import Character


def _fraction_in_ranges(hsv: np.ndarray, ranges: list) -> float:
    if not ranges:
        return 0.0
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, np.array(low), np.array(high))
    return float(np.count_nonzero(mask)) / mask.size


def classify_team(image: np.ndarray, character: Character, config: dict) -> None:
    if character.is_player:
        return
    x1, y1, x2, _ = (int(v) for v in character.bbox)
    top = max(0, y1 - int(character.height * config["bar_region_height"]))
    strip = image[top:max(0, y1), max(0, x1):max(0, x2)]
    if strip.size == 0:
        return
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    scores = {team: _fraction_in_ranges(hsv, config[team]) for team in ("allied", "enemy")}
    team = max(scores, key=scores.get)
    if scores[team] < config["min_pixel_fraction"]:
        return
    character.team = team
    character.team_confidence = round(scores[team] / sum(scores.values()), 3)


def hsv_range(crop: np.ndarray) -> list:
    """HSV range covering the saturated pixels of a selected health bar.

    Note: red wraps around hue 0. If the range spans most of 0-179, split it in two.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    saturated = hsv[(hsv[:, 1] > 80) & (hsv[:, 2] > 80)]
    if len(saturated) == 0:
        raise SystemExit("No saturated pixels in that selection. Select only the coloured bar.")
    low = np.percentile(saturated, 5, axis=0).astype(int).tolist()
    high = np.percentile(saturated, 95, axis=0).astype(int).tolist()
    return [low, high]
