"""Follow the user's own character, starting from a box they selected."""
from __future__ import annotations

import math

from .schema import Character, Weapon


def iou(a: list[float], b: list[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


class PlayerTracker:
    """Matches by track ID; if the ID is lost, takes the nearest box to the last position."""

    def __init__(self, initial_box: list[float], role: str, weapon_name: str | None = None):
        self.box = initial_box
        self.track_id: int | None = None
        self.weapon = Weapon(name=weapon_name, role=role, source="user_input", confidence=1.0)

    def mark(self, characters: list[Character]) -> None:
        match = None
        if self.track_id is not None:
            match = next((c for c in characters if c.track_id == self.track_id), None)
        if match is None and characters:
            if self.track_id is None:
                best = max(characters, key=lambda c: iou(c.bbox, self.box))
                match = best if iou(best.bbox, self.box) > 0.3 else None
            else:
                x, y = (self.box[0] + self.box[2]) / 2, self.box[3]
                best = min(characters, key=lambda c: math.dist(c.position, (x, y)))
                limit = self.box[3] - self.box[1]  # one body length
                match = best if math.dist(best.position, (x, y)) <= limit else None
        if match is None:
            return
        self.track_id, self.box = match.track_id, match.bbox
        match.is_player = True
        match.team, match.team_confidence = "allied", 1.0
        match.weapon = self.weapon
