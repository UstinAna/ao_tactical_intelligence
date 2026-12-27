"""The intermediate format shared by every pipeline step (see docs/data_format.md)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Weapon:
    name: str | None = None
    role: str | None = None
    source: str | None = None
    confidence: float = 0.0


@dataclass
class Character:
    track_id: int | None
    bbox: list[float]                 # x1, y1, x2, y2 in pixels
    confidence: float
    cls: str = "character"
    is_player: bool = False
    team: str = "unknown"             # allied | enemy | unknown
    team_confidence: float = 0.0
    weapon: Weapon = field(default_factory=Weapon)
    evidence_source: str = "tracking"

    @property
    def position(self) -> tuple[float, float]:
        """Bottom centre of the box, roughly where the character stands."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2, y2

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


@dataclass
class Frame:
    frame: int
    timestamp: float
    characters: list[Character] = field(default_factory=list)

    @property
    def player(self) -> Character | None:
        return next((c for c in self.characters if c.is_player), None)


@dataclass
class Event:
    type: str
    start: float
    end: float
    confidence: float
    evidence_source: str = "tracking"


def write_frames(path: Path, frames: list[Frame]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for frame in frames:
            f.write(json.dumps(asdict(frame)) + "\n")


def read_frames(path: Path) -> list[Frame]:
    frames = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            characters = [
                Character(**{**c, "weapon": Weapon(**c["weapon"])}) for c in data["characters"]
            ]
            frames.append(Frame(data["frame"], data["timestamp"], characters))
    return frames
