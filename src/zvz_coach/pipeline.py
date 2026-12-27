"""Connects the steps. The detector is passed in so it can be swapped or faked."""
from __future__ import annotations

from pathlib import Path

from . import analysis, recommend, report, team
from .player import PlayerTracker
from .schema import Frame, write_frames
from .video import iter_frames


def run(video: Path, out_dir: Path, detector, player: PlayerTracker, config: dict) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, timestamp, image in iter_frames(video):
        characters = detector.track(image)
        player.mark(characters)
        for character in characters:
            team.classify_team(image, character, config["team"])
        frames.append(Frame(index, round(timestamp, 3), characters))
    write_frames(out_dir / "frames.jsonl", frames)
    report.write_video(video, out_dir / "annotated.mp4", frames, config)
    return analyze(frames, out_dir, player.weapon.role, config)


def analyze(frames: list[Frame], out_dir: Path, role: str, config: dict) -> list[dict]:
    events = analysis.find_engagements(frames, config)
    advice = recommend.recommend(frames, events, role, config)
    report.write_report(out_dir, frames, events, advice)
    return advice
