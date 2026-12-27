"""Annotated video and JSON/HTML reports."""
from __future__ import annotations

import html
import json
from dataclasses import asdict
from pathlib import Path

import cv2

from .analysis import group_centre
from .schema import Event, Frame
from .video import iter_frames, open_video

COLOURS = {"allied": (255, 160, 0), "enemy": (0, 0, 255), "unknown": (160, 160, 160)}
PLAYER_COLOUR = (0, 255, 255)


def write_video(source: Path, target: Path, frames: list[Frame], config: dict) -> None:
    capture, fps = open_video(source)
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise SystemExit(f"Could not write video: {target}")
    for (_, _, image), frame in zip(iter_frames(source), frames):
        for c in frame.characters:
            x1, y1, x2, y2 = (int(v) for v in c.bbox)
            colour = PLAYER_COLOUR if c.is_player else COLOURS[c.team]
            label = "YOU" if c.is_player else f"#{c.track_id}" if c.track_id is not None else "?"
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(image, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        centre = group_centre(frame, config["positioning"])
        if centre and frame.player:
            start = tuple(int(v) for v in frame.player.position)
            end = tuple(int(v) for v in centre)
            cv2.circle(image, end, 8, COLOURS["allied"], -1)
            cv2.line(image, start, end, PLAYER_COLOUR, 1)
        writer.write(image)
    writer.release()


def write_report(out_dir: Path, frames: list[Frame], events: list[Event], advice: list[dict]) -> None:
    total = len(frames) or 1
    people = [c for f in frames for c in f.characters]
    summary = {
        "frames": len(frames),
        "frames_with_player": round(sum(f.player is not None for f in frames) / total, 2),
        "mean_characters_per_frame": round(len(people) / total, 1),
        "unknown_team_share": round(sum(c.team == "unknown" for c in people) / (len(people) or 1), 2),
    }
    report = {"summary": summary, "events": [asdict(e) for e in events], "recommendations": advice}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = "".join(
        f"<tr><td>{a['engagement_start']:.1f} s</td><td>{html.escape(a['message'])}</td>"
        f"<td>{a.get('distance_body_lengths', '-')}</td><td>{a.get('confidence', '-')}</td></tr>"
        for a in advice
    ) or "<tr><td colspan=4>No engagement detected, so there is no recommendation.</td></tr>"
    stats = "".join(f"<li>{k.replace('_', ' ')}: {v}</li>" for k, v in summary.items())
    (out_dir / "report.html").write_text(
        f"""<!DOCTYPE html>
<meta charset="utf-8"><title>Battle report</title>
<style>body{{font-family:sans-serif;max-width:720px;margin:2em auto}}td,th{{border:1px solid #ccc;padding:6px}}table{{border-collapse:collapse}}</style>
<h1>Battle report</h1><ul>{stats}</ul>
<table><tr><th>Time</th><th>Recommendation</th><th>Distance</th><th>Confidence</th></tr>{rows}</table>
""",
        encoding="utf-8",
    )
