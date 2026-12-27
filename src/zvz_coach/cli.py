"""Command line entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import yaml

from . import pipeline
from .evaluate import evaluate, read_ground_truth
from .player import PlayerTracker
from .schema import read_frames
from .team import hsv_range
from .video import frame_at, iter_frames


def select_box(image, title: str) -> list[float]:
    x, y, w, h = cv2.selectROI(title, image, showCrosshair=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("Nothing selected.")
    return [x, y, x + w, y + h]


def parse_box(text: str) -> list[float]:
    values = [float(v) for v in text.split(",")]
    if len(values) != 4 or values[2] <= values[0] or values[3] <= values[1]:
        raise argparse.ArgumentTypeError("expected x1,y1,x2,y2")
    return values


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="zvz-coach")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("probe", help="show what the model detects on sample frames")
    p.add_argument("video", type=Path)
    p.add_argument("--every", type=float, default=5.0, help="seconds between samples")
    p.add_argument("--out", type=Path, default=Path("outputs/probe"))

    p = commands.add_parser("extract", help="save frames for labelling")
    p.add_argument("video", type=Path)
    p.add_argument("--every", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=Path("data/frames"))

    p = commands.add_parser("calibrate", help="print the HSV range of a health bar")
    p.add_argument("video", type=Path)
    p.add_argument("--time", type=float, default=0.0)

    p = commands.add_parser("run", help="full pipeline")
    p.add_argument("video", type=Path)
    p.add_argument("--role", required=True)
    p.add_argument("--weapon")
    p.add_argument("--player-box", type=parse_box, help="x1,y1,x2,y2 on the first frame")
    p.add_argument("--out", type=Path)

    p = commands.add_parser("analyze", help="re-run analysis on saved frames")
    p.add_argument("frames", type=Path)
    p.add_argument("--role", required=True)

    p = commands.add_parser("evaluate", help="score frames.jsonl against MOT labels")
    p.add_argument("frames", type=Path)
    p.add_argument("labels", type=Path)

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        print(json.dumps(evaluate(read_frames(args.frames), read_ground_truth(args.labels)), indent=2))
        return
    if args.command == "calibrate":
        image = frame_at(args.video, args.time)
        x1, y1, x2, y2 = select_box(image, "Select a health bar, then press Enter")
        print(f"Add to team.allied or team.enemy: {hsv_range(image[y1:y2, x1:x2])}")
        return

    if args.command == "extract":
        save_every(args.video, args.every, args.out, lambda image: image)
        return

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.command == "analyze":
        advice = pipeline.analyze(read_frames(args.frames), args.frames.parent, args.role, config)
        print(json.dumps(advice, indent=2))
        return

    from .detection import YoloByteTracker

    if args.command == "probe":
        save_every(args.video, args.every, args.out, YoloByteTracker(config["detector"]).probe)
        return

    roles = config["recommendation"]["max_distance"]
    if args.role not in roles:  # fail before the slow part
        raise SystemExit(f"Unknown role '{args.role}'. Choose from: {', '.join(roles)}")
    box = args.player_box or select_box(frame_at(args.video, 0), "Select your character, then Enter")
    out = args.out or Path("outputs") / args.video.stem
    player = PlayerTracker(box, args.role, args.weapon)
    advice = pipeline.run(args.video, out, YoloByteTracker(config["detector"]), player, config)
    print(json.dumps(advice, indent=2) if advice else "No engagement detected.")
    print(f"Results in {out}")


def save_every(video: Path, every: float, out: Path, transform) -> None:
    out.mkdir(parents=True, exist_ok=True)
    due, count = 0.0, 0
    for index, timestamp, image in iter_frames(video):
        if timestamp >= due:
            cv2.imwrite(str(out / f"{video.stem}_{index:06d}.jpg"), transform(image))
            due += every
            count += 1
    print(f"Saved {count} frames to {out}")


if __name__ == "__main__":
    main()
