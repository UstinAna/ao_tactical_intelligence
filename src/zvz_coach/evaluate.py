"""Detection precision/recall and ID switches against hand labels (MOT CSV)."""
from __future__ import annotations

import csv
from pathlib import Path

from .player import iou
from .schema import Frame


def read_ground_truth(path: Path) -> dict[int, list[tuple[int, list[float]]]]:
    """Rows of frame,id,left,top,width,height[,...]. Frames are 1-based, as in MOTChallenge."""
    truth: dict[int, list] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            frame, gid = int(row[0]), int(row[1])
            x, y, w, h = (float(v) for v in row[2:6])
            truth.setdefault(frame - 1, []).append((gid, [x, y, x + w, y + h]))
    return truth


def evaluate(frames: list[Frame], truth: dict, threshold: float = 0.5) -> dict:
    """Score only labelled frames, matching boxes greedily by overlap."""
    tp = fp = fn = switches = 0
    last_id: dict[int, int] = {}
    for frame in sorted(frames, key=lambda f: f.frame):
        if frame.frame not in truth:
            continue
        labels = truth[frame.frame]
        pairs = sorted(
            ((iou(box, c.bbox), i, j)
             for i, (_, box) in enumerate(labels)
             for j, c in enumerate(frame.characters)),
            reverse=True,
        )
        used_labels, used_boxes = set(), set()
        for overlap, i, j in pairs:
            if overlap < threshold or i in used_labels or j in used_boxes:
                continue
            used_labels.add(i)
            used_boxes.add(j)
            gid, track_id = labels[i][0], frame.characters[j].track_id
            if track_id is not None:
                if gid in last_id and last_id[gid] != track_id:
                    switches += 1
                last_id[gid] = track_id
        tp += len(used_labels)
        fn += len(labels) - len(used_labels)
        fp += len(frame.characters) - len(used_boxes)
    return {
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "id_switches": switches,
    }
