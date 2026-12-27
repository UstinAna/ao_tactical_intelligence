"""Positioning and engagement detection from tracked, team-labelled frames."""
from __future__ import annotations

import math
from statistics import median

from .schema import Character, Event, Frame


def body_length(frame: Frame) -> float | None:
    heights = [c.height for c in frame.characters]
    return median(heights) if heights else None


def group_centre(frame: Frame, config: dict) -> tuple[float, float] | None:
    """Centre of the densest cluster of allies, not counting the player."""
    unit = body_length(frame)
    allies = [c for c in frame.characters if c.team == "allied" and not c.is_player]
    if not unit or len(allies) < config["min_group_size"]:
        return None
    radius = config["group_radius"] * unit

    def neighbours(a: Character) -> list[Character]:
        return [b for b in allies if math.dist(a.position, b.position) <= radius]

    cluster = max((neighbours(a) for a in allies), key=len)
    if len(cluster) < config["min_group_size"]:
        return None
    xs, ys = zip(*(c.position for c in cluster))
    return sum(xs) / len(xs), sum(ys) / len(ys)


def player_distance(frame: Frame, config: dict) -> float | None:
    """Distance from the player to the allied group, in body lengths."""
    player, centre = frame.player, group_centre(frame, config)
    if player is None or centre is None:
        return None
    return math.dist(player.position, centre) / body_length(frame)


def in_contact(frame: Frame, config: dict) -> bool:
    unit = body_length(frame)
    centre = group_centre(frame, config["positioning"])
    if centre is None:
        return False
    limit = config["engagement"]["contact_distance"] * unit
    return any(
        c.team == "enemy" and math.dist(c.position, centre) <= limit for c in frame.characters
    )


def find_engagements(frames: list[Frame], config: dict) -> list[Event]:
    rules = config["engagement"]
    spans: list[list[float]] = []
    for frame in frames:
        if not in_contact(frame, config):
            continue
        if spans and frame.timestamp - spans[-1][1] <= rules["gap_s"]:
            spans[-1][1] = frame.timestamp
            spans[-1][2] += 1
        else:
            spans.append([frame.timestamp, frame.timestamp, 1])

    events = []
    for start, end, hits in spans:
        if end - start < rules["min_duration_s"]:
            continue
        total = sum(start <= f.timestamp <= end for f in frames)
        # Share of frames in contact. A heuristic score, not a calibrated probability.
        events.append(Event("engagement", round(start, 2), round(end, 2), round(hits / total, 2)))
    return events
