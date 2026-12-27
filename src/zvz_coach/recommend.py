"""One rule: were you too far from your team when the engagement began?"""
from __future__ import annotations

from statistics import median

from .analysis import player_distance
from .schema import Event, Frame

MESSAGE = "You were too far from your team when the engagement began."


def recommend(frames: list[Frame], events: list[Event], role: str, config: dict) -> list[dict]:
    rules = config["recommendation"]
    if role not in rules["max_distance"]:
        raise SystemExit(f"Unknown role '{role}'. Choose from: {', '.join(rules['max_distance'])}")
    limit = rules["max_distance"][role]
    results = []
    for event in events:
        window = [f for f in frames if event.start - rules["lookback_s"] <= f.timestamp <= event.start]
        distances = [d for f in window if (d := player_distance(f, config["positioning"])) is not None]
        coverage = len(distances) / len(window) if window else 0.0
        result = {"engagement_start": event.start, "coverage": round(coverage, 2)}
        # A clip that opens mid-fight has no run-up to judge.
        short = event.start - frames[0].timestamp < rules["lookback_s"]
        if short or coverage < rules["min_coverage"]:
            result.update(
                status="insufficient_information",
                message="Not enough information about the run-up to this engagement.",
            )
        else:
            distance = median(distances)
            result.update(
                status="too_far" if distance > limit else "ok",
                message=MESSAGE if distance > limit else "You were with your team as the engagement began.",
                distance_body_lengths=round(distance, 1),
                limit_body_lengths=limit,
                confidence=round(coverage * event.confidence, 2),
            )
        results.append(result)
    return results
