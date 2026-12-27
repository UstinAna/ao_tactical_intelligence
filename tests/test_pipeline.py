from pathlib import Path

import cv2
import numpy as np
import yaml

from zvz_coach import analysis, pipeline, recommend
from zvz_coach.evaluate import evaluate
from zvz_coach.player import PlayerTracker
from zvz_coach.schema import Character, Frame, read_frames, write_frames

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "configs/default.yaml").read_text())


def person(track_id, x, team, is_player=False):
    return Character(track_id, [x, 100, x + 20, 140], 0.9, team=team, is_player=is_player)


def scene(player_x, fps=10, seconds=6, fight_at=3.0):
    frames = []
    for i in range(fps * seconds):
        t = i / fps
        people = [person(1, player_x, "allied", True)]
        people += [person(n, 100 + 30 * n, "allied") for n in (2, 3, 4)]
        people.append(person(9, 300 if t >= fight_at else 2000, "enemy"))
        frames.append(Frame(i, t, people))
    return frames


def advice_for(frames):
    events = analysis.find_engagements(frames, CONFIG)
    return recommend.recommend(frames, events, "healer", CONFIG)


def test_far_player_is_flagged():
    [result] = advice_for(scene(player_x=600))
    assert result["status"] == "too_far"
    assert result["engagement_start"] == 3.0


def test_close_player_is_ok():
    [result] = advice_for(scene(player_x=190))
    assert result["status"] == "ok"


def test_clip_starting_mid_fight_is_not_judged():
    [result] = advice_for(scene(player_x=600, fight_at=0.0))
    assert result["status"] == "insufficient_information"


def test_missing_player_is_not_judged():
    frames = scene(player_x=600)
    for frame in frames:
        frame.characters = [c for c in frame.characters if not c.is_player]
    [result] = advice_for(frames)
    assert result["status"] == "insufficient_information"


def test_player_reacquired_after_id_change():
    player = PlayerTracker([100, 100, 120, 140], "healer")
    player.mark([person(1, 100, "unknown")])
    moved = [person(7, 110, "unknown")]
    player.mark(moved)
    assert moved[0].is_player and player.track_id == 7


def test_frames_round_trip_and_perfect_score(tmp_path):
    frames = scene(player_x=600)
    write_frames(tmp_path / "f.jsonl", frames)
    loaded = read_frames(tmp_path / "f.jsonl")
    assert loaded == frames
    truth = {f.frame: [(c.track_id, c.bbox) for c in f.characters] for f in frames}
    assert evaluate(loaded, truth) == {"precision": 1.0, "recall": 1.0, "id_switches": 0}


def test_end_to_end_with_fake_detector(tmp_path):
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(20):
        writer.write(np.zeros((360, 640, 3), np.uint8))
    writer.release()

    class FakeDetector:
        def track(self, image):
            return [person(1, 100, "unknown")]

    player = PlayerTracker([100, 100, 120, 140], "healer")
    advice = pipeline.run(video, tmp_path / "out", FakeDetector(), player, CONFIG)
    assert advice == []
    for name in ("annotated.mp4", "frames.jsonl", "report.json", "report.html"):
        assert (tmp_path / "out" / name).stat().st_size > 0
