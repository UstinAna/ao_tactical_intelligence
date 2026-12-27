# Data format

`frames.jsonl` holds one frame per line:

```json
{
  "frame": 375,
  "timestamp": 12.5,
  "characters": [
    {
      "track_id": 4,
      "bbox": [120, 180, 165, 240],
      "confidence": 0.91,
      "cls": "character",
      "is_player": true,
      "team": "allied",
      "team_confidence": 1.0,
      "weapon": {"name": null, "role": "healer", "source": "user_input", "confidence": 1.0},
      "evidence_source": "tracking"
    }
  ]
}
```

`cls` stands for `class`, which is a reserved word in Python.

Events span time, so they live in `report.json` and not in each frame:

```json
{"type": "engagement", "start": 12.5, "end": 31.0, "confidence": 0.78, "evidence_source": "tracking"}
```

Confidence values for teams, events and recommendations are heuristic scores, not calibrated probabilities.

Roles: `tank`, `healer`, `ranged_dps`, `melee_dps`, `support`.
