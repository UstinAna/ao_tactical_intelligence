# Architecture

Each step reads and writes the structures in `schema.py`, so any step can be replaced on its own.

| Module | Job |
|---|---|
| `video.py` | Read frames and timestamps |
| `detection.py` | YOLO detection and ByteTrack IDs |
| `player.py` | Follow your character from the box you selected |
| `team.py` | Allied / enemy / unknown from health bar colour |
| `analysis.py` | Allied group position, engagements |
| `recommend.py` | The distance rule |
| `report.py` | Annotated video, JSON and HTML |
| `evaluate.py` | Precision, recall, ID switches |
| `pipeline.py` | Connects the steps |

## Stage 1 rules

- **Group:** the densest cluster of visible allies, excluding you.
- **Engagement:** an enemy stays near the group centre for a minimum time.
- **Too far:** your median distance from the group just before the engagement exceeds your role's limit.
- **Not enough information:** no run-up in the clip, or you or the group were missing for too much of it.

## Open questions, to answer with real footage

1. How much does the pretrained detector pick up?
2. Can health bar colour separate allies from enemies? Party, guild and alliance may differ.
3. Are health bars inside, above or far above the detected box?
4. Does "contact near the group centre" miss fights on the edge of a large group?
5. Is the minimap needed for positioning beyond the screen?
