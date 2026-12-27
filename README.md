# zvz-coach

Gameplay intelligence for **Albion Online ZvZ**: video in, annotated video and one recommendation out.

> You were too far from your team when the engagement began.

**Status: Stage 1 skeleton.** The pipeline is wired up, but it has not been run on Albion footage.
The detector is an untrained baseline, team colours are not calibrated and all distance thresholds are guesses.
Until the first two are fixed, expect the report to say it does not have enough information.

## Pipeline

```
video -> detect + track -> select player -> classify team -> analyze -> recommend -> report
         (YOLO, ByteTrack)  (your click)    (health bar)     (distance)
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The first detection run downloads the model weights. A GPU helps but is not required for short clips.

## Usage

Run commands from the project root, where `configs/` is.

Put a 30-60 s clip in `data/raw/`.

**1. See what the pretrained model detects**

```bash
zvz-coach probe data/raw/fight.mp4
```

Writes sample frames with every detection and its label to `outputs/probe/`.

**2. Calibrate team colours**

```bash
zvz-coach calibrate data/raw/fight.mp4 --time 5
```

Drag a box around an allied health bar, press Enter, and copy the printed range into `configs/default.yaml`.
Repeat for an enemy health bar.

**3. Run the pipeline**

```bash
zvz-coach run data/raw/fight.mp4 --role healer
```

A window opens on the first frame: drag a box around your character. To skip the window, pass `--player-box x1,y1,x2,y2`.

Results go to `outputs/<clip name>/`: `annotated.mp4`, `frames.jsonl`, `report.json`, `report.html`.

**4. Re-run the analysis only** (after changing thresholds)

```bash
zvz-coach analyze outputs/fight/frames.jsonl --role healer
```

Team labels are saved in `frames.jsonl`, so changing colour ranges needs a full `run`.

**Labelling and evaluation:** see [docs/labelling.md](docs/labelling.md).

## Layout

```
configs/default.yaml   model, team colours, thresholds
docs/                  architecture, data format, roadmap, labelling
src/zvz_coach/         one module per pipeline step
tests/                 analysis tests (no model or video needed)
data/  models/         your footage, labels and weights (not committed)
outputs/               results
```

## Known limits

- Only characters on screen are visible, so "your team" means your visible team.
- Distance is measured in character heights on screen. Camera panning does not affect it, but the angled view distorts it somewhat.
- If your track is lost, it is re-acquired only when a detection appears close to where you last were.
- The player's `weapon` is entered by you; other players' weapons are not recognized.

## Licence note

Ultralytics YOLO is AGPL-3.0 unless you buy a commercial licence. Decide on this before distributing the app.
Only `detection.py` imports it.
