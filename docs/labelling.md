# Labelling and evaluation

Use any labelling tool that exports YOLO and MOT formats, such as CVAT.

## Detector training

```bash
zvz-coach extract data/raw/fight.mp4 --every 1
```

Label one class, `character`, on a few hundred varied frames: crowded, sparse, with spell effects, mounted.
Split by **clip**, not by frame, so near-identical frames do not end up in both training and validation.
Export in YOLO format with a `dataset.yaml`, then:

```bash
yolo detect train data=data/labels/dataset.yaml model=yolo11n.pt imgsz=1280 epochs=100
```

Copy `best.pt` to `models/`, and in `configs/default.yaml` set `weights` to it and `classes` to `[0]`.

## Tracking evaluation

Label a short continuous segment with persistent IDs on every frame and export as MOT:
`frame,id,left,top,width,height`, frames starting at 1.

```bash
zvz-coach evaluate outputs/fight/frames.jsonl data/labels/fight_gt.txt
```

Use clips that were not used for training. Only labelled frames are scored.

## Recommendation check

For each engagement in a test clip, note by hand when it started and whether you were too far.
Compare with `report.json`.
