# waste-monitor

Offline follow-up to my ITS thesis, *Rancang Bangun Sistem Integrasi Data
Sensor untuk Monitoring Real-Time pada Sistem Pengolahan Sampah*.

The original system combined a camera, load cells, ultrasonic sensors, and
a dashboard. This project rebuilds the vision side from the public
[EMOv2 paper](https://arxiv.org/html/2412.06674v1): instance segmentation
and tracking, fused with weight-change and fill-level events.

## Status

Core vision-and-fusion architecture is implemented from scratch (~5.47M params):
clean-room **EMOv2-5M** backbone (Spanning Expanded-Window Attention),
bidirectional **PANet (`C3k2`)** neck, YOLO26-style **dual one-to-one NMS-free**
prototype-mask instance segmentation head, **BoT-SORT-style Kalman tracker with
Temporal Smoothing**, sensor-event fusion pipeline, metrics, and CUDA-ready
COCO / YOLO-seg training loop. No real dataset, final classes, trained weights,
or benchmark results yet.

I no longer have access to the physical bin, so this follow-up is offline or
bench work. Sensor events will be recorded or clearly labelled as simulated.
Nothing here should be read as deployed or latency-tested on the original bin.

## Intended pipeline

```text
video -> EMOv2 instance segmentation -> tracking IDs --+
                                                        +-> event fusion -> event log / dashboard
weight change + fill level -----------------------------+
```

Vision answers what, where, and how many. A weight change confirms that an
item entered. Fill level describes the bin after the event. Tracking prevents
one object from being counted in every frame.

## Evaluation rules

- Compare against a lightweight baseline on the same split.
- Split by recording session or object instance, never random neighbouring
  frames.
- Report box and mask mAP, per-class failures, measured latency on the actual
  test device, and event accuracy after fusion.
- Keep simulated sensor data labelled as simulated in every result.

## Layout

- `configs/` experiment configuration
- `data/` dataset notes; raw data is not committed
- `docs/` project brief and decisions
- `models/` model notes; weights are not committed by default
- `notebooks/` Google Colab / Kaggle / Vast.ai GPU training notebooks (`train_taco_colab.ipynb`, `finetune_zerowaste.ipynb`)
- `reports/` measured results only
- `src/waste_monitor/` Python package
- `tests/` unit tests
- `web/` static portfolio site & interactive sensor-fusion dashboard

See [the project brief](docs/project-brief.md).

## Tests & training

```bash
# Unit tests
PYTHONPATH=src python3 -m unittest discover -s tests

# Prepare TACO COCO batch-disjoint splits (6 bin classes)
PYTHONPATH=src python3 -m waste_monitor.taco \
  --annotations data/taco/annotations.json --out-dir data/taco_splits

# Train on a COCO polygon dataset (e.g. TACO / Roboflow COCO-seg)
PYTHONPATH=src python3 -m waste_monitor.train \
  --format coco \
  --train-images data/taco --train-ann data/taco_splits/train.json \
  --val-images data/taco --val-ann data/taco_splits/val.json \
  --image-size 416 --epochs 60 --batch-size 8

# Export trained checkpoint to ONNX
PYTHONPATH=src python3 -m waste_monitor.export_onnx \
  --checkpoint models/taco_emov2_5m/best.pt --out models/emov2_5m.onnx --image-size 416

# Train on a YOLO-seg polygon dataset
PYTHONPATH=src python3 -m waste_monitor.train \
  --format yolo \
  --train-images data/train/images --train-labels data/train/labels \
  --val-images data/val/images --val-labels data/val/labels \
  --classes bottle,can,cup,box \
  --image-size 416 --epochs 50 --batch-size 8
```

## Credit and licence

EMOv2 is prior published work (Zhang et al., *EMOv2: Pushing 5M Vision Model
Frontier*, arXiv:2412.06674v1) and is credited in
`src/waste_monitor/models/emov2.py`. Checked 16 December 2026: the authors'
repository (github.com/zhangzjn/EMOv2) has no licence file, so its code is not
copied into this repository; the backbone is reimplemented from scratch from
the paper. This repository has no licence chosen yet.
