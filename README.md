# waste-monitor

Offline follow-up to my ITS thesis, *Rancang Bangun Sistem Integrasi Data
Sensor untuk Monitoring Real-Time pada Sistem Pengolahan Sampah*.

The original system combined a camera, load cells, ultrasonic sensors, and
a dashboard. This project rebuilds the vision side from the public
[EMOv2 paper](https://arxiv.org/html/2412.06674v1): instance segmentation
and tracking, fused with weight-change and fill-level events.

## Status

Scaffold only. No dataset, classes, trained model, or results yet.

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
- `reports/` measured results only
- `src/waste_monitor/` Python package
- `tests/` unit tests

See [the project brief](docs/project-brief.md).

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Credit and licence

EMOv2 is prior published work and will be credited in the implementation.
Checked 16 December 2026: the authors' repository
(github.com/zhangzjn/EMOv2) has no licence file, so its code is not copied
into this repository. The backbone will be reimplemented from the paper.
This repository does not yet contain EMOv2 code and has no licence chosen.
