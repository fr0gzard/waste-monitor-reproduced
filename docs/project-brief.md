# Project brief

Status: direction confirmed 16 December 2026. Not built. Dataset and classes
are not chosen yet.

## Idea

Rebuild the vision side of the original smart-bin thesis using the public
EMOv2 paper. Use instance segmentation and tracking, then fuse the tracks
with load-cell weight changes and ultrasonic fill-level readings.

## Scope

- A few classes, chosen from objects that can be photographed repeatedly.
- Fixed camera position.
- EMOv2-2M or EMOv2-5M backbone with a segmentation head, 416 px first.
- A stock lightweight segmentation model or the existing YOLO approach as a
  baseline on the same split.
- Splits by recording session or object instance, never random neighbouring
  frames.
- Box and mask mAP, per-class failures, measured latency, and event accuracy
  after sensor fusion.
- One short demo with masks, track IDs, weight change, fill level, and an
  event log.

## Constraint

The physical bin is no longer accessible. The original thesis can be shown
through its renders, photos, architecture, and my role. EMOv2 is a separate
offline or bench follow-up using recorded or newly collected video. Simulated
sensor events must be labelled as simulated. Do not claim deployment or
latency results from the original bin.

## Risks

- Mask annotation time.
- Latency on the available test device.
- Camera field of view.
- Public EMOv2 code has no licence (checked 16 December 2026,
  github.com/zhangzjn/EMOv2: no licence file), so the backbone is
  reimplemented from the paper rather than copied.

## First step

Inventory what survives: old footage or photos, the old YOLO dataset and
labels, its classes, and any available bench hardware.
