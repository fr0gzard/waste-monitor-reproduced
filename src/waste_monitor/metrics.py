"""Evaluation metrics: box/mask mAP, per-class failures, latency, and event accuracy."""

from __future__ import annotations

from dataclasses import dataclass
import statistics
import time
from typing import Sequence

import numpy as np
import torch

from .data import InstanceTarget
from .events import SensorSource, WasteEvent
from .models.fpn_proto_seg import EMOv2InstanceSegmenter, FrameDetections, box_iou


@dataclass(frozen=True)
class ClassMetrics:
    """Per-class AP and IoU@0.50 failure counts."""

    class_name: str
    ap50: float
    ap50_95: float
    gt_count: int
    pred_count: int
    true_positives_50: int
    false_positives_50: int
    false_negatives_50: int


@dataclass(frozen=True)
class DetectionMetrics:
    """Dataset-level box and mask mAP plus per-class breakdown."""

    box_map50: float
    box_map50_95: float
    mask_map50: float
    mask_map50_95: float
    per_class_box: tuple[ClassMetrics, ...]
    per_class_mask: tuple[ClassMetrics, ...]


@dataclass(frozen=True)
class LatencyReport:
    """Measured inference latency on the actual test device."""

    device: str
    input_size_px: int
    warmup_runs: int
    timed_runs: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    fps: float


@dataclass(frozen=True)
class EventAccuracyReport:
    """Post-fusion waste-event accuracy with explicit sensor-source provenance."""

    sensor_source: SensorSource
    expected_count: int
    predicted_count: int
    matched_count: int
    label_matched_count: int
    precision: float
    recall: float
    f1: float
    label_accuracy: float


def mask_iou(masks1: torch.Tensor, masks2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between binary masks1 [N, H, W] and masks2 [M, H, W]."""
    m1 = (masks1 > 0.5).reshape(masks1.shape[0], -1).float()
    m2 = (masks2 > 0.5).reshape(masks2.shape[0], -1).float()
    inter = torch.matmul(m1, m2.t())
    area1 = m1.sum(dim=1, keepdim=True)
    area2 = m2.sum(dim=1, keepdim=True).t()
    union = area1 + area2 - inter
    return inter / union.clamp(min=1e-6)


def _compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Standard 101-point COCO interpolated Average Precision."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_points = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in recall_points:
        idxs = np.where(mrec >= r)[0]
        ap += float(mpre[idxs[0]]) if idxs.size > 0 else 0.0
    return ap / 101.0


def _evaluate_class_iou_matrix(
    *,
    class_id: int,
    class_name: str,
    predictions: Sequence[FrameDetections],
    targets: Sequence[InstanceTarget],
    mode: str,
    iou_thresholds: Sequence[float],
) -> ClassMetrics:
    # Precompute pairwise IoU ONCE per image (batched matmul instead of 1-by-1
    # recomputation inside the 10-threshold loop).
    total_gt = 0
    # Each prediction item: (score, img_idx, ious_vs_img_gts_np_or_None)
    preds: list[tuple[float, int, np.ndarray | None]] = []

    for img_idx, (pred, tgt) in enumerate(zip(predictions, targets)):
        gt_sel = tgt.labels == class_id
        num_gt = int(gt_sel.sum().item())
        total_gt += num_gt

        pred_sel = pred.class_ids.detach().cpu() == class_id
        scores = pred.scores.detach().cpu()[pred_sel]
        num_pred = int(scores.shape[0])
        if num_pred == 0:
            continue

        if num_gt == 0:
            for j in range(num_pred):
                preds.append((float(scores[j].item()), img_idx, None))
            continue

        if mode == "box":
            gt_items = tgt.boxes_xyxy[gt_sel].detach().cpu().float()
            pred_items = pred.boxes_xyxy.detach().cpu().float()[pred_sel]
            iou_mat = box_iou(pred_items, gt_items).numpy()
        else:
            gt_items = tgt.masks[gt_sel].detach().cpu()
            pred_items = pred.masks.detach().cpu()[pred_sel]
            iou_mat = mask_iou(pred_items, gt_items).numpy()

        for j in range(num_pred):
            preds.append((float(scores[j].item()), img_idx, iou_mat[j]))

    preds.sort(key=lambda x: x[0], reverse=True)
    pred_count = len(preds)

    if total_gt == 0:
        return ClassMetrics(
            class_name=class_name,
            ap50=0.0,
            ap50_95=0.0,
            gt_count=0,
            pred_count=pred_count,
            true_positives_50=0,
            false_positives_50=pred_count,
            false_negatives_50=0,
        )

    aps: list[float] = []
    tp50 = 0
    fp50 = 0
    for thr in iou_thresholds:
        matched_gt: dict[int, set[int]] = {}
        tps = np.zeros(pred_count, dtype=np.float64)
        fps = np.zeros(pred_count, dtype=np.float64)

        for p_idx, (_, img_idx, iou_row) in enumerate(preds):
            if iou_row is None:
                fps[p_idx] = 1.0
                continue
            best_gt = int(iou_row.argmax())
            best_iou = float(iou_row[best_gt])
            used = matched_gt.setdefault(img_idx, set())
            if best_iou >= thr and best_gt not in used:
                used.add(best_gt)
                tps[p_idx] = 1.0
            else:
                fps[p_idx] = 1.0

        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps.append(_compute_ap_from_pr(recalls, precisions))
        if abs(thr - 0.5) < 1e-6:
            tp50 = int(tps.sum())
            fp50 = int(fps.sum())

    return ClassMetrics(
        class_name=class_name,
        ap50=aps[0],
        ap50_95=float(sum(aps) / len(aps)),
        gt_count=total_gt,
        pred_count=pred_count,
        true_positives_50=tp50,
        false_positives_50=fp50,
        false_negatives_50=total_gt - tp50,
    )


def evaluate_predictions(
    predictions: Sequence[FrameDetections],
    targets: Sequence[InstanceTarget],
    class_names: Sequence[str],
) -> DetectionMetrics:
    """Compute box mAP, mask mAP, and per-class failure counts."""
    thresholds = tuple(round(0.5 + 0.05 * k, 2) for k in range(10))
    box_metrics = tuple(
        _evaluate_class_iou_matrix(
            class_id=i,
            class_name=name,
            predictions=predictions,
            targets=targets,
            mode="box",
            iou_thresholds=thresholds,
        )
        for i, name in enumerate(class_names)
    )
    mask_metrics = tuple(
        _evaluate_class_iou_matrix(
            class_id=i,
            class_name=name,
            predictions=predictions,
            targets=targets,
            mode="mask",
            iou_thresholds=thresholds,
        )
        for i, name in enumerate(class_names)
    )

    present_box = [m for m in box_metrics if m.gt_count > 0]
    present_mask = [m for m in mask_metrics if m.gt_count > 0]
    box_map50 = (
        sum(m.ap50 for m in present_box) / len(present_box) if present_box else 0.0
    )
    box_map50_95 = (
        sum(m.ap50_95 for m in present_box) / len(present_box) if present_box else 0.0
    )
    mask_map50 = (
        sum(m.ap50 for m in present_mask) / len(present_mask) if present_mask else 0.0
    )
    mask_map50_95 = (
        sum(m.ap50_95 for m in present_mask) / len(present_mask) if present_mask else 0.0
    )
    return DetectionMetrics(
        box_map50=box_map50,
        box_map50_95=box_map50_95,
        mask_map50=mask_map50,
        mask_map50_95=mask_map50_95,
        per_class_box=box_metrics,
        per_class_mask=mask_metrics,
    )


@torch.no_grad()
def measure_latency(
    model: EMOv2InstanceSegmenter,
    *,
    input_size_px: int = 416,
    device: str | torch.device | None = None,
    warmup: int = 3,
    runs: int = 10,
) -> LatencyReport:
    """Measure end-to-end single-frame inference latency on the actual device."""
    dev = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    model = model.to(dev)
    was_training = model.training
    model.eval()
    dummy = torch.randn(1, 3, input_size_px, input_size_px, device=dev)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    try:
        for _ in range(warmup):
            model.predict(dummy)
        _sync()

        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model.predict(dummy)
            _sync()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if was_training:
            model.train()

    times_sorted = sorted(times_ms)
    mean_ms = sum(times_sorted) / len(times_sorted)
    median_ms = statistics.median(times_sorted)
    p95_idx = min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))
    p95_ms = times_sorted[p95_idx]
    device_name = (
        torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    )
    return LatencyReport(
        device=device_name,
        input_size_px=input_size_px,
        warmup_runs=warmup,
        timed_runs=runs,
        mean_ms=mean_ms,
        median_ms=median_ms,
        p95_ms=p95_ms,
        fps=1000.0 / max(mean_ms, 1e-6),
    )


def evaluate_event_accuracy(
    predicted_events: Sequence[WasteEvent],
    expected_events: Sequence[tuple[float, str]],
    *,
    sensor_source: SensorSource,
    time_tolerance_s: float = 2.0,
) -> EventAccuracyReport:
    """Evaluate fused WasteEvents against expected (timestamp_s, label) ground truth."""
    used_expected: set[int] = set()
    matched = 0
    label_matched = 0

    for pred in predicted_events:
        best_idx = -1
        best_gap = float("inf")
        for idx, (exp_t, _) in enumerate(expected_events):
            if idx in used_expected:
                continue
            gap = abs(pred.timestamp_s - exp_t)
            if gap <= time_tolerance_s and gap < best_gap:
                best_gap = gap
                best_idx = idx
        if best_idx >= 0:
            used_expected.add(best_idx)
            matched += 1
            if pred.label == expected_events[best_idx][1]:
                label_matched += 1

    pred_n = len(predicted_events)
    exp_n = len(expected_events)
    precision = matched / pred_n if pred_n > 0 else 0.0
    recall = matched / exp_n if exp_n > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    label_acc = label_matched / matched if matched > 0 else 0.0
    return EventAccuracyReport(
        sensor_source=sensor_source,
        expected_count=exp_n,
        predicted_count=pred_n,
        matched_count=matched,
        label_matched_count=label_matched,
        precision=precision,
        recall=recall,
        f1=f1,
        label_accuracy=label_acc,
    )
