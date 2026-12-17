"""Lightweight online IoU multi-object tracker bridging detections to EventFuser."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .events import TrackedObject
from .models.fpn_proto_seg import FrameDetections, box_iou


@dataclass
class TrackedDetection:
    """A single tracked instance detection in a video frame."""

    track_id: int
    class_id: int
    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]
    timestamp_s: float
    hits: int
    mask: torch.Tensor | None = None

    def to_tracked_object(self) -> TrackedObject:
        """Convert to the model-independent TrackedObject consumed by EventFuser."""
        return TrackedObject(
            track_id=self.track_id,
            label=self.label,
            confidence=float(self.confidence),
            timestamp_s=float(self.timestamp_s),
        )


@dataclass
class _TrackState:
    track_id: int
    class_id: int
    box_xyxy: torch.Tensor  # [4] CPU float tensor
    confidence: float
    hits: int = 1
    missed: int = 0


class IoUTracker:
    """Deterministic greedy-IoU tracker to prevent double-counting across frames."""

    def __init__(
        self,
        class_names: Sequence[str],
        *,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 5,
        min_hits: int = 1,
        same_class_only: bool = True,
    ) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in (0, 1]")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must not be negative")
        if min_hits < 1:
            raise ValueError("min_hits must be >= 1")

        self.class_names = tuple(class_names)
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.min_hits = min_hits
        self.same_class_only = same_class_only
        self._next_track_id = 1
        self._tracks: list[_TrackState] = []

    def reset(self) -> None:
        """Clear all active tracks and reset track IDs."""
        self._next_track_id = 1
        self._tracks.clear()

    def update(
        self, detections: FrameDetections, timestamp_s: float
    ) -> list[TrackedDetection]:
        """Match frame detections to active tracks and return confirmed active tracks."""
        det_boxes = detections.boxes_xyxy.detach().cpu().float()
        det_scores = detections.scores.detach().cpu().float()
        det_classes = detections.class_ids.detach().cpu().long()
        det_masks = detections.masks.detach().cpu()

        num_dets = det_boxes.shape[0]
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        emitted: list[TrackedDetection] = []

        if self._tracks and num_dets > 0:
            track_boxes = torch.stack([t.box_xyxy for t in self._tracks], dim=0)
            iou_matrix = box_iou(track_boxes, det_boxes)  # [T, D]

            # Build candidate pairs above threshold, sorted highest IoU first
            candidates: list[tuple[float, int, int]] = []
            for t_idx, track in enumerate(self._tracks):
                for d_idx in range(num_dets):
                    if self.same_class_only and int(det_classes[d_idx]) != track.class_id:
                        continue
                    iou_val = float(iou_matrix[t_idx, d_idx].item())
                    if iou_val >= self.iou_threshold:
                        candidates.append((iou_val, t_idx, d_idx))
            candidates.sort(key=lambda item: item[0], reverse=True)

            for _, t_idx, d_idx in candidates:
                if t_idx in matched_tracks or d_idx in matched_dets:
                    continue
                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)
                track = self._tracks[t_idx]
                track.box_xyxy = det_boxes[d_idx]
                track.class_id = int(det_classes[d_idx].item())
                track.confidence = float(det_scores[d_idx].item())
                track.hits += 1
                track.missed = 0
                if track.hits >= self.min_hits:
                    emitted.append(
                        self._make_detection(
                            track, timestamp_s, mask=det_masks[d_idx]
                        )
                    )

        # Age unmatched tracks and prune stale ones
        surviving: list[_TrackState] = []
        for t_idx, track in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                track.missed += 1
            if track.missed <= self.max_missed_frames:
                surviving.append(track)
        self._tracks = surviving

        # Create new tracks for unmatched detections
        for d_idx in range(num_dets):
            if d_idx in matched_dets:
                continue
            track = _TrackState(
                track_id=self._next_track_id,
                class_id=int(det_classes[d_idx].item()),
                box_xyxy=det_boxes[d_idx],
                confidence=float(det_scores[d_idx].item()),
                hits=1,
                missed=0,
            )
            self._next_track_id += 1
            self._tracks.append(track)
            if track.hits >= self.min_hits:
                emitted.append(
                    self._make_detection(track, timestamp_s, mask=det_masks[d_idx])
                )

        emitted.sort(key=lambda td: td.track_id)
        return emitted

    def _make_detection(
        self,
        track: _TrackState,
        timestamp_s: float,
        mask: torch.Tensor | None,
    ) -> TrackedDetection:
        label = (
            self.class_names[track.class_id]
            if 0 <= track.class_id < len(self.class_names)
            else f"class_{track.class_id}"
        )
        x1, y1, x2, y2 = (float(v) for v in track.box_xyxy.tolist())
        return TrackedDetection(
            track_id=track.track_id,
            class_id=track.class_id,
            label=label,
            confidence=track.confidence,
            box_xyxy=(x1, y1, x2, y2),
            timestamp_s=timestamp_s,
            hits=track.hits,
            mask=mask,
        )
