"""Online multi-object trackers (IoUTracker and BoT-SORT-style Kalman + Temporal Smoothing)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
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


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = (
        float(state[0]),
        float(state[1]),
        max(1.0, float(state[2])),
        max(1.0, float(state[3])),
    )
    return np.array(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32
    )


class KalmanBoxFilter:
    """Constant-velocity 8-state Kalman filter over [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, initial_xyxy: np.ndarray) -> None:
        meas = _xyxy_to_cxcywh(initial_xyxy)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = meas

        # State transition matrix F (dt = 1 frame)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix H (observes cx, cy, w, h)
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0

        # Initial covariance, process noise Q, measurement noise R
        std_pos = np.array([meas[2] * 0.05, meas[3] * 0.05, meas[2] * 0.05, meas[3] * 0.05])
        std_vel = np.array([meas[2] * 0.1, meas[3] * 0.1, meas[2] * 0.05, meas[3] * 0.05])
        self.P = np.diag(np.concatenate([std_pos, std_vel]) ** 2)
        self.Q = np.diag([4.0, 4.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5])
        self.R = np.diag([9.0, 9.0, 9.0, 9.0])

    def predict(self) -> np.ndarray:
        """Advance state one step and return predicted xyxy box."""
        self.x = self.F @ self.x
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        return _cxcywh_to_xyxy(self.x[:4])

    def update(self, meas_xyxy: np.ndarray) -> np.ndarray:
        """Fuse a matched detection box and return updated xyxy box."""
        z = _xyxy_to_cxcywh(meas_xyxy)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T
        self.x = self.x + K @ y
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return _cxcywh_to_xyxy(self.x[:4])

    def current_xyxy(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.x[:4])


def _extract_appearance_hist(
    frame_image: torch.Tensor | None, box_xyxy: np.ndarray, bins: int = 8
) -> np.ndarray | None:
    """Lightweight normalized RGB histogram descriptor for BoT-SORT appearance cue."""
    if frame_image is None:
        return None
    img = frame_image.detach().cpu()
    if img.ndim == 4:
        img = img[0]
    _, H, W = img.shape
    x1 = max(0, min(W - 1, int(round(float(box_xyxy[0])))))
    y1 = max(0, min(H - 1, int(round(float(box_xyxy[1])))))
    x2 = max(x1 + 1, min(W, int(round(float(box_xyxy[2])))))
    y2 = max(y1 + 1, min(H, int(round(float(box_xyxy[3])))))
    crop = img[:, y1:y2, x1:x2].numpy()
    hists = []
    for c in range(min(3, crop.shape[0])):
        h, _ = np.histogram(crop[c], bins=bins, range=(0.0, 1.0))
        hists.append(h.astype(np.float32))
    feat = np.concatenate(hists, axis=0)
    norm = float(np.linalg.norm(feat))
    return feat / norm if norm > 1e-6 else None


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
        self,
        detections: FrameDetections,
        timestamp_s: float,
        frame_image: torch.Tensor | None = None,
    ) -> list[TrackedDetection]:
        """Match frame detections to active tracks and return confirmed active tracks."""
        del frame_image  # IoUTracker uses box geometry only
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
            iou_matrix = box_iou(track_boxes, det_boxes)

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

        surviving: list[_TrackState] = []
        for t_idx, track in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                track.missed += 1
            if track.missed <= self.max_missed_frames:
                surviving.append(track)
        self._tracks = surviving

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


@dataclass
class _BoTSORTTrack:
    track_id: int
    kf: KalmanBoxFilter
    smoothed_box: np.ndarray
    smoothed_conf: float
    class_history: deque[tuple[int, float]]
    appearance: np.ndarray | None = None
    hits: int = 1
    missed: int = 0

    def smoothed_class_id(self) -> int:
        """Confidence-weighted majority vote over recent frames to prevent flicker."""
        weights: dict[int, float] = {}
        for cls_id, conf in self.class_history:
            weights[cls_id] = weights.get(cls_id, 0.0) + conf
        return max(weights.items(), key=lambda kv: kv[1])[0]


class BoTSORTTracker:
    """BoT-SORT-style Kalman motion + two-stage association + Temporal Smoothing tracker.

    Designed for overlapping (*tumpang tindih*) waste streams:
    - Kalman filter predicts smooth object motion across brief occlusions.
    - Stage 1 matches high-confidence detections via fused IoU + lightweight
      appearance similarity (when ``frame_image`` is supplied).
    - Stage 2 matches lower-confidence detections to recover occluded tracks
      without spawning false-positive tracks.
    - Temporal Smoothing applies confidence-weighted class voting over a rolling
      window and EMA box/confidence smoothing to eliminate label flickering.
    """

    def __init__(
        self,
        class_names: Sequence[str],
        *,
        high_conf_threshold: float = 0.45,
        low_conf_threshold: float = 0.15,
        iou_threshold: float = 0.25,
        appearance_weight: float = 0.25,
        max_missed_frames: int = 10,
        min_hits: int = 1,
        smoothing_window: int = 5,
        box_ema_alpha: float = 0.6,
        conf_ema_alpha: float = 0.5,
    ) -> None:
        if not 0.0 <= low_conf_threshold <= high_conf_threshold <= 1.0:
            raise ValueError("Require 0 <= low_conf_threshold <= high_conf_threshold <= 1")
        if smoothing_window < 1:
            raise ValueError("smoothing_window must be >= 1")
        self.class_names = tuple(class_names)
        self.high_conf_threshold = high_conf_threshold
        self.low_conf_threshold = low_conf_threshold
        self.iou_threshold = iou_threshold
        self.appearance_weight = appearance_weight
        self.max_missed_frames = max_missed_frames
        self.min_hits = min_hits
        self.smoothing_window = smoothing_window
        self.box_ema_alpha = box_ema_alpha
        self.conf_ema_alpha = conf_ema_alpha
        self._next_track_id = 1
        self._tracks: list[_BoTSORTTrack] = []

    def reset(self) -> None:
        self._next_track_id = 1
        self._tracks.clear()

    def _match_subset(
        self,
        track_indices: Sequence[int],
        det_indices: Sequence[int],
        pred_boxes: torch.Tensor,
        det_boxes: torch.Tensor,
        det_appearances: list[np.ndarray | None],
        use_appearance: bool,
    ) -> list[tuple[int, int]]:
        if not track_indices or not det_indices:
            return []
        t_boxes = torch.stack([pred_boxes[i] for i in track_indices], dim=0)
        d_boxes = torch.stack([det_boxes[j] for j in det_indices], dim=0)
        iou_mat = box_iou(t_boxes, d_boxes)

        candidates: list[tuple[float, int, int]] = []
        for local_t, t_idx in enumerate(track_indices):
            track = self._tracks[t_idx]
            for local_d, d_idx in enumerate(det_indices):
                iou_val = float(iou_mat[local_t, local_d].item())
                if iou_val < self.iou_threshold:
                    continue
                score = iou_val
                if (
                    use_appearance
                    and track.appearance is not None
                    and det_appearances[d_idx] is not None
                ):
                    cos_sim = float(
                        np.clip(
                            np.dot(track.appearance, det_appearances[d_idx]), 0.0, 1.0
                        )
                    )
                    score = (
                        (1.0 - self.appearance_weight) * iou_val
                        + self.appearance_weight * cos_sim
                    )
                candidates.append((score, t_idx, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        used_t: set[int] = set()
        used_d: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, t_idx, d_idx in candidates:
            if t_idx in used_t or d_idx in used_d:
                continue
            used_t.add(t_idx)
            used_d.add(d_idx)
            matches.append((t_idx, d_idx))
        return matches

    def update(
        self,
        detections: FrameDetections,
        timestamp_s: float,
        frame_image: torch.Tensor | None = None,
    ) -> list[TrackedDetection]:
        det_boxes = detections.boxes_xyxy.detach().cpu().float()
        det_scores = detections.scores.detach().cpu().float()
        det_classes = detections.class_ids.detach().cpu().long()
        det_masks = detections.masks.detach().cpu()

        # Predict all active track positions forward one frame
        pred_boxes_list = [
            torch.from_numpy(track.kf.predict()) for track in self._tracks
        ]
        pred_boxes = (
            torch.stack(pred_boxes_list, dim=0)
            if pred_boxes_list
            else torch.zeros((0, 4), dtype=torch.float32)
        )

        num_dets = det_boxes.shape[0]
        high_dets = [
            i for i in range(num_dets) if float(det_scores[i]) >= self.high_conf_threshold
        ]
        low_dets = [
            i
            for i in range(num_dets)
            if self.low_conf_threshold <= float(det_scores[i]) < self.high_conf_threshold
        ]
        det_apps: list[np.ndarray | None] = [
            _extract_appearance_hist(frame_image, det_boxes[i].numpy())
            if i in high_dets
            else None
            for i in range(num_dets)
        ]

        # Stage 1: match high-confidence detections with IoU + appearance cue
        all_track_idxs = list(range(len(self._tracks)))
        matches_1 = self._match_subset(
            all_track_idxs, high_dets, pred_boxes, det_boxes, det_apps, use_appearance=True
        )
        matched_tracks = {t for t, _ in matches_1}
        matched_dets = {d for _, d in matches_1}

        # Stage 2: match remaining unmatched tracks to low-confidence detections (IoU only)
        rem_tracks = [i for i in all_track_idxs if i not in matched_tracks]
        matches_2 = self._match_subset(
            rem_tracks, low_dets, pred_boxes, det_boxes, det_apps, use_appearance=False
        )
        all_matches = matches_1 + matches_2
        matched_tracks.update(t for t, _ in matches_2)
        matched_dets.update(d for _, d in matches_2)

        emitted: list[TrackedDetection] = []
        for t_idx, d_idx in all_matches:
            track = self._tracks[t_idx]
            meas = det_boxes[d_idx].numpy()
            kf_box = track.kf.update(meas)
            track.smoothed_box = (
                self.box_ema_alpha * kf_box
                + (1.0 - self.box_ema_alpha) * track.smoothed_box
            )
            det_conf = float(det_scores[d_idx].item())
            track.smoothed_conf = (
                self.conf_ema_alpha * det_conf
                + (1.0 - self.conf_ema_alpha) * track.smoothed_conf
            )
            track.class_history.append((int(det_classes[d_idx].item()), det_conf))
            if det_apps[d_idx] is not None:
                if track.appearance is None:
                    track.appearance = det_apps[d_idx]
                else:
                    blended = 0.8 * track.appearance + 0.2 * det_apps[d_idx]
                    n = float(np.linalg.norm(blended))
                    track.appearance = blended / n if n > 1e-6 else track.appearance
            track.hits += 1
            track.missed = 0
            if track.hits >= self.min_hits:
                emitted.append(
                    self._make_detection(track, timestamp_s, mask=det_masks[d_idx])
                )

        # Age unmatched tracks and prune expired ones
        surviving: list[_BoTSORTTrack] = []
        for t_idx, track in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                track.missed += 1
            if track.missed <= self.max_missed_frames:
                surviving.append(track)
        self._tracks = surviving

        # Spawn new tracks only from unmatched high-confidence detections
        for d_idx in high_dets:
            if d_idx in matched_dets:
                continue
            box_np = det_boxes[d_idx].numpy()
            det_conf = float(det_scores[d_idx].item())
            hist: deque[tuple[int, float]] = deque(maxlen=self.smoothing_window)
            hist.append((int(det_classes[d_idx].item()), det_conf))
            track = _BoTSORTTrack(
                track_id=self._next_track_id,
                kf=KalmanBoxFilter(box_np),
                smoothed_box=box_np.copy(),
                smoothed_conf=det_conf,
                class_history=hist,
                appearance=det_apps[d_idx],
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
        track: _BoTSORTTrack,
        timestamp_s: float,
        mask: torch.Tensor | None,
    ) -> TrackedDetection:
        cls_id = track.smoothed_class_id()
        label = (
            self.class_names[cls_id]
            if 0 <= cls_id < len(self.class_names)
            else f"class_{cls_id}"
        )
        x1, y1, x2, y2 = (float(v) for v in track.smoothed_box.tolist())
        return TrackedDetection(
            track_id=track.track_id,
            class_id=cls_id,
            label=label,
            confidence=float(np.clip(track.smoothed_conf, 0.0, 1.0)),
            box_xyxy=(x1, y1, x2, y2),
            timestamp_s=timestamp_s,
            hits=track.hits,
            mask=mask,
        )
