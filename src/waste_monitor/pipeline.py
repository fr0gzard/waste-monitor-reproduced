"""End-to-end offline vision + tracking + sensor-event fusion pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .events import EventFuser, SensorReading, WasteEvent
from .models.fpn_proto_seg import EMOv2InstanceSegmenter, FrameDetections
from .tracking import IoUTracker, TrackedDetection


@dataclass
class FrameResult:
    """Outputs produced for a single processed video frame."""

    timestamp_s: float
    detections: FrameDetections
    tracks: list[TrackedDetection]
    events: list[WasteEvent]


class WasteMonitorPipeline:
    """Runs EMOv2 instance segmentation -> IoU tracking -> sensor EventFuser."""

    def __init__(
        self,
        model: EMOv2InstanceSegmenter,
        tracker: IoUTracker,
        fuser: EventFuser,
        *,
        device: str | torch.device | None = None,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        max_detections: int = 100,
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.tracker = tracker
        self.fuser = fuser
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.mask_threshold = mask_threshold
        self.max_detections = max_detections

    @torch.no_grad()
    def process_frame(
        self,
        image: torch.Tensor,
        timestamp_s: float,
        readings: Sequence[SensorReading] = (),
        *,
        consumed_reading_indices: set[int] | None = None,
    ) -> FrameResult:
        """Process one frame tensor ([3, H, W] or [1, 3, H, W]) and fuse nearby readings."""
        if image.ndim == 3:
            batch = image.unsqueeze(0)
        elif image.ndim == 4 and image.shape[0] == 1:
            batch = image
        else:
            raise ValueError(f"Expected [3, H, W] or [1, 3, H, W], got {tuple(image.shape)}")

        batch = batch.to(self.device)
        detections = self.model.predict(
            batch,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
            mask_threshold=self.mask_threshold,
            max_detections=self.max_detections,
        )[0]
        tracks = self.tracker.update(detections, timestamp_s=timestamp_s)

        events: list[WasteEvent] = []
        used = consumed_reading_indices if consumed_reading_indices is not None else set()

        # Sort candidate (track, reading) pairs by temporal closeness so each
        # reading confirms at most one track and each track confirms at most once.
        pairs: list[tuple[float, TrackedDetection, int, SensorReading]] = []
        for track in tracks:
            for r_idx, reading in enumerate(readings):
                if r_idx in used:
                    continue
                gap = abs(reading.timestamp_s - track.timestamp_s)
                if gap <= self.fuser.max_time_gap_s:
                    pairs.append((gap, track, r_idx, reading))
        pairs.sort(key=lambda item: item[0])

        for _, track, r_idx, reading in pairs:
            if r_idx in used:
                continue
            event = self.fuser.confirm(track.to_tracked_object(), reading)
            if event is not None:
                used.add(r_idx)
                events.append(event)

        return FrameResult(
            timestamp_s=timestamp_s,
            detections=detections,
            tracks=tracks,
            events=events,
        )

    def run_sequence(
        self,
        frames: Sequence[tuple[torch.Tensor, float]],
        readings: Sequence[SensorReading],
    ) -> list[FrameResult]:
        """Process an ordered offline sequence of (image_tensor, timestamp_s) frames."""
        consumed: set[int] = set()
        results: list[FrameResult] = []
        for image, timestamp_s in frames:
            results.append(
                self.process_frame(
                    image,
                    timestamp_s,
                    readings=readings,
                    consumed_reading_indices=consumed,
                )
            )
        return results
