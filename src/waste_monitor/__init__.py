"""waste-monitor package."""

from .data import (
    COCOInstanceDataset,
    InstanceAugmenter,
    InstanceSample,
    InstanceTarget,
    YOLOInstanceDataset,
    collate_instance_batch,
    validate_session_split,
)
from .events import EventFuser, SensorReading, TrackedObject, WasteEvent
from .losses import InstanceSegmentationLoss, LossBreakdown
from .metrics import (
    ClassMetrics,
    DetectionMetrics,
    EventAccuracyReport,
    LatencyReport,
    evaluate_event_accuracy,
    evaluate_predictions,
    measure_latency,
)
from .models import (
    EMOv2Backbone,
    EMOv2Classifier,
    EMOv2Config,
    EMOv2InstanceSegmenter,
    FrameDetections,
    SegmentationOutput,
    emov2_5m_config,
    mask_nms,
)
from .pipeline import FrameResult, WasteMonitorPipeline
from .tracking import IoUTracker, TrackedDetection

__all__ = [
    "COCOInstanceDataset",
    "ClassMetrics",
    "DetectionMetrics",
    "EMOv2Backbone",
    "EMOv2Classifier",
    "EMOv2Config",
    "EMOv2InstanceSegmenter",
    "EventAccuracyReport",
    "EventFuser",
    "FrameDetections",
    "FrameResult",
    "InstanceAugmenter",
    "InstanceSample",
    "InstanceSegmentationLoss",
    "InstanceTarget",
    "IoUTracker",
    "LatencyReport",
    "LossBreakdown",
    "SegmentationOutput",
    "SensorReading",
    "TrackedDetection",
    "TrackedObject",
    "WasteEvent",
    "WasteMonitorPipeline",
    "YOLOInstanceDataset",
    "collate_instance_batch",
    "emov2_5m_config",
    "evaluate_event_accuracy",
    "evaluate_predictions",
    "mask_nms",
    "measure_latency",
    "validate_session_split",
]
