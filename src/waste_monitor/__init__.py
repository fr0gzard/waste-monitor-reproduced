"""waste-monitor package."""

from .data import (
    COCOInstanceDataset,
    InstanceAugmenter,
    InstanceSample,
    InstanceTarget,
    MosaicDataset,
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
    C3k2Block,
    EMOv2Backbone,
    EMOv2Classifier,
    EMOv2Config,
    EMOv2InstanceSegmenter,
    FrameDetections,
    PANetNeck,
    SegmentationOutput,
    emov2_5m_config,
    mask_nms,
)
from .pipeline import FrameResult, WasteMonitorPipeline
from .taco import SplitSummary, TACO_DEFAULT_CATEGORY_MAP, split_taco_coco
from .tracking import BoTSORTTracker, IoUTracker, KalmanBoxFilter, TrackedDetection

__all__ = [
    "BoTSORTTracker",
    "C3k2Block",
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
    "KalmanBoxFilter",
    "LatencyReport",
    "LossBreakdown",
    "MosaicDataset",
    "PANetNeck",
    "SegmentationOutput",
    "SensorReading",
    "SplitSummary",
    "TACO_DEFAULT_CATEGORY_MAP",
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
    "split_taco_coco",
    "validate_session_split",
]
