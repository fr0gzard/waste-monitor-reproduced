"""Vision model components built around a clean-room EMOv2-5M backbone."""

from .emov2 import (
    EMOv2Backbone,
    EMOv2Classifier,
    EMOv2Config,
    I2RMB,
    SpanningExpandedWindowAttention,
    emov2_5m_config,
)
from .fpn_proto_seg import (
    AnchorFreeSegHead,
    EMOv2InstanceSegmenter,
    FeaturePyramidNeck,
    FrameDetections,
    ProtoMaskHead,
    SegmentationOutput,
    assemble_masks,
    box_iou,
    generalized_box_iou_diag,
    mask_nms,
    nms,
)

__all__ = [
    "AnchorFreeSegHead",
    "EMOv2Backbone",
    "EMOv2Classifier",
    "EMOv2Config",
    "EMOv2InstanceSegmenter",
    "FeaturePyramidNeck",
    "FrameDetections",
    "I2RMB",
    "ProtoMaskHead",
    "SegmentationOutput",
    "SpanningExpandedWindowAttention",
    "assemble_masks",
    "box_iou",
    "emov2_5m_config",
    "generalized_box_iou_diag",
    "mask_nms",
    "nms",
]
