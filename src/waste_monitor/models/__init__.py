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
    C3k2Block,
    EMOv2InstanceSegmenter,
    FeaturePyramidNeck,
    FrameDetections,
    PANetNeck,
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
    "C3k2Block",
    "EMOv2Backbone",
    "EMOv2Classifier",
    "EMOv2Config",
    "EMOv2InstanceSegmenter",
    "FeaturePyramidNeck",
    "FrameDetections",
    "I2RMB",
    "PANetNeck",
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
