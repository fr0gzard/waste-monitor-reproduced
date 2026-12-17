"""Single-stage FPN + prototype-mask instance segmentation model on EMOv2-5M.

Architecture (YOLACT / YOLO-seg style, pure PyTorch without torchvision):
    image (416x416)
      -> EMOv2-5M backbone -> (C2, C3, C4, C5) at strides (4, 8, 16, 32)
      -> FeaturePyramidNeck -> (P2, P3, P4, P5) at fpn_channels (default 128)
      -> ProtoMaskHead(P2)  -> K=32 spatial mask prototypes at stride 4 (104x104)
      -> AnchorFreeSegHead(P3, P4, P5) -> per-grid class logits, LTRB boxes, K mask coeffs
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .emov2 import EMOv2Backbone, EMOv2Config, emov2_5m_config


def _make_norm(num_channels: int, max_groups: int = 16) -> nn.GroupNorm:
    """Create GroupNorm so shared FPN/head towers are scale- and batch-size-safe."""
    groups = min(max_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class DepthwiseSeparableConv(nn.Module):
    """Lightweight depthwise-separable 3x3 conv + GroupNorm + SiLU block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=kernel_size,
                padding=pad,
                groups=in_ch,
                bias=False,
            ),
            _make_norm(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            _make_norm(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeaturePyramidNeck(nn.Module):
    """Top-down Feature Pyramid Network projecting (C2, C3, C4, C5) -> (P2, P3, P4, P5)."""

    def __init__(
        self,
        in_channels: Sequence[int] = (48, 72, 160, 288),
        out_channels: int = 128,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.laterals = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, out_channels, kernel_size=1, bias=False),
                    _make_norm(out_channels),
                )
                for c in in_channels
            ]
        )
        self.refines = nn.ModuleList(
            [DepthwiseSeparableConv(out_channels, out_channels) for _ in in_channels]
        )

    def forward(
        self, features: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        laterals = [lat(f) for lat, f in zip(self.laterals, features)]
        # Top-down fusion from C5 -> C2
        for i in range(len(laterals) - 1, 0, -1):
            up = F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )
            laterals[i - 1] = laterals[i - 1] + up
        outputs = tuple(ref(lat) for ref, lat in zip(self.refines, laterals))
        return outputs  # type: ignore[return-value]


class ProtoMaskHead(nn.Module):
    """Produces K spatial mask prototypes from high-resolution P2 (stride 4)."""

    def __init__(self, in_channels: int = 128, num_protos: int = 32) -> None:
        super().__init__()
        self.num_protos = num_protos
        self.net = nn.Sequential(
            DepthwiseSeparableConv(in_channels, in_channels),
            DepthwiseSeparableConv(in_channels, in_channels),
            nn.Conv2d(in_channels, num_protos, kernel_size=1),
        )

    def forward(self, p2: torch.Tensor) -> torch.Tensor:
        return self.net(p2)


class AnchorFreeSegHead(nn.Module):
    """Decoupled anchor-free detection + mask coefficient head shared across P3..P5."""

    def __init__(
        self,
        in_channels: int = 128,
        num_classes: int = 4,
        num_protos: int = 32,
        num_levels: int = 3,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_protos = num_protos
        self.num_levels = num_levels

        self.cls_tower = nn.Sequential(
            DepthwiseSeparableConv(in_channels, in_channels),
            DepthwiseSeparableConv(in_channels, in_channels),
        )
        self.reg_tower = nn.Sequential(
            DepthwiseSeparableConv(in_channels, in_channels),
            DepthwiseSeparableConv(in_channels, in_channels),
        )
        self.mask_tower = nn.Sequential(
            DepthwiseSeparableConv(in_channels, in_channels),
            DepthwiseSeparableConv(in_channels, in_channels),
        )

        self.cls_pred = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.box_pred = nn.Conv2d(in_channels, 4, kernel_size=1)
        self.coeff_pred = nn.Conv2d(in_channels, num_protos, kernel_size=1)

        # Learnable per-level scale for LTRB box distances
        self.level_scales = nn.Parameter(torch.ones(num_levels))

        # Focal-loss stability: initialize foreground bias low
        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_init)
        nn.init.normal_(self.cls_pred.weight, std=0.01)
        nn.init.normal_(self.box_pred.weight, std=0.01)
        nn.init.constant_(self.box_pred.bias, 1.0)
        nn.init.normal_(self.coeff_pred.weight, std=0.01)
        nn.init.zeros_(self.coeff_pred.bias)

    def forward(
        self,
        pyramid_features: Sequence[torch.Tensor],
        strides: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        all_cls: list[torch.Tensor] = []
        all_boxes: list[torch.Tensor] = []
        all_coeffs: list[torch.Tensor] = []
        all_centers: list[torch.Tensor] = []
        all_strides: list[torch.Tensor] = []

        for lvl, (feat, stride) in enumerate(zip(pyramid_features, strides)):
            B, _, H, W = feat.shape
            cls_map = self.cls_pred(self.cls_tower(feat))
            box_raw = self.box_pred(self.reg_tower(feat))
            coeff_map = torch.tanh(self.coeff_pred(self.mask_tower(feat)))

            # Grid centers in image pixel coordinates
            ys = (torch.arange(H, device=feat.device, dtype=feat.dtype) + 0.5) * stride
            xs = (torch.arange(W, device=feat.device, dtype=feat.dtype) + 0.5) * stride
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            centers = torch.stack((gx, gy), dim=-1).reshape(-1, 2)  # [H*W, 2]
            stride_vec = torch.full(
                (H * W,), float(stride), device=feat.device, dtype=feat.dtype
            )

            # Decode positive (l, t, r, b) distances relative to each grid center
            ltrb = (
                F.softplus(box_raw * self.level_scales[lvl])
                .permute(0, 2, 3, 1)
                .reshape(B, H * W, 4)
                * stride
            )
            cx = centers[None, :, 0]
            cy = centers[None, :, 1]
            boxes = torch.stack(
                (
                    cx - ltrb[..., 0],
                    cy - ltrb[..., 1],
                    cx + ltrb[..., 2],
                    cy + ltrb[..., 3],
                ),
                dim=-1,
            )

            all_cls.append(cls_map.permute(0, 2, 3, 1).reshape(B, H * W, self.num_classes))
            all_boxes.append(boxes)
            all_coeffs.append(
                coeff_map.permute(0, 2, 3, 1).reshape(B, H * W, self.num_protos)
            )
            all_centers.append(centers)
            all_strides.append(stride_vec)

        return (
            torch.cat(all_cls, dim=1),
            torch.cat(all_boxes, dim=1),
            torch.cat(all_coeffs, dim=1),
            torch.cat(all_centers, dim=0),
            torch.cat(all_strides, dim=0),
        )


@dataclass
class SegmentationOutput:
    """Raw training/inference tensors returned by EMOv2InstanceSegmenter.forward."""

    cls_logits: torch.Tensor  # [B, N, num_classes]
    boxes_xyxy: torch.Tensor  # [B, N, 4] in image coordinates
    mask_coeffs: torch.Tensor  # [B, N, K]
    prototypes: torch.Tensor  # [B, K, H/4, W/4]
    grid_centers: torch.Tensor  # [N, 2]
    grid_strides: torch.Tensor  # [N]
    image_size: tuple[int, int]  # (H, W)


@dataclass
class FrameDetections:
    """Post-processed per-image instance segmentation detections."""

    boxes_xyxy: torch.Tensor  # [M, 4] float
    scores: torch.Tensor  # [M] float
    class_ids: torch.Tensor  # [M] long
    masks: torch.Tensor  # [M, H, W] bool
    mask_probs: torch.Tensor  # [M, H, W] float in [0, 1]


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    return (boxes[..., 2] - boxes[..., 0]).clamp(min=0.0) * (
        boxes[..., 3] - boxes[..., 1]
    ).clamp(min=0.0)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between boxes1 [N, 4] and boxes2 [M, 4] in xyxy format."""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def generalized_box_iou_diag(
    pred_boxes: torch.Tensor, target_boxes: torch.Tensor
) -> torch.Tensor:
    """Elementwise GIoU between matched pairs [N, 4] and [N, 4]."""
    lt = torch.maximum(pred_boxes[:, :2], target_boxes[:, :2])
    rb = torch.minimum(pred_boxes[:, 2:], target_boxes[:, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, 0] * wh[:, 1]

    area_p = box_area(pred_boxes)
    area_t = box_area(target_boxes)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union

    c_lt = torch.minimum(pred_boxes[:, :2], target_boxes[:, :2])
    c_rb = torch.maximum(pred_boxes[:, 2:], target_boxes[:, 2:])
    c_wh = (c_rb - c_lt).clamp(min=0.0)
    c_area = (c_wh[:, 0] * c_wh[:, 1]).clamp(min=1e-6)

    return iou - (c_area - union) / c_area


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Pure-PyTorch greedy Non-Maximum Suppression returning kept indices."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def mask_nms(
    masks: torch.Tensor,
    scores: torch.Tensor,
    class_ids: torch.Tensor,
    iou_threshold: float,
) -> torch.Tensor:
    """Class-aware greedy Mask-NMS over binary masks [M, H, W].

    Unlike box NMS, Mask-NMS compares pixel-level mask overlap so rotated,
    overlapping (tumpang tindih) objects keep separate instances while duplicate
    masks covering the same object are suppressed.
    """
    M = masks.shape[0]
    if M == 0:
        return torch.empty((0,), dtype=torch.long, device=masks.device)

    flat = masks.reshape(M, -1).float()
    areas = flat.sum(dim=1)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        inter = torch.matmul(flat[rest], flat[i])
        union = (areas[rest] + areas[i] - inter).clamp(min=1e-6)
        ious = inter / union
        same_class = class_ids[rest] == class_ids[i]
        suppress = same_class & (ious > iou_threshold)
        order = rest[~suppress]
    return torch.tensor(keep, dtype=torch.long, device=masks.device)


def crop_masks_to_boxes(
    masks: torch.Tensor, boxes_xyxy: torch.Tensor
) -> torch.Tensor:
    """Zero out mask values strictly outside each detection's bounding box.

    Args:
        masks: [M, H, W]
        boxes_xyxy: [M, 4] in the same coordinate grid as ``masks``.
    """
    if masks.shape[0] == 0:
        return masks
    M, H, W = masks.shape
    ys = torch.arange(H, device=masks.device, dtype=boxes_xyxy.dtype).view(1, H, 1) + 0.5
    xs = torch.arange(W, device=masks.device, dtype=boxes_xyxy.dtype).view(1, 1, W) + 0.5
    x1 = boxes_xyxy[:, 0].view(M, 1, 1)
    y1 = boxes_xyxy[:, 1].view(M, 1, 1)
    x2 = boxes_xyxy[:, 2].view(M, 1, 1)
    y2 = boxes_xyxy[:, 3].view(M, 1, 1)
    inside = (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)
    return masks * inside.to(masks.dtype)


def assemble_masks(
    prototypes: torch.Tensor,
    mask_coeffs: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Assemble full-resolution instance mask probabilities from prototypes.

    Args:
        prototypes: [K, Hp, Wp] for a single image.
        mask_coeffs: [M, K] coefficients for M detections.
        boxes_xyxy: [M, 4] boxes in full image pixel coordinates.
        image_size: (H, W) output spatial size.

    Returns:
        mask_probs: [M, H, W] in [0, 1], cropped to each predicted box.
    """
    H, W = image_size
    if mask_coeffs.shape[0] == 0:
        return torch.empty((0, H, W), dtype=prototypes.dtype, device=prototypes.device)
    K, Hp, Wp = prototypes.shape
    # Linear combination of spatial prototypes: [M, K] @ [K, Hp*Wp] -> [M, Hp, Wp]
    raw_logits = torch.matmul(mask_coeffs, prototypes.reshape(K, Hp * Wp)).reshape(
        -1, Hp, Wp
    )
    probs_low = torch.sigmoid(raw_logits)
    probs_full = F.interpolate(
        probs_low.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
    ).squeeze(1)
    return crop_masks_to_boxes(probs_full, boxes_xyxy)


class EMOv2InstanceSegmenter(nn.Module):
    """End-to-end single-stage instance segmentation network on EMOv2-5M."""

    def __init__(
        self,
        num_classes: int,
        *,
        backbone_config: EMOv2Config | None = None,
        fpn_channels: int = 128,
        num_protos: int = 32,
        class_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_classes = num_classes
        self.class_names = (
            tuple(class_names)
            if class_names is not None
            else tuple(f"class_{i}" for i in range(num_classes))
        )
        if len(self.class_names) != num_classes:
            raise ValueError("len(class_names) must match num_classes")

        self.backbone = EMOv2Backbone(config=backbone_config or emov2_5m_config())
        self.neck = FeaturePyramidNeck(
            in_channels=self.backbone.out_channels, out_channels=fpn_channels
        )
        self.proto_head = ProtoMaskHead(in_channels=fpn_channels, num_protos=num_protos)
        self.seg_head = AnchorFreeSegHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            num_protos=num_protos,
            num_levels=3,
        )
        self.det_strides: tuple[int, int, int] = (8, 16, 32)
        self.proto_stride: int = 4

    def forward(self, images: torch.Tensor) -> SegmentationOutput:
        H, W = int(images.shape[-2]), int(images.shape[-1])
        c2, c3, c4, c5 = self.backbone(images)
        p2, p3, p4, p5 = self.neck((c2, c3, c4, c5))
        prototypes = self.proto_head(p2)
        cls_logits, boxes_xyxy, mask_coeffs, grid_centers, grid_strides = self.seg_head(
            (p3, p4, p5), self.det_strides
        )
        # Clamp predicted boxes to image bounds
        boxes_xyxy = torch.stack(
            (
                boxes_xyxy[..., 0].clamp(0.0, float(W)),
                boxes_xyxy[..., 1].clamp(0.0, float(H)),
                boxes_xyxy[..., 2].clamp(0.0, float(W)),
                boxes_xyxy[..., 3].clamp(0.0, float(H)),
            ),
            dim=-1,
        )
        return SegmentationOutput(
            cls_logits=cls_logits,
            boxes_xyxy=boxes_xyxy,
            mask_coeffs=mask_coeffs,
            prototypes=prototypes,
            grid_centers=grid_centers,
            grid_strides=grid_strides,
            image_size=(H, W),
        )

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        *,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        mask_nms_threshold: float | None = 0.5,
        max_detections: int = 100,
    ) -> list[FrameDetections]:
        """Run inference and decode boxes + binary instance masks per image."""
        was_training = self.training
        self.eval()
        try:
            out = self.forward(images)
            H, W = out.image_size
            B = images.shape[0]
            probs = torch.sigmoid(out.cls_logits)  # [B, N, C]
            results: list[FrameDetections] = []

            for b in range(B):
                scores_b, class_ids_b = probs[b].max(dim=-1)
                keep_conf = scores_b >= conf_threshold
                boxes_b = out.boxes_xyxy[b][keep_conf]
                scores_b = scores_b[keep_conf]
                class_ids_b = class_ids_b[keep_conf]
                coeffs_b = out.mask_coeffs[b][keep_conf]

                # Filter degenerate boxes
                valid_box = (boxes_b[:, 2] > boxes_b[:, 0] + 1.0) & (
                    boxes_b[:, 3] > boxes_b[:, 1] + 1.0
                )
                boxes_b = boxes_b[valid_box]
                scores_b = scores_b[valid_box]
                class_ids_b = class_ids_b[valid_box]
                coeffs_b = coeffs_b[valid_box]

                if boxes_b.shape[0] > 0:
                    # Cap pre-NMS candidates for fast CPU/edge inference
                    pre_nms_limit = max(max_detections * 4, 400)
                    if scores_b.shape[0] > pre_nms_limit:
                        top_idx = scores_b.topk(pre_nms_limit).indices
                        boxes_b = boxes_b[top_idx]
                        scores_b = scores_b[top_idx]
                        class_ids_b = class_ids_b[top_idx]
                        coeffs_b = coeffs_b[top_idx]

                    # Class-aware Box-NMS via coordinate offset trick
                    max_coord = float(max(H, W) + 1)
                    offsets = class_ids_b.to(boxes_b.dtype).unsqueeze(1) * max_coord
                    keep_nms = nms(boxes_b + offsets, scores_b, nms_threshold)
                    keep_nms = keep_nms[:max_detections]

                    boxes_b = boxes_b[keep_nms]
                    scores_b = scores_b[keep_nms]
                    class_ids_b = class_ids_b[keep_nms]
                    coeffs_b = coeffs_b[keep_nms]

                mask_probs = assemble_masks(
                    out.prototypes[b], coeffs_b, boxes_b, (H, W)
                )
                masks_bin = mask_probs >= mask_threshold

                if mask_nms_threshold is not None and masks_bin.shape[0] > 1:
                    keep_m = mask_nms(
                        masks_bin, scores_b, class_ids_b, mask_nms_threshold
                    )
                    boxes_b = boxes_b[keep_m]
                    scores_b = scores_b[keep_m]
                    class_ids_b = class_ids_b[keep_m]
                    masks_bin = masks_bin[keep_m]
                    mask_probs = mask_probs[keep_m]

                results.append(
                    FrameDetections(
                        boxes_xyxy=boxes_b,
                        scores=scores_b,
                        class_ids=class_ids_b,
                        masks=masks_bin,
                        mask_probs=mask_probs,
                    )
                )
            return results
        finally:
            if was_training:
                self.train()

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
