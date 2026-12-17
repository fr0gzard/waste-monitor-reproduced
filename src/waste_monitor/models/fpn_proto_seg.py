"""Single-stage PANet (C3k2) + dual one-to-one NMS-free prototype-mask head on EMOv2-5M.

Hybrid architecture inspired by EMOv2 (Zhang et al., arXiv:2412.06674v1) and
YOLO26-seg (bidirectional PANet with C3k2 blocks, DFL-free anchor-free box
regression, prototype masks, and dual one-to-many + one-to-one NMS-free heads):

    image (416x416 or 640x640)
      -> EMOv2-5M backbone -> (C2, C3, C4, C5) at strides (4, 8, 16, 32)
      -> PANetNeck (top-down FPN + bottom-up PAN with C3k2 blocks)
         -> (P2, N3, N4, N5) at fpn_channels (default 128)
      -> ProtoMaskHead(P2) -> K=32 spatial mask prototypes at stride 4
      -> AnchorFreeSegHead(N3, N4, N5):
           - one-to-many branch (rich training supervision + optional NMS inference)
           - one-to-one branch  (end-to-end NMS-free inference)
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
    """Create GroupNorm so shared neck/head towers are scale- and batch-size-safe."""
    groups = min(max_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class ConvNormAct(nn.Module):
    """Standard Conv2d + GroupNorm + SiLU building block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=pad,
                groups=groups,
                bias=False,
            ),
            _make_norm(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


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


class _C3kBottleneck(nn.Module):
    """Compact residual bottleneck with configurable kernel size for C3k2."""

    def __init__(
        self, channels: int, kernel_size: int = 3, shortcut: bool = True
    ) -> None:
        super().__init__()
        self.use_shortcut = shortcut
        self.cv1 = DepthwiseSeparableConv(channels, channels, kernel_size=kernel_size)
        self.cv2 = DepthwiseSeparableConv(channels, channels, kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv2(self.cv1(x))
        return x + out if self.use_shortcut else out


class C3k2Block(nn.Module):
    """Clean-room CSP-style C3k2 feature fusion block (GroupNorm-based).

    Splits projected channels into two halves, passes one half sequentially
    through ``num_blocks`` compact bottlenecks, concatenates every intermediate
    branch, and projects back to ``out_ch``.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        num_blocks: int = 1,
        kernel_size: int = 3,
        expansion: float = 0.5,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        hidden = max(16, int(round(out_ch * expansion)))
        # Ensure hidden is even for clean 2-way split
        hidden = hidden + (hidden % 2)
        self.hidden = hidden
        self.cv1 = ConvNormAct(in_ch, 2 * hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                _C3kBottleneck(hidden, kernel_size=kernel_size, shortcut=shortcut)
                for _ in range(num_blocks)
            ]
        )
        self.cv2 = ConvNormAct((2 + num_blocks) * hidden, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0, y1 = self.cv1(x).chunk(2, dim=1)
        branches = [y0, y1]
        cur = y1
        for blk in self.blocks:
            cur = blk(cur)
            branches.append(cur)
        return self.cv2(torch.cat(branches, dim=1))


class PANetNeck(nn.Module):
    """Bidirectional PANet neck (top-down FPN + bottom-up PAN) with C3k2 blocks.

    Takes ``(C2, C3, C4, C5)`` from EMOv2-5M at strides ``(4, 8, 16, 32)`` and
    returns ``(P2, N3, N4, N5)`` at ``out_channels``:
    - ``P2`` (stride 4): high-resolution top-down map for ``ProtoMaskHead``
    - ``N3, N4, N5`` (strides 8, 16, 32): bidirectionally fused maps for detection
    """

    def __init__(
        self,
        in_channels: Sequence[int] = (48, 72, 160, 288),
        out_channels: int = 128,
        c3k2_blocks: int = 2,
    ) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("PANetNeck expects 4 backbone stages (C2, C3, C4, C5)")
        self.out_channels = out_channels

        # Lateral projections to uniform width
        self.laterals = nn.ModuleList(
            [ConvNormAct(c, out_channels, kernel_size=1) for c in in_channels]
        )

        # Top-down fusion (C5 -> T4 -> T3 -> P2)
        self.td_p4 = C3k2Block(out_channels * 2, out_channels, num_blocks=c3k2_blocks)
        self.td_p3 = C3k2Block(out_channels * 2, out_channels, num_blocks=c3k2_blocks)
        self.td_p2 = C3k2Block(out_channels * 2, out_channels, num_blocks=1)

        # Bottom-up path aggregation (T3 -> N4 -> N5)
        self.down_n3_to_n4 = ConvNormAct(
            out_channels, out_channels, kernel_size=3, stride=2
        )
        self.bu_n4 = C3k2Block(out_channels * 2, out_channels, num_blocks=c3k2_blocks)
        self.down_n4_to_n5 = ConvNormAct(
            out_channels, out_channels, kernel_size=3, stride=2
        )
        self.bu_n5 = C3k2Block(out_channels * 2, out_channels, num_blocks=c3k2_blocks)

    def forward(
        self, features: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        l2, l3, l4, l5 = (lat(f) for lat, f in zip(self.laterals, features))

        # Top-down pathway
        t4 = self.td_p4(
            torch.cat(
                (l4, F.interpolate(l5, size=l4.shape[-2:], mode="nearest")), dim=1
            )
        )
        t3 = self.td_p3(
            torch.cat(
                (l3, F.interpolate(t4, size=l3.shape[-2:], mode="nearest")), dim=1
            )
        )
        p2 = self.td_p2(
            torch.cat(
                (l2, F.interpolate(t3, size=l2.shape[-2:], mode="nearest")), dim=1
            )
        )

        # Bottom-up pathway
        n3 = t3
        d4 = self.down_n3_to_n4(n3)
        if d4.shape[-2:] != t4.shape[-2:]:
            d4 = F.interpolate(d4, size=t4.shape[-2:], mode="nearest")
        n4 = self.bu_n4(torch.cat((t4, d4), dim=1))

        d5 = self.down_n4_to_n5(n4)
        if d5.shape[-2:] != l5.shape[-2:]:
            d5 = F.interpolate(d5, size=l5.shape[-2:], mode="nearest")
        n5 = self.bu_n5(torch.cat((l5, d5), dim=1))

        return p2, n3, n4, n5


# Backwards-compatible alias
FeaturePyramidNeck = PANetNeck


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


class _PredictionBranch(nn.Module):
    """Decoupled DFL-free anchor-free cls + LTRB box + mask-coeff branch."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_protos: int,
        num_levels: int,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_protos = num_protos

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
        self.level_scales = nn.Parameter(torch.ones(num_levels))

        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_init)
        nn.init.normal_(self.cls_pred.weight, std=0.01)
        nn.init.normal_(self.box_pred.weight, std=0.01)
        nn.init.constant_(self.box_pred.bias, 1.0)
        nn.init.normal_(self.coeff_pred.weight, std=0.01)
        nn.init.zeros_(self.coeff_pred.bias)

    def forward_level(
        self,
        feat: torch.Tensor,
        lvl: int,
        stride: int,
        centers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, H, W = feat.shape
        cls_map = self.cls_pred(self.cls_tower(feat))
        box_raw = self.box_pred(self.reg_tower(feat))
        coeff_map = torch.tanh(self.coeff_pred(self.mask_tower(feat)))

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
        return (
            cls_map.permute(0, 2, 3, 1).reshape(B, H * W, self.num_classes),
            boxes,
            coeff_map.permute(0, 2, 3, 1).reshape(B, H * W, self.num_protos),
        )


class AnchorFreeSegHead(nn.Module):
    """Dual one-to-many + one-to-one DFL-free detection and mask-coeff head.

    - ``one_to_many`` branch receives dense multi-anchor supervision during training.
    - ``one_to_one`` branch receives strict 1-to-1 supervision during training so
      inference can run NMS-free (YOLO26-style).
    """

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

        self.one_to_many = _PredictionBranch(
            in_channels=in_channels,
            num_classes=num_classes,
            num_protos=num_protos,
            num_levels=num_levels,
            prior_prob=prior_prob,
        )
        self.one_to_one = _PredictionBranch(
            in_channels=in_channels,
            num_classes=num_classes,
            num_protos=num_protos,
            num_levels=num_levels,
            prior_prob=prior_prob,
        )

    def forward(
        self,
        pyramid_features: Sequence[torch.Tensor],
        strides: Sequence[int],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        o2m_cls, o2m_boxes, o2m_coeffs = [], [], []
        o2o_cls, o2o_boxes, o2o_coeffs = [], [], []
        all_centers, all_strides = [], []

        for lvl, (feat, stride) in enumerate(zip(pyramid_features, strides)):
            _, _, H, W = feat.shape
            ys = (torch.arange(H, device=feat.device, dtype=feat.dtype) + 0.5) * stride
            xs = (torch.arange(W, device=feat.device, dtype=feat.dtype) + 0.5) * stride
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            centers = torch.stack((gx, gy), dim=-1).reshape(-1, 2)
            stride_vec = torch.full(
                (H * W,), float(stride), device=feat.device, dtype=feat.dtype
            )
            all_centers.append(centers)
            all_strides.append(stride_vec)

            c_m, b_m, k_m = self.one_to_many.forward_level(feat, lvl, stride, centers)
            o2m_cls.append(c_m)
            o2m_boxes.append(b_m)
            o2m_coeffs.append(k_m)

            # Detach backbone/neck grads? Keep joint gradients so neck learns
            # clean 1-to-1 features while o2m provides dense supervision.
            c_o, b_o, k_o = self.one_to_one.forward_level(feat, lvl, stride, centers)
            o2o_cls.append(c_o)
            o2o_boxes.append(b_o)
            o2o_coeffs.append(k_o)

        return (
            torch.cat(o2m_cls, dim=1),
            torch.cat(o2m_boxes, dim=1),
            torch.cat(o2m_coeffs, dim=1),
            torch.cat(o2o_cls, dim=1),
            torch.cat(o2o_boxes, dim=1),
            torch.cat(o2o_coeffs, dim=1),
            torch.cat(all_centers, dim=0),
            torch.cat(all_strides, dim=0),
        )


@dataclass
class SegmentationOutput:
    """Raw training/inference tensors returned by EMOv2InstanceSegmenter.forward."""

    # One-to-many branch
    cls_logits: torch.Tensor  # [B, N, num_classes]
    boxes_xyxy: torch.Tensor  # [B, N, 4] in image coordinates
    mask_coeffs: torch.Tensor  # [B, N, K]
    # Shared spatial mask prototypes
    prototypes: torch.Tensor  # [B, K, H/4, W/4]
    grid_centers: torch.Tensor  # [N, 2]
    grid_strides: torch.Tensor  # [N]
    image_size: tuple[int, int]  # (H, W)
    # One-to-one NMS-free branch
    o2o_cls_logits: torch.Tensor | None = None  # [B, N, num_classes]
    o2o_boxes_xyxy: torch.Tensor | None = None  # [B, N, 4]
    o2o_mask_coeffs: torch.Tensor | None = None  # [B, N, K]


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
    """Class-aware greedy Mask-NMS over binary masks [M, H, W]."""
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
    """Zero out mask values strictly outside each detection's bounding box."""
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
    """Assemble full-resolution instance mask probabilities from prototypes."""
    H, W = image_size
    if mask_coeffs.shape[0] == 0:
        return torch.empty((0, H, W), dtype=prototypes.dtype, device=prototypes.device)
    K, Hp, Wp = prototypes.shape
    raw_logits = torch.matmul(mask_coeffs, prototypes.reshape(K, Hp * Wp)).reshape(
        -1, Hp, Wp
    )
    probs_low = torch.sigmoid(raw_logits)
    probs_full = F.interpolate(
        probs_low.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
    ).squeeze(1)
    return crop_masks_to_boxes(probs_full, boxes_xyxy)


def _clamp_boxes(boxes: torch.Tensor, H: int, W: int) -> torch.Tensor:
    return torch.stack(
        (
            boxes[..., 0].clamp(0.0, float(W)),
            boxes[..., 1].clamp(0.0, float(H)),
            boxes[..., 2].clamp(0.0, float(W)),
            boxes[..., 3].clamp(0.0, float(H)),
        ),
        dim=-1,
    )


class EMOv2InstanceSegmenter(nn.Module):
    """End-to-end EMOv2-5M + PANet(C3k2) + dual NMS-free instance segmenter."""

    def __init__(
        self,
        num_classes: int,
        *,
        backbone_config: EMOv2Config | None = None,
        fpn_channels: int = 128,
        num_protos: int = 32,
        c3k2_blocks: int = 2,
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
        self.neck = PANetNeck(
            in_channels=self.backbone.out_channels,
            out_channels=fpn_channels,
            c3k2_blocks=c3k2_blocks,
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
        p2, n3, n4, n5 = self.neck((c2, c3, c4, c5))
        prototypes = self.proto_head(p2)
        (
            o2m_cls,
            o2m_boxes,
            o2m_coeffs,
            o2o_cls,
            o2o_boxes,
            o2o_coeffs,
            grid_centers,
            grid_strides,
        ) = self.seg_head((n3, n4, n5), self.det_strides)

        return SegmentationOutput(
            cls_logits=o2m_cls,
            boxes_xyxy=_clamp_boxes(o2m_boxes, H, W),
            mask_coeffs=o2m_coeffs,
            prototypes=prototypes,
            grid_centers=grid_centers,
            grid_strides=grid_strides,
            image_size=(H, W),
            o2o_cls_logits=o2o_cls,
            o2o_boxes_xyxy=_clamp_boxes(o2o_boxes, H, W),
            o2o_mask_coeffs=o2o_coeffs,
        )

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        *,
        conf_threshold: float = 0.25,
        nms_free: bool = True,
        nms_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        mask_nms_threshold: float | None = None,
        max_detections: int = 100,
    ) -> list[FrameDetections]:
        """Run inference and decode boxes + binary instance masks per image.

        Args:
            nms_free: When ``True`` (default, YOLO26-style), decodes directly
                from the one-to-one head with top-k filtering and no Box-NMS.
                When ``False``, decodes from the one-to-many head with class-aware
                Box-NMS (and optional Mask-NMS).
        """
        was_training = self.training
        self.eval()
        try:
            out = self.forward(images)
            H, W = out.image_size
            B = images.shape[0]

            use_o2o = nms_free and out.o2o_cls_logits is not None
            cls_logits = out.o2o_cls_logits if use_o2o else out.cls_logits
            all_boxes = out.o2o_boxes_xyxy if use_o2o else out.boxes_xyxy
            all_coeffs = out.o2o_mask_coeffs if use_o2o else out.mask_coeffs
            assert cls_logits is not None and all_boxes is not None and all_coeffs is not None

            probs = torch.sigmoid(cls_logits)  # [B, N, C]
            results: list[FrameDetections] = []

            for b in range(B):
                scores_b, class_ids_b = probs[b].max(dim=-1)
                keep_conf = scores_b >= conf_threshold
                boxes_b = all_boxes[b][keep_conf]
                scores_b = scores_b[keep_conf]
                class_ids_b = class_ids_b[keep_conf]
                coeffs_b = all_coeffs[b][keep_conf]

                valid_box = (boxes_b[:, 2] > boxes_b[:, 0] + 1.0) & (
                    boxes_b[:, 3] > boxes_b[:, 1] + 1.0
                )
                boxes_b = boxes_b[valid_box]
                scores_b = scores_b[valid_box]
                class_ids_b = class_ids_b[valid_box]
                coeffs_b = coeffs_b[valid_box]

                if boxes_b.shape[0] > 0:
                    if use_o2o:
                        # End-to-end NMS-free top-k selection
                        order = scores_b.argsort(descending=True)[:max_detections]
                        boxes_b = boxes_b[order]
                        scores_b = scores_b[order]
                        class_ids_b = class_ids_b[order]
                        coeffs_b = coeffs_b[order]
                    else:
                        pre_nms_limit = max(max_detections * 4, 400)
                        if scores_b.shape[0] > pre_nms_limit:
                            top_idx = scores_b.topk(pre_nms_limit).indices
                            boxes_b = boxes_b[top_idx]
                            scores_b = scores_b[top_idx]
                            class_ids_b = class_ids_b[top_idx]
                            coeffs_b = coeffs_b[top_idx]

                        max_coord = float(max(H, W) + 1)
                        offsets = class_ids_b.to(boxes_b.dtype).unsqueeze(1) * max_coord
                        keep_nms = nms(boxes_b + offsets, scores_b, nms_threshold)[
                            :max_detections
                        ]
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
