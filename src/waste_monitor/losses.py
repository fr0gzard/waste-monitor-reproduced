"""Anchor-free instance segmentation loss (Focal + GIoU + prototype mask BCE/Dice)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.fpn_proto_seg import (
    SegmentationOutput,
    box_area,
    generalized_box_iou_diag,
)


@dataclass
class LossBreakdown:
    """Scalar total loss and detached component values for logging."""

    total: torch.Tensor
    cls_loss: float
    box_loss: float
    mask_loss: float
    num_positives: int


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Elementwise sigmoid focal loss summed over all elements."""
    prob = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - p_t).clamp(min=1e-6) ** gamma) * bce
    return loss.sum()


class InstanceSegmentationLoss(nn.Module):
    """Multi-task loss for EMOv2InstanceSegmenter.

    Assigns each ground-truth instance to center-sampled anchor-free grid points
    at the pyramid level matching the object's scale (with a nearest-point
    fallback so small objects are never dropped), then computes:
    - Sigmoid Focal Loss for classification
    - GIoU Loss for bounding boxes
    - Box-cropped BCE + Dice Loss for prototype-assembled instance masks
    """

    def __init__(
        self,
        *,
        cls_weight: float = 1.0,
        box_weight: float = 2.0,
        mask_weight: float = 2.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        center_radius: float = 1.5,
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.mask_weight = mask_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.center_radius = center_radius

    def _assign_targets(
        self,
        grid_centers: torch.Tensor,
        grid_strides: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """Return an integer index tensor [N] mapping each grid cell to a GT idx or -1."""
        N = grid_centers.shape[0]
        M = gt_boxes.shape[0]
        assigned = torch.full((N,), -1, dtype=torch.long, device=grid_centers.device)
        if M == 0:
            return assigned

        gx = grid_centers[:, 0:1]  # [N, 1]
        gy = grid_centers[:, 1:2]  # [N, 1]
        strides = grid_strides[:, None]  # [N, 1]

        x1, y1, x2, y2 = (
            gt_boxes[None, :, 0],
            gt_boxes[None, :, 1],
            gt_boxes[None, :, 2],
            gt_boxes[None, :, 3],
        )
        gt_cx = 0.5 * (x1 + x2)
        gt_cy = 0.5 * (y1 + y2)
        gt_size = torch.maximum(x2 - x1, y2 - y1)  # [1, M]

        # Inside GT box AND inside center sampling window
        in_box = (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)
        rad = self.center_radius * strides
        in_center = (
            (gx >= gt_cx - rad)
            & (gx <= gt_cx + rad)
            & (gy >= gt_cy - rad)
            & (gy <= gt_cy + rad)
        )

        # Preferred FPN stride ranges for strides (8, 16, 32)
        in_scale = (
            ((strides == 8.0) & (gt_size < 64.0))
            | ((strides == 16.0) & (gt_size >= 64.0) & (gt_size < 160.0))
            | ((strides == 32.0) & (gt_size >= 160.0))
        )

        candidate = in_box & in_center & in_scale

        # Fallback: guarantee every GT box gets at least its closest grid cell
        dist_sq = (gx - gt_cx).pow(2) + (gy - gt_cy).pow(2)  # [N, M]
        for m in range(M):
            if not candidate[:, m].any():
                # Prefer in-box points at any scale before global nearest
                if in_box[:, m].any():
                    masked_dist = dist_sq[:, m].masked_fill(~in_box[:, m], float("inf"))
                    best = int(masked_dist.argmin().item())
                else:
                    best = int(dist_sq[:, m].argmin().item())
                candidate[best, m] = True

        # Resolve overlapping assignments by picking the smallest GT box area
        areas = box_area(gt_boxes)[None, :].expand(N, M)
        areas_masked = areas.masked_fill(~candidate, float("inf"))
        min_area, min_idx = areas_masked.min(dim=1)
        has_match = torch.isfinite(min_area)
        assigned[has_match] = min_idx[has_match]
        return assigned

    def _prototype_mask_loss(
        self,
        prototypes: torch.Tensor,  # [K, Hp, Wp]
        pos_coeffs: torch.Tensor,  # [P, K]
        gt_masks_low: torch.Tensor,  # [M, Hp, Wp]
        gt_boxes_low: torch.Tensor,  # [M, 4]
        gt_indices: torch.Tensor,  # [P]
    ) -> torch.Tensor:
        """Compute box-cropped BCE + soft Dice loss at prototype resolution."""
        P = pos_coeffs.shape[0]
        if P == 0:
            return prototypes.sum() * 0.0

        K, Hp, Wp = prototypes.shape
        # [P, K] @ [K, Hp*Wp] -> [P, Hp, Wp]
        pred_logits = torch.matmul(pos_coeffs, prototypes.reshape(K, Hp * Wp)).reshape(
            P, Hp, Wp
        )
        target_masks = gt_masks_low[gt_indices]  # [P, Hp, Wp]
        target_boxes = gt_boxes_low[gt_indices]  # [P, 4]

        ys = torch.arange(Hp, device=prototypes.device, dtype=prototypes.dtype).view(
            1, Hp, 1
        ) + 0.5
        xs = torch.arange(Wp, device=prototypes.device, dtype=prototypes.dtype).view(
            1, 1, Wp
        ) + 0.5
        x1 = target_boxes[:, 0].view(P, 1, 1)
        y1 = target_boxes[:, 1].view(P, 1, 1)
        x2 = target_boxes[:, 2].view(P, 1, 1)
        y2 = target_boxes[:, 3].view(P, 1, 1)
        crop = ((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)).to(prototypes.dtype)

        # Ensure every box covers at least 1 pixel so denominators stay positive
        crop_area = crop.sum(dim=(1, 2))
        empty = crop_area < 1.0
        if empty.any():
            cx = (0.5 * (target_boxes[:, 0] + target_boxes[:, 2])).long().clamp(0, Wp - 1)
            cy = (0.5 * (target_boxes[:, 1] + target_boxes[:, 3])).long().clamp(0, Hp - 1)
            for idx in torch.nonzero(empty, as_tuple=False).flatten().tolist():
                crop[idx, cy[idx], cx[idx]] = 1.0
            crop_area = crop.sum(dim=(1, 2))

        bce = F.binary_cross_entropy_with_logits(
            pred_logits, target_masks, reduction="none"
        )
        bce_per_inst = (bce * crop).sum(dim=(1, 2)) / crop_area.clamp(min=1.0)

        probs = torch.sigmoid(pred_logits) * crop
        targets_crop = target_masks * crop
        inter = (probs * targets_crop).sum(dim=(1, 2))
        denom = probs.sum(dim=(1, 2)) + targets_crop.sum(dim=(1, 2))
        dice_per_inst = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

        return (bce_per_inst + dice_per_inst).mean()

    def forward(
        self,
        outputs: SegmentationOutput,
        targets: Sequence[object],
    ) -> LossBreakdown:
        """Compute loss over a batch of InstanceTarget objects."""
        B, N, C = outputs.cls_logits.shape
        H, W = outputs.image_size
        Hp, Wp = int(outputs.prototypes.shape[-2]), int(outputs.prototypes.shape[-1])
        sx = Wp / float(W)
        sy = Hp / float(H)
        device = outputs.cls_logits.device

        total_cls = outputs.cls_logits.sum() * 0.0
        total_box = outputs.boxes_xyxy.sum() * 0.0
        total_mask = outputs.prototypes.sum() * 0.0
        total_pos = 0

        for b in range(B):
            tgt = targets[b]
            gt_boxes = tgt.boxes_xyxy.to(device=device, dtype=outputs.boxes_xyxy.dtype)
            gt_labels = tgt.labels.to(device=device, dtype=torch.long)
            gt_masks = tgt.masks.to(device=device, dtype=outputs.prototypes.dtype)

            assigned = self._assign_targets(
                outputs.grid_centers, outputs.grid_strides, gt_boxes
            )
            pos_mask = assigned >= 0
            num_pos = int(pos_mask.sum().item())
            total_pos += num_pos

            cls_target = torch.zeros((N, C), device=device, dtype=outputs.cls_logits.dtype)
            if num_pos > 0:
                gt_idx = assigned[pos_mask]
                cls_target[pos_mask, gt_labels[gt_idx]] = 1.0

                pred_boxes_pos = outputs.boxes_xyxy[b][pos_mask]
                gt_boxes_pos = gt_boxes[gt_idx]
                giou = generalized_box_iou_diag(pred_boxes_pos, gt_boxes_pos)
                total_box = total_box + (1.0 - giou).sum()

                # Downsample GT masks to prototype resolution
                gt_masks_low = F.interpolate(
                    gt_masks.unsqueeze(1), size=(Hp, Wp), mode="nearest"
                ).squeeze(1)
                gt_boxes_low = torch.stack(
                    (
                        gt_boxes[:, 0] * sx,
                        gt_boxes[:, 1] * sy,
                        gt_boxes[:, 2] * sx,
                        gt_boxes[:, 3] * sy,
                    ),
                    dim=-1,
                )
                total_mask = total_mask + self._prototype_mask_loss(
                    outputs.prototypes[b],
                    outputs.mask_coeffs[b][pos_mask],
                    gt_masks_low,
                    gt_boxes_low,
                    gt_idx,
                )

            total_cls = total_cls + sigmoid_focal_loss(
                outputs.cls_logits[b],
                cls_target,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
            )

        norm = float(max(total_pos, 1))
        cls_term = total_cls / norm
        box_term = total_box / norm
        mask_term = total_mask / float(max(B, 1))

        total = (
            self.cls_weight * cls_term
            + self.box_weight * box_term
            + self.mask_weight * mask_term
        )
        return LossBreakdown(
            total=total,
            cls_loss=float(cls_term.detach().item()),
            box_loss=float(box_term.detach().item()),
            mask_loss=float(mask_term.detach().item()),
            num_positives=total_pos,
        )
