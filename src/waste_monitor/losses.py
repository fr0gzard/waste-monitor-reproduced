"""Dual one-to-many + one-to-one instance segmentation loss (Focal + GIoU + BCE/Dice)."""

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
    o2o_loss: float = 0.0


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
    """Dual-assignment multi-task loss for EMOv2InstanceSegmenter.

    Supervises both branches jointly (YOLO26-style):
    1. **One-to-many branch**: center-sampled multi-anchor assignment at matching
       pyramid levels for rich gradient flow.
    2. **One-to-one branch**: strict 1-to-1 cost-minimizing assignment (each GT
       instance matched to at most one unique grid cell by classification + GIoU
       cost) to enable end-to-end NMS-free inference.
    """

    def __init__(
        self,
        *,
        cls_weight: float = 1.0,
        box_weight: float = 2.0,
        mask_weight: float = 2.0,
        o2o_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        center_radius: float = 1.5,
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.mask_weight = mask_weight
        self.o2o_weight = o2o_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.center_radius = center_radius

    def _assign_one_to_many(
        self,
        grid_centers: torch.Tensor,
        grid_strides: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """Map each grid cell [N] to a GT index or -1 (many cells per GT)."""
        N = grid_centers.shape[0]
        M = gt_boxes.shape[0]
        assigned = torch.full((N,), -1, dtype=torch.long, device=grid_centers.device)
        if M == 0:
            return assigned

        gx = grid_centers[:, 0:1]
        gy = grid_centers[:, 1:2]
        strides = grid_strides[:, None]

        x1, y1, x2, y2 = (
            gt_boxes[None, :, 0],
            gt_boxes[None, :, 1],
            gt_boxes[None, :, 2],
            gt_boxes[None, :, 3],
        )
        gt_cx = 0.5 * (x1 + x2)
        gt_cy = 0.5 * (y1 + y2)
        gt_size = torch.maximum(x2 - x1, y2 - y1)

        in_box = (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)
        rad = self.center_radius * strides
        in_center = (
            (gx >= gt_cx - rad)
            & (gx <= gt_cx + rad)
            & (gy >= gt_cy - rad)
            & (gy <= gt_cy + rad)
        )
        in_scale = (
            ((strides == 8.0) & (gt_size < 64.0))
            | ((strides == 16.0) & (gt_size >= 64.0) & (gt_size < 160.0))
            | ((strides == 32.0) & (gt_size >= 160.0))
        )

        candidate = in_box & in_center & in_scale

        dist_sq = (gx - gt_cx).pow(2) + (gy - gt_cy).pow(2)
        for m in range(M):
            if not candidate[:, m].any():
                if in_box[:, m].any():
                    masked_dist = dist_sq[:, m].masked_fill(~in_box[:, m], float("inf"))
                    best = int(masked_dist.argmin().item())
                else:
                    best = int(dist_sq[:, m].argmin().item())
                candidate[best, m] = True

        areas = box_area(gt_boxes)[None, :].expand(N, M)
        areas_masked = areas.masked_fill(~candidate, float("inf"))
        min_area, min_idx = areas_masked.min(dim=1)
        has_match = torch.isfinite(min_area)
        assigned[has_match] = min_idx[has_match]
        return assigned

    @torch.no_grad()
    def _assign_one_to_one(
        self,
        grid_centers: torch.Tensor,
        pred_logits: torch.Tensor,  # [N, C]
        pred_boxes: torch.Tensor,  # [N, 4]
        gt_boxes: torch.Tensor,  # [M, 4]
        gt_labels: torch.Tensor,  # [M]
    ) -> torch.Tensor:
        """Strict 1-to-1 bijection matching each GT instance to one unique grid cell."""
        N = grid_centers.shape[0]
        M = gt_boxes.shape[0]
        assigned = torch.full((N,), -1, dtype=torch.long, device=grid_centers.device)
        if M == 0:
            return assigned

        gx = grid_centers[:, 0:1]
        gy = grid_centers[:, 1:2]
        x1, y1, x2, y2 = (
            gt_boxes[None, :, 0],
            gt_boxes[None, :, 1],
            gt_boxes[None, :, 2],
            gt_boxes[None, :, 3],
        )
        in_box = (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)  # [N, M]
        probs = torch.sigmoid(pred_logits)  # [N, C]

        # Build pairwise cost matrix [N, M] = -log(p_cls) + 2*(1 - GIoU)
        cost = torch.full((N, M), float("inf"), device=grid_centers.device)
        for m in range(M):
            p_cls = probs[:, gt_labels[m]].clamp(min=1e-6)
            cls_cost = -torch.log(p_cls)
            giou = generalized_box_iou_diag(
                pred_boxes, gt_boxes[m : m + 1].expand(N, 4)
            )
            box_cost = 2.0 * (1.0 - giou)
            total_c = cls_cost + box_cost
            if in_box[:, m].any():
                total_c = total_c.masked_fill(~in_box[:, m], 1e4)
            cost[:, m] = total_c

        # Greedy minimum-cost 1-to-1 assignment (order by lowest cost pair)
        used_anchors = torch.zeros(N, dtype=torch.bool, device=grid_centers.device)
        used_gts = torch.zeros(M, dtype=torch.bool, device=grid_centers.device)
        for _ in range(min(M, N)):
            masked = cost.clone()
            masked[used_anchors, :] = float("inf")
            masked[:, used_gts] = float("inf")
            flat_idx = int(masked.argmin().item())
            a_idx = flat_idx // M
            g_idx = flat_idx % M
            if not torch.isfinite(masked[a_idx, g_idx]):
                break
            assigned[a_idx] = g_idx
            used_anchors[a_idx] = True
            used_gts[g_idx] = True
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
        pred_logits = torch.matmul(pos_coeffs, prototypes.reshape(K, Hp * Wp)).reshape(
            P, Hp, Wp
        )
        target_masks = gt_masks_low[gt_indices]
        target_boxes = gt_boxes_low[gt_indices]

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

    def _branch_loss(
        self,
        *,
        cls_logits: torch.Tensor,
        boxes_xyxy: torch.Tensor,
        mask_coeffs: torch.Tensor,
        prototypes: torch.Tensor,
        grid_centers: torch.Tensor,
        grid_strides: torch.Tensor,
        image_size: tuple[int, int],
        targets: Sequence[object],
        one_to_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        B, N, C = cls_logits.shape
        H, W = image_size
        Hp, Wp = int(prototypes.shape[-2]), int(prototypes.shape[-1])
        sx = Wp / float(W)
        sy = Hp / float(H)
        device = cls_logits.device

        total_cls = cls_logits.sum() * 0.0
        total_box = boxes_xyxy.sum() * 0.0
        total_mask = prototypes.sum() * 0.0
        total_pos = 0

        for b in range(B):
            tgt = targets[b]
            gt_boxes = tgt.boxes_xyxy.to(device=device, dtype=boxes_xyxy.dtype)
            gt_labels = tgt.labels.to(device=device, dtype=torch.long)
            gt_masks = tgt.masks.to(device=device, dtype=prototypes.dtype)

            if one_to_one:
                assigned = self._assign_one_to_one(
                    grid_centers, cls_logits[b], boxes_xyxy[b], gt_boxes, gt_labels
                )
            else:
                assigned = self._assign_one_to_many(
                    grid_centers, grid_strides, gt_boxes
                )

            pos_mask = assigned >= 0
            num_pos = int(pos_mask.sum().item())
            total_pos += num_pos

            cls_target = torch.zeros((N, C), device=device, dtype=cls_logits.dtype)
            if num_pos > 0:
                gt_idx = assigned[pos_mask]
                cls_target[pos_mask, gt_labels[gt_idx]] = 1.0

                giou = generalized_box_iou_diag(
                    boxes_xyxy[b][pos_mask], gt_boxes[gt_idx]
                )
                total_box = total_box + (1.0 - giou).sum()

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
                    prototypes[b],
                    mask_coeffs[b][pos_mask],
                    gt_masks_low,
                    gt_boxes_low,
                    gt_idx,
                )

            total_cls = total_cls + sigmoid_focal_loss(
                cls_logits[b],
                cls_target,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
            )

        norm = float(max(total_pos, 1))
        return (
            total_cls / norm,
            total_box / norm,
            total_mask / float(max(B, 1)),
            total_pos,
        )

    def forward(
        self,
        outputs: SegmentationOutput,
        targets: Sequence[object],
    ) -> LossBreakdown:
        """Compute dual one-to-many + one-to-one instance segmentation loss."""
        o2m_cls, o2m_box, o2m_mask, o2m_pos = self._branch_loss(
            cls_logits=outputs.cls_logits,
            boxes_xyxy=outputs.boxes_xyxy,
            mask_coeffs=outputs.mask_coeffs,
            prototypes=outputs.prototypes,
            grid_centers=outputs.grid_centers,
            grid_strides=outputs.grid_strides,
            image_size=outputs.image_size,
            targets=targets,
            one_to_one=False,
        )
        o2m_total = (
            self.cls_weight * o2m_cls
            + self.box_weight * o2m_box
            + self.mask_weight * o2m_mask
        )

        o2o_total_val = 0.0
        total = o2m_total
        if (
            self.o2o_weight > 0
            and outputs.o2o_cls_logits is not None
            and outputs.o2o_boxes_xyxy is not None
            and outputs.o2o_mask_coeffs is not None
        ):
            o2o_cls, o2o_box, o2o_mask, _ = self._branch_loss(
                cls_logits=outputs.o2o_cls_logits,
                boxes_xyxy=outputs.o2o_boxes_xyxy,
                mask_coeffs=outputs.o2o_mask_coeffs,
                prototypes=outputs.prototypes,
                grid_centers=outputs.grid_centers,
                grid_strides=outputs.grid_strides,
                image_size=outputs.image_size,
                targets=targets,
                one_to_one=True,
            )
            o2o_total = (
                self.cls_weight * o2o_cls
                + self.box_weight * o2o_box
                + self.mask_weight * o2o_mask
            )
            total = total + self.o2o_weight * o2o_total
            o2o_total_val = float(o2o_total.detach().item())

        return LossBreakdown(
            total=total,
            cls_loss=float(o2m_cls.detach().item()),
            box_loss=float(o2m_box.detach().item()),
            mask_loss=float(o2m_mask.detach().item()),
            num_positives=o2m_pos,
            o2o_loss=o2o_total_val,
        )
