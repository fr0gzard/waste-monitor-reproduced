"""Dual Task-Aligned + IoU-aware Varifocal instance segmentation loss (YOLO26/v8 style)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.fpn_proto_seg import (
    SegmentationOutput,
    box_area,
    box_iou,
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


def varifocal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """IoU-aware Varifocal Loss (VFL) summed over all elements.

    - Negatives (``targets == 0``): down-weighted by ``alpha * p^gamma`` to
      suppress easy background while strongly penalizing confident false positives.
    - Positives (``targets > 0``): weighted by continuous IoU quality target
      ``targets``, aligning classification confidence directly with box IoU.
    """
    prob = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos_mask = targets > 0
    weight = torch.where(
        pos_mask,
        targets,
        alpha * (prob.detach().clamp(min=1e-6) ** gamma),
    )
    return (weight * bce).sum()


# Keep backwards-compatible export name
sigmoid_focal_loss = varifocal_loss


class InstanceSegmentationLoss(nn.Module):
    """Dual Task-Aligned multi-task loss for EMOv2InstanceSegmenter.

    Uses Task-Aligned Assignment (``metric = p_cls^alpha * iou^beta``) +
    IoU-aware Varifocal classification loss on both branches:
    1. **One-to-many branch** (`topk=5`): selects the top-k highest-alignment
       in-box grid cells per GT across all pyramid levels for dense gradients.
    2. **One-to-one branch** (`topk=1`): strict 1-to-1 alignment matching (each
       GT matched to at most one unique cell) for end-to-end NMS-free inference.
    """

    def __init__(
        self,
        *,
        cls_weight: float = 1.0,
        box_weight: float = 2.5,
        mask_weight: float = 2.5,
        o2o_weight: float = 1.0,
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
        tal_topk: int = 5,
        tal_alpha: float = 0.5,
        tal_beta: float = 2.0,
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.mask_weight = mask_weight
        self.o2o_weight = o2o_weight
        self.vfl_alpha = vfl_alpha
        self.vfl_gamma = vfl_gamma
        self.tal_topk = tal_topk
        self.tal_alpha = tal_alpha
        self.tal_beta = tal_beta

    @torch.no_grad()
    def _assign_task_aligned(
        self,
        grid_centers: torch.Tensor,  # [N, 2]
        pred_logits: torch.Tensor,  # [N, C]
        pred_boxes: torch.Tensor,  # [N, 4]
        gt_boxes: torch.Tensor,  # [M, 4]
        gt_labels: torch.Tensor,  # [M]
        *,
        topk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Task-Aligned assignment returning (assigned_gt_idx [N], target_iou [N])."""
        N = grid_centers.shape[0]
        M = gt_boxes.shape[0]
        device = grid_centers.device
        assigned = torch.full((N,), -1, dtype=torch.long, device=device)
        target_iou = torch.zeros((N,), dtype=pred_boxes.dtype, device=device)
        if M == 0:
            return assigned, target_iou

        gx = grid_centers[:, 0:1]
        gy = grid_centers[:, 1:2]
        x1, y1, x2, y2 = (
            gt_boxes[None, :, 0],
            gt_boxes[None, :, 1],
            gt_boxes[None, :, 2],
            gt_boxes[None, :, 3],
        )
        in_box = (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)  # [N, M]

        # Pairwise IoU [N, M] and predicted class probability [N, M]
        ious = box_iou(pred_boxes, gt_boxes).clamp(min=0.0, max=1.0)  # [N, M]
        probs = torch.sigmoid(pred_logits)[:, gt_labels]  # [N, M]

        # Alignment score: high when BOTH class score and box IoU are strong
        align = (probs.clamp(min=1e-6) ** self.tal_alpha) * (
            ious.clamp(min=1e-6) ** self.tal_beta
        )

        # Fallback: if a tiny GT contains 0 grid centers, allow its nearest cell
        gt_cx = 0.5 * (x1 + x2)
        gt_cy = 0.5 * (y1 + y2)
        dist_sq = (gx - gt_cx).pow(2) + (gy - gt_cy).pow(2)
        for m in range(M):
            if not in_box[:, m].any():
                nearest = int(dist_sq[:, m].argmin().item())
                in_box[nearest, m] = True

        align_masked = align.masked_fill(~in_box, -1.0)

        if topk == 1:
            # Strict 1-to-1 bijection (highest alignment pairs first)
            used_a = torch.zeros(N, dtype=torch.bool, device=device)
            used_g = torch.zeros(M, dtype=torch.bool, device=device)
            for _ in range(min(M, N)):
                cur = align_masked.clone()
                cur[used_a, :] = -1.0
                cur[:, used_g] = -1.0
                flat = int(cur.argmax().item())
                a_idx = flat // M
                g_idx = flat % M
                if cur[a_idx, g_idx] < 0:
                    break
                assigned[a_idx] = g_idx
                target_iou[a_idx] = ious[a_idx, g_idx].clamp(min=0.05)
                used_a[a_idx] = True
                used_g[g_idx] = True
            return assigned, target_iou

        # One-to-many: pick top-k aligned inside-box cells for each GT
        candidate = torch.zeros((N, M), dtype=torch.bool, device=device)
        for m in range(M):
            valid_count = int(in_box[:, m].sum().item())
            k = min(topk, valid_count)
            if k <= 0:
                continue
            top_idx = align_masked[:, m].topk(k).indices
            candidate[top_idx, m] = True

        # Resolve any cell claimed by >1 GT by picking highest IoU (tie-break smallest area)
        cand_iou = ious.masked_fill(~candidate, -1.0)
        best_iou, best_gt = cand_iou.max(dim=1)
        has_match = best_iou >= 0.0
        assigned[has_match] = best_gt[has_match]

        # Normalize per-GT alignment quality so best cell for each GT reaches
        # max(max_iou, 0.25) while poor cells stay proportional to their IoU.
        if has_match.any():
            for m in range(M):
                sel = assigned == m
                if not sel.any():
                    continue
                sel_ious = ious[sel, m]
                max_iou = float(sel_ious.max().item())
                # Keep quality target directly proportional to actual IoU
                target_iou[sel] = sel_ious.clamp(min=0.05, max=1.0)
                if max_iou < 0.10:
                    # Early-epoch bootstrap when initial boxes don't overlap yet
                    best_local = align[sel, m].argmax()
                    idxs = torch.nonzero(sel, as_tuple=False).flatten()
                    target_iou[idxs[best_local]] = 0.25
        return assigned, target_iou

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
        image_size: tuple[int, int],
        targets: Sequence[object],
        topk: int,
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
        total_quality = 0.0

        for b in range(B):
            tgt = targets[b]
            gt_boxes = tgt.boxes_xyxy.to(device=device, dtype=boxes_xyxy.dtype)
            gt_labels = tgt.labels.to(device=device, dtype=torch.long)
            gt_masks = tgt.masks.to(device=device, dtype=prototypes.dtype)

            assigned, quality = self._assign_task_aligned(
                grid_centers,
                cls_logits[b],
                boxes_xyxy[b],
                gt_boxes,
                gt_labels,
                topk=topk,
            )
            pos_mask = assigned >= 0
            num_pos = int(pos_mask.sum().item())
            total_pos += num_pos

            cls_target = torch.zeros((N, C), device=device, dtype=cls_logits.dtype)
            if num_pos > 0:
                gt_idx = assigned[pos_mask]
                pos_q = quality[pos_mask]
                cls_target[pos_mask, gt_labels[gt_idx]] = pos_q.to(cls_logits.dtype)
                total_quality += float(pos_q.sum().item())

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

            total_cls = total_cls + varifocal_loss(
                cls_logits[b],
                cls_target,
                alpha=self.vfl_alpha,
                gamma=self.vfl_gamma,
            )

        cls_norm = float(max(total_quality, 1.0))
        box_norm = float(max(total_pos, 1))
        return (
            total_cls / cls_norm,
            total_box / box_norm,
            total_mask / float(max(B, 1)),
            total_pos,
        )

    def forward(
        self,
        outputs: SegmentationOutput,
        targets: Sequence[object],
    ) -> LossBreakdown:
        """Compute dual Task-Aligned Varifocal + GIoU + prototype mask loss."""
        o2m_cls, o2m_box, o2m_mask, o2m_pos = self._branch_loss(
            cls_logits=outputs.cls_logits,
            boxes_xyxy=outputs.boxes_xyxy,
            mask_coeffs=outputs.mask_coeffs,
            prototypes=outputs.prototypes,
            grid_centers=outputs.grid_centers,
            image_size=outputs.image_size,
            targets=targets,
            topk=self.tal_topk,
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
                image_size=outputs.image_size,
                targets=targets,
                topk=1,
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
