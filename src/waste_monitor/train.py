"""GPU/CUDA-ready training loop and CLI for EMOv2-5M on real COCO/YOLO-seg datasets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import time
from typing import Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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
from .losses import InstanceSegmentationLoss
from .metrics import DetectionMetrics, evaluate_predictions, measure_latency
from .models import EMOv2InstanceSegmenter, FrameDetections, emov2_5m_config


@dataclass
class TrainConfig:
    """Hyperparameters and runtime settings for training."""

    epochs: int = 60
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    input_size_px: int = 416
    grad_clip_norm: float = 5.0
    device: str = "auto"  # "auto", "cuda", or "cpu"
    use_amp: bool = True
    seed: int = 42
    num_workers: int = 0
    checkpoint_dir: str | None = None
    eval_conf_threshold: float = 0.05
    mosaic_prob: float = 0.5
    close_mosaic_epochs: int = 10
    weights: str | None = None
    resume: str | None = None


@dataclass
class EpochStats:
    """Average losses for a single training or validation epoch."""

    epoch: int
    total_loss: float
    cls_loss: float
    box_loss: float
    mask_loss: float


def resolve_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_multiplier(epoch_idx: int, total_epochs: int, warmup_epochs: int) -> float:
    """Linear warmup (0.1x -> 1.0x) followed by cosine decay down to 0.01x."""
    if warmup_epochs > 0 and epoch_idx < warmup_epochs:
        return 0.1 + 0.9 * (float(epoch_idx + 1) / float(warmup_epochs))
    decay_steps = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, float(epoch_idx - warmup_epochs) / float(decay_steps)))
    return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_one_epoch(
    model: EMOv2InstanceSegmenter,
    loader: DataLoader[InstanceSample],
    criterion: InstanceSegmentationLoss,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    epoch: int,
    use_amp: bool = True,
    grad_clip_norm: float = 5.0,
) -> EpochStats:
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    tot_sum = cls_sum = box_sum = mask_sum = 0.0
    steps = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images)
            breakdown = criterion(outputs, targets)

        scaler.scale(breakdown.total).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        tot_sum += float(breakdown.total.detach().item())
        cls_sum += breakdown.cls_loss
        box_sum += breakdown.box_loss
        mask_sum += breakdown.mask_loss
        steps += 1

    denom = max(steps, 1)
    return EpochStats(
        epoch=epoch,
        total_loss=tot_sum / denom,
        cls_loss=cls_sum / denom,
        box_loss=box_sum / denom,
        mask_loss=mask_sum / denom,
    )


def _compact_eval_masks(masks: torch.Tensor, max_side: int = 160) -> torch.Tensor:
    """Move binary masks to CPU bool and cap side length at prototype resolution.

    Keeps validation/test CPU RAM under ~1.5 GB even for 1,000+ 640 px images
    while preserving native stride-4 prototype mask fidelity.
    """
    h, w = int(masks.shape[-2]), int(masks.shape[-1])
    if h <= max_side and w <= max_side:
        return (masks.detach() > 0.5).cpu()
    if masks.shape[0] == 0:
        return torch.zeros((0, max_side, max_side), dtype=torch.bool)
    resized = F.interpolate(
        masks.detach().float().unsqueeze(1),
        size=(max_side, max_side),
        mode="nearest",
    ).squeeze(1)
    return (resized > 0.5).cpu()


@torch.no_grad()
def evaluate_model(
    model: EMOv2InstanceSegmenter,
    loader: DataLoader[InstanceSample],
    criterion: InstanceSegmentationLoss,
    *,
    device: torch.device,
    epoch: int,
    conf_threshold: float = 0.05,
    nms_threshold: float = 0.5,
    mask_nms_threshold: float | None = 0.5,
) -> tuple[EpochStats, DetectionMetrics]:
    model.eval()
    tot_sum = cls_sum = box_sum = mask_sum = 0.0
    steps = 0
    all_preds = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        outputs = model(images)
        breakdown = criterion(outputs, targets)
        tot_sum += float(breakdown.total.detach().item())
        cls_sum += breakdown.cls_loss
        box_sum += breakdown.box_loss
        mask_sum += breakdown.mask_loss
        steps += 1

        preds = model.predict(
            images,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            mask_nms_threshold=mask_nms_threshold,
        )
        # Move compact bool masks to CPU immediately and drop unused float32
        # mask_probs so validation never accumulates GPU VRAM or 30+ GB CPU RAM.
        empty_probs = torch.empty((0, 0, 0), dtype=torch.float32)
        for p, t in zip(preds, targets):
            all_preds.append(
                FrameDetections(
                    boxes_xyxy=p.boxes_xyxy.detach().cpu(),
                    scores=p.scores.detach().cpu(),
                    class_ids=p.class_ids.detach().cpu(),
                    masks=_compact_eval_masks(p.masks),
                    mask_probs=empty_probs,
                )
            )
            all_targets.append(
                InstanceTarget(
                    boxes_xyxy=t.boxes_xyxy,
                    labels=t.labels,
                    masks=_compact_eval_masks(t.masks),
                    session_id=t.session_id,
                    image_id=t.image_id,
                )
            )

    denom = max(steps, 1)
    stats = EpochStats(
        epoch=epoch,
        total_loss=tot_sum / denom,
        cls_loss=cls_sum / denom,
        box_loss=box_sum / denom,
        mask_loss=mask_sum / denom,
    )
    metrics = evaluate_predictions(all_preds, all_targets, model.class_names)
    return stats, metrics


def save_checkpoint(
    path: str | Path,
    model: EMOv2InstanceSegmenter,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: TrainConfig,
    extra: dict | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "backbone_config": asdict(model.backbone.config),
        "class_names": model.class_names,
        "train_config": asdict(config),
        "extra": extra or {},
    }
    torch.save(payload, dest)
    return dest


def load_checkpoint(
    path: str | Path,
    model: EMOv2InstanceSegmenter,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    device: str | torch.device = "cpu",
) -> dict:
    """Exact checkpoint load (same architecture & class count) for resuming or eval."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if (
        scheduler is not None
        and payload.get("scheduler_state_dict") is not None
    ):
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload


def load_pretrained_weights(
    path: str | Path,
    model: EMOv2InstanceSegmenter,
    *,
    device: str | torch.device = "cpu",
) -> tuple[list[str], list[str]]:
    """Shape-safe transfer-learning loader (works across different class counts).

    Loads every matching tensor (backbone, PANet neck, ProtoMaskHead, box/mask
    towers) and skips tensors whose shape differs (e.g. ``cls_pred`` when moving
    from 6 TACO classes to a new dataset's class count).
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    src_state = payload.get("model_state_dict", payload)
    dst_state = model.state_dict()

    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    filtered: dict[str, torch.Tensor] = {}

    for key, val in src_state.items():
        if key in dst_state and tuple(dst_state[key].shape) == tuple(val.shape):
            filtered[key] = val
            loaded_keys.append(key)
        else:
            skipped_keys.append(key)

    model.load_state_dict(filtered, strict=False)
    return loaded_keys, skipped_keys


def fit(
    model: EMOv2InstanceSegmenter,
    train_dataset: Dataset[InstanceSample],
    val_dataset: Dataset[InstanceSample],
    config: TrainConfig,
    *,
    verbose: bool = True,
) -> list[EpochStats]:
    """Run full train/eval loop with warmup + cosine annealing, resume, and best checkpointing."""
    seed_everything(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)

    use_persistent = config.num_workers > 0
    mosaic_active = (
        config.mosaic_prob > 0.0
        and len(train_dataset) >= 4  # type: ignore[arg-type]
        and config.epochs > config.close_mosaic_epochs
    )
    active_train_ds: Dataset[InstanceSample] = (
        MosaicDataset(train_dataset, mosaic_prob=config.mosaic_prob, seed=config.seed)
        if mosaic_active
        else train_dataset
    )

    def _make_train_loader(ds: Dataset[InstanceSample]) -> DataLoader[InstanceSample]:
        return DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            persistent_workers=use_persistent,
            collate_fn=collate_instance_batch,
            pin_memory=device.type == "cuda",
        )

    train_loader = _make_train_loader(active_train_ds)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        persistent_workers=use_persistent,
        collate_fn=collate_instance_batch,
        pin_memory=device.type == "cuda",
    )

    criterion = InstanceSegmentationLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: _lr_multiplier(ep, config.epochs, config.warmup_epochs),
    )

    start_epoch = 1
    best_mask_map50 = -1.0

    if config.resume is not None:
        payload = load_checkpoint(
            config.resume, model, optimizer, scheduler=scheduler, device=device
        )
        start_epoch = int(payload.get("epoch", 0)) + 1
        extra_ckpt = payload.get("extra", {})
        best_mask_map50 = float(
            extra_ckpt.get("best_mask_map50", extra_ckpt.get("mask_map50", -1.0))
        )
        if verbose:
            print(
                f"Resumed from {config.resume} at epoch {start_epoch}/{config.epochs} "
                f"(prev best mask_mAP50={max(best_mask_map50, 0.0):.3f})",
                flush=True,
            )
    elif config.weights is not None:
        loaded, skipped = load_pretrained_weights(config.weights, model, device=device)
        if verbose:
            print(
                f"Loaded {len(loaded)} tensors from {config.weights} "
                f"(skipped {len(skipped)} mismatched/head tensors)",
                flush=True,
            )

    history: list[EpochStats] = []
    close_mosaic_epoch = (
        config.epochs - config.close_mosaic_epochs + 1
        if mosaic_active and config.close_mosaic_epochs > 0
        else config.epochs + 1
    )
    mosaic_closed = False

    for epoch in range(start_epoch, config.epochs + 1):
        if mosaic_active and not mosaic_closed and epoch >= close_mosaic_epoch:
            mosaic_closed = True
            train_loader = _make_train_loader(train_dataset)
            if verbose:
                print(
                    f"Closing Mosaic augmentation at epoch {epoch}/{config.epochs} "
                    f"for final clean-mask fine-tuning",
                    flush=True,
                )
        t0 = time.perf_counter()
        stats = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device=device,
            epoch=epoch,
            use_amp=config.use_amp,
            grad_clip_norm=config.grad_clip_norm,
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history.append(stats)

        val_stats, val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
            device=device,
            epoch=epoch,
            conf_threshold=config.eval_conf_threshold,
        )
        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"Epoch {epoch:03d}/{config.epochs:03d} ({elapsed:4.1f}s, lr={cur_lr:.2e}) | "
                f"train_loss={stats.total_loss:.4f} | "
                f"val_loss={val_stats.total_loss:.4f} | "
                f"box_mAP50={val_metrics.box_map50:.3f} | "
                f"mask_mAP50={val_metrics.mask_map50:.3f}",
                flush=True,
            )

        if config.checkpoint_dir is not None:
            ckpt_dir = Path(config.checkpoint_dir)
            is_best = val_metrics.mask_map50 >= best_mask_map50
            if is_best:
                best_mask_map50 = val_metrics.mask_map50
            extra = {
                "val_loss": val_stats.total_loss,
                "box_map50": val_metrics.box_map50,
                "mask_map50": val_metrics.mask_map50,
                "best_mask_map50": best_mask_map50,
            }
            save_checkpoint(
                ckpt_dir / "last.pt",
                model,
                optimizer,
                epoch,
                config,
                extra=extra,
                scheduler=scheduler,
            )
            if is_best:
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    config,
                    extra=extra,
                    scheduler=scheduler,
                )

    return history


def _default_num_workers() -> int:
    # Multiprocessing DataLoader is fast on Linux GPU servers (Vast.ai / Colab)
    # and safest at 0 on Windows.
    if os.name == "nt":
        return 0
    return min(4, max(0, (os.cpu_count() or 2) - 1))


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the EMOv2-5M instance segmenter on a real COCO or YOLO-seg dataset."
    )
    parser.add_argument("--format", choices=("coco", "yolo"), required=True)
    parser.add_argument("--train-images", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--train-ann", type=Path, help="COCO train JSON (for --format coco)")
    parser.add_argument("--val-ann", type=Path, help="COCO val JSON (for --format coco)")
    parser.add_argument("--train-labels", type=Path, help="YOLO train labels dir (for --format yolo)")
    parser.add_argument("--val-labels", type=Path, help="YOLO val labels dir (for --format yolo)")
    parser.add_argument(
        "--classes",
        type=str,
        help="Comma-separated class names (required for --format yolo)",
    )
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--eval-conf", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=_default_num_workers())
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint-dir", type=str, default="models/emov2_5m_run")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Pretrained checkpoint (.pt) for shape-safe fine-tuning / transfer learning.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint (.pt) to resume exact model, optimizer, scheduler, and epoch.",
    )
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--mosaic-prob",
        type=float,
        default=0.5,
        help="Probability of 4-tile Mosaic augmentation during training (0 to disable).",
    )
    parser.add_argument(
        "--close-mosaic-epochs",
        type=int,
        default=10,
        help="Disable Mosaic for the final N epochs to sharpen full-resolution masks.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable in-memory uint8 image caching (use for very large datasets >10k imgs).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    train_transform = None if args.no_augment else InstanceAugmenter()
    cache = not args.no_cache

    t_load = time.perf_counter()
    if args.format == "coco":
        if not args.train_ann or not args.val_ann:
            raise SystemExit("--train-ann and --val-ann are required for --format coco")
        train_ds = COCOInstanceDataset(
            args.train_images,
            args.train_ann,
            image_size=args.image_size,
            transform=train_transform,
            cache_images=cache,
        )
        val_ds = COCOInstanceDataset(
            args.val_images,
            args.val_ann,
            image_size=args.image_size,
            cache_images=cache,
        )
    else:
        if not args.train_labels or not args.val_labels or not args.classes:
            raise SystemExit(
                "--train-labels, --val-labels, and --classes are required for --format yolo"
            )
        class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
        train_ds = YOLOInstanceDataset(
            args.train_images,
            args.train_labels,
            class_names,
            image_size=args.image_size,
            transform=train_transform,
            cache_images=cache,
        )
        val_ds = YOLOInstanceDataset(
            args.val_images,
            args.val_labels,
            class_names,
            image_size=args.image_size,
            cache_images=cache,
        )

    validate_session_split(train_ds.session_ids(), val_ds.session_ids())
    if cache:
        print(
            f"Cached {len(train_ds)} train + {len(val_ds)} val images @ {args.image_size} px "
            f"in {time.perf_counter() - t_load:.1f}s",
            flush=True,
        )

    model = EMOv2InstanceSegmenter(
        num_classes=len(train_ds.class_names),
        backbone_config=emov2_5m_config(),
        class_names=train_ds.class_names,
    )
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        input_size_px=args.image_size,
        num_workers=args.num_workers,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        eval_conf_threshold=args.eval_conf,
        mosaic_prob=0.0 if args.no_augment else args.mosaic_prob,
        close_mosaic_epochs=args.close_mosaic_epochs,
        weights=args.weights,
        resume=args.resume,
    )
    fit(model, train_ds, val_ds, cfg)
    lat = measure_latency(
        model, input_size_px=args.image_size, device=resolve_device(args.device)
    )
    print(
        f"Measured latency on {lat.device} @ {lat.input_size_px} px: "
        f"mean={lat.mean_ms:.1f} ms, p95={lat.p95_ms:.1f} ms ({lat.fps:.2f} FPS)"
    )


if __name__ == "__main__":
    main()
