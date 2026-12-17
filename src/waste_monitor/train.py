"""GPU/CUDA-ready training loop and CLI for EMOv2-5M on real COCO/YOLO-seg datasets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from .data import (
    COCOInstanceDataset,
    InstanceAugmenter,
    InstanceSample,
    YOLOInstanceDataset,
    collate_instance_batch,
    validate_session_split,
)
from .losses import InstanceSegmentationLoss
from .metrics import DetectionMetrics, evaluate_predictions, measure_latency
from .models import EMOv2InstanceSegmenter, emov2_5m_config


@dataclass
class TrainConfig:
    """Hyperparameters and runtime settings for training."""

    epochs: int = 50
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    input_size_px: int = 416
    grad_clip_norm: float = 5.0
    device: str = "auto"  # "auto", "cuda", or "cpu"
    use_amp: bool = True
    seed: int = 42
    num_workers: int = 0
    checkpoint_dir: str | None = None
    eval_conf_threshold: float = 0.25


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


@torch.no_grad()
def evaluate_model(
    model: EMOv2InstanceSegmenter,
    loader: DataLoader[InstanceSample],
    criterion: InstanceSegmentationLoss,
    *,
    device: torch.device,
    epoch: int,
    conf_threshold: float = 0.25,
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
        all_preds.extend(preds)
        all_targets.extend(targets)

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
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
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
    device: str | torch.device = "cpu",
) -> dict:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload


def fit(
    model: EMOv2InstanceSegmenter,
    train_dataset: Dataset[InstanceSample],
    val_dataset: Dataset[InstanceSample],
    config: TrainConfig,
    *,
    verbose: bool = True,
) -> list[EpochStats]:
    """Run full train/eval loop with AdamW + cosine annealing and best-mask checkpointing."""
    seed_everything(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_instance_batch,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_instance_batch,
        pin_memory=device.type == "cuda",
    )

    criterion = InstanceSegmentationLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1)
    )

    history: list[EpochStats] = []
    best_mask_map50 = -1.0

    for epoch in range(1, config.epochs + 1):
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
        if verbose:
            print(
                f"Epoch {epoch:03d}/{config.epochs:03d} | "
                f"train_loss={stats.total_loss:.4f} | "
                f"val_loss={val_stats.total_loss:.4f} | "
                f"box_mAP50={val_metrics.box_map50:.3f} | "
                f"mask_mAP50={val_metrics.mask_map50:.3f}",
                flush=True,
            )

        if config.checkpoint_dir is not None:
            ckpt_dir = Path(config.checkpoint_dir)
            extra = {
                "val_loss": val_stats.total_loss,
                "box_map50": val_metrics.box_map50,
                "mask_map50": val_metrics.mask_map50,
            }
            save_checkpoint(
                ckpt_dir / "last.pt", model, optimizer, epoch, config, extra=extra
            )
            if val_metrics.mask_map50 >= best_mask_map50:
                best_mask_map50 = val_metrics.mask_map50
                save_checkpoint(
                    ckpt_dir / "best.pt", model, optimizer, epoch, config, extra=extra
                )

    return history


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
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint-dir", type=str, default="models/emov2_5m_run")
    parser.add_argument("--no-augment", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    train_transform = None if args.no_augment else InstanceAugmenter()

    if args.format == "coco":
        if not args.train_ann or not args.val_ann:
            raise SystemExit("--train-ann and --val-ann are required for --format coco")
        train_ds = COCOInstanceDataset(
            args.train_images,
            args.train_ann,
            image_size=args.image_size,
            transform=train_transform,
        )
        val_ds = COCOInstanceDataset(
            args.val_images,
            args.val_ann,
            image_size=args.image_size,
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
        )
        val_ds = YOLOInstanceDataset(
            args.val_images,
            args.val_labels,
            class_names,
            image_size=args.image_size,
        )

    validate_session_split(train_ds.session_ids(), val_ds.session_ids())

    model = EMOv2InstanceSegmenter(
        num_classes=len(train_ds.class_names),
        backbone_config=emov2_5m_config(),
        class_names=train_ds.class_names,
    )
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        input_size_px=args.image_size,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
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
