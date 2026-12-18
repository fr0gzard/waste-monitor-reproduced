"""TACO (Trash Annotations in Context) COCO dataset preparation and batch-disjoint splitting.

Maps TACO's 60 fine-grained litter categories into 6 balanced smart-bin classes
and splits strictly by TACO ``batch_*`` directory (recording session) so no
near-duplicate frames ever leak across train, val, and test splits.

Compatible with:
- Kaggle ``kneroma/tacotrashdataset`` (``data/annotations.json`` + ``batch_1..batch_15``)
- Official ``github.com/pedropro/TACO`` COCO JSON
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

from .data import validate_session_split

# Maps TACO raw category names (and fallback supercategories) into 6 practical
# waste-bin classes with substantial polygon counts across TACO batches.
TACO_DEFAULT_CATEGORY_MAP: dict[str, str] = {
    # Plastic bottles & squeezable containers
    "Clear plastic bottle": "bottle",
    "Other plastic bottle": "bottle",
    "Squeezable tube": "bottle",
    # Metal cans
    "Drink can": "can",
    "Food Can": "can",
    "Aerosol": "can",
    # Cups
    "Disposable plastic cup": "cup",
    "Other plastic cup": "cup",
    "Paper cup": "cup",
    "Foam cup": "cup",
    "Glass cup": "cup",
    # Cartons & paper/cardboard containers
    "Drink carton": "carton",
    "Corrugated carton": "carton",
    "Meal carton": "carton",
    "Egg carton": "carton",
    "Other carton": "carton",
    "Pizza box": "carton",
    "Toilet tube": "carton",
    "Paper bag": "carton",
    # Flexible plastics, wrappers & food containers
    "Single-use carrier bag": "plastic_bag",
    "Polypropylene bag": "plastic_bag",
    "Garbage bag": "plastic_bag",
    "Plastic film": "plastic_bag",
    "Other plastic wrapper": "plastic_bag",
    "Crisp packet": "plastic_bag",
    "Plastic bag & wrapper": "plastic_bag",
    "Six pack rings": "plastic_bag",
    "Disposable food container": "plastic_bag",
    "Foam food container": "plastic_bag",
    "Spread tub": "plastic_bag",
    "Tupperware": "plastic_bag",
    # Glass
    "Glass bottle": "glass",
    "Glass jar": "glass",
    "Broken glass": "glass",
}


@dataclass(frozen=True)
class SplitSummary:
    """Counts and session IDs written for each TACO split."""

    classes: tuple[str, ...]
    train_images: int
    val_images: int
    test_images: int
    train_batches: tuple[str, ...]
    val_batches: tuple[str, ...]
    test_batches: tuple[str, ...]
    class_counts: dict[str, dict[str, int]]


def _extract_batch_id(img_entry: dict) -> str:
    if "session_id" in img_entry and img_entry["session_id"]:
        return str(img_entry["session_id"])
    file_name = str(img_entry["file_name"]).replace("\\", "/")
    parts = [p for p in file_name.split("/") if p]
    if len(parts) > 1:
        return parts[0]
    return Path(file_name).stem.split("_")[0]


def _assign_batches_to_splits(
    batch_counts: Mapping[str, int],
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
) -> tuple[set[str], set[str], set[str]]:
    """Deterministically partition whole batches into disjoint train / val / test sets."""
    if not 0.0 <= val_ratio < 0.5 or not 0.0 <= test_ratio < 0.5:
        raise ValueError("val_ratio and test_ratio must be in [0, 0.5)")
    if val_ratio + test_ratio >= 0.8:
        raise ValueError("val_ratio + test_ratio must leave room for train split")

    batches = sorted(batch_counts.keys())
    if len(batches) < 2:
        raise ValueError(
            f"Need at least 2 distinct batches/sessions for a leak-free split, found {batches}"
        )

    total_imgs = sum(batch_counts.values())
    target_test = int(round(total_imgs * test_ratio))
    target_val = int(round(total_imgs * val_ratio))

    # Sort batches from largest to smallest (deterministic tie-break by name) and
    # fill test -> val -> train greedily while reserving >=1 batch for train.
    ordered = sorted(batches, key=lambda b: (-batch_counts[b], b))
    test_batches: set[str] = set()
    val_batches: set[str] = set()
    train_batches: set[str] = set()

    # Reserve the largest batch for train so train is never empty
    train_batches.add(ordered[0])
    remaining = ordered[1:]

    test_acc = 0
    val_acc = 0
    for b in remaining:
        cnt = batch_counts[b]
        if test_ratio > 0 and (len(test_batches) == 0 or test_acc + cnt <= target_test):
            if len(remaining) >= 2 or val_ratio == 0:
                test_batches.add(b)
                test_acc += cnt
                continue
        if val_ratio > 0 and (len(val_batches) == 0 or val_acc + cnt <= target_val):
            val_batches.add(b)
            val_acc += cnt
            continue
        train_batches.add(b)

    # Edge case: 2 batches with both val & test requested -> assign second to val
    if val_ratio > 0 and not val_batches and test_batches:
        moved = sorted(test_batches)[0]
        test_batches.remove(moved)
        val_batches.add(moved)

    return train_batches, val_batches, test_batches


def split_taco_coco(
    annotations_json: str | Path,
    out_dir: str | Path,
    *,
    category_map: Mapping[str, str] | None = TACO_DEFAULT_CATEGORY_MAP,
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    keep_empty_images: bool = False,
) -> SplitSummary:
    """Filter, remap, and split a TACO COCO JSON into batch-disjoint train/val/test JSONs."""
    with Path(annotations_json).open("r", encoding="utf-8") as f:
        raw = json.load(f)

    raw_cats = sorted(raw["categories"], key=lambda c: c["id"])
    if category_map is not None:
        target_classes = tuple(sorted(set(category_map.values())))
        name_to_new_id = {name: i + 1 for i, name in enumerate(target_classes)}
        old_to_new_id: dict[int, int] = {}
        for cat in raw_cats:
            mapped = category_map.get(cat["name"]) or category_map.get(
                cat.get("supercategory", "")
            )
            if mapped is not None:
                old_to_new_id[cat["id"]] = name_to_new_id[mapped]
    else:
        target_classes = tuple(c["name"] for c in raw_cats)
        old_to_new_id = {c["id"]: i + 1 for i, c in enumerate(raw_cats)}

    new_categories = [
        {"id": i + 1, "name": name, "supercategory": "waste"}
        for i, name in enumerate(target_classes)
    ]

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in raw["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg:
            continue
        new_cid = old_to_new_id.get(ann["category_id"])
        if new_cid is None:
            continue
        copied = dict(ann)
        copied["category_id"] = new_cid
        anns_by_img[ann["image_id"]].append(copied)

    kept_images: list[dict] = []
    batch_counts: Counter[str] = Counter()
    for img in raw["images"]:
        if not keep_empty_images and not anns_by_img[img["id"]]:
            continue
        entry = dict(img)
        batch_id = _extract_batch_id(entry)
        entry["session_id"] = batch_id
        kept_images.append(entry)
        batch_counts[batch_id] += 1

    train_batches, val_batches, test_batches = _assign_batches_to_splits(
        batch_counts, val_ratio=val_ratio, test_ratio=test_ratio
    )
    validate_session_split(train_batches, val_batches, test_batches)

    split_images: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_anns: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    class_counts: dict[str, dict[str, int]] = {
        s: {c: 0 for c in target_classes} for s in ("train", "val", "test")
    }
    id_to_name = {i + 1: name for i, name in enumerate(target_classes)}

    for img in kept_images:
        b = img["session_id"]
        if b in train_batches:
            split = "train"
        elif b in val_batches:
            split = "val"
        else:
            split = "test"
        split_images[split].append(img)
        for ann in anns_by_img[img["id"]]:
            split_anns[split].append(ann)
            class_counts[split][id_to_name[ann["category_id"]]] += 1

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        payload = {
            "info": {
                "description": f"TACO batch-disjoint {split} split (6-class smart-bin mapping)",
                "split_by": "taco_batch",
                "batches": sorted(
                    train_batches
                    if split == "train"
                    else val_batches
                    if split == "val"
                    else test_batches
                ),
            },
            "images": split_images[split],
            "annotations": split_anns[split],
            "categories": new_categories,
        }
        with (dest / f"{split}.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    return SplitSummary(
        classes=target_classes,
        train_images=len(split_images["train"]),
        val_images=len(split_images["val"]),
        test_images=len(split_images["test"]),
        train_batches=tuple(sorted(train_batches)),
        val_batches=tuple(sorted(val_batches)),
        test_batches=tuple(sorted(test_batches)),
        class_counts=class_counts,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remap TACO COCO annotations and create batch-disjoint train/val/test JSONs."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Path to raw TACO annotations.json (e.g. data/taco/annotations.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/taco_splits"),
        help="Output directory for train.json, val.json, and test.json",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument(
        "--all-60-classes",
        action="store_true",
        help="Keep all 60 raw TACO classes instead of the default 6-class bin mapping.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    summary = split_taco_coco(
        args.annotations,
        args.out_dir,
        category_map=None if args.all_60_classes else TACO_DEFAULT_CATEGORY_MAP,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(f"Classes ({len(summary.classes)}): {', '.join(summary.classes)}")
    print(
        f"Train: {summary.train_images} imgs across {len(summary.train_batches)} batches {list(summary.train_batches)}"
    )
    print(
        f"Val:   {summary.val_images} imgs across {len(summary.val_batches)} batches {list(summary.val_batches)}"
    )
    print(
        f"Test:  {summary.test_images} imgs across {len(summary.test_batches)} batches {list(summary.test_batches)}"
    )
    for split in ("train", "val", "test"):
        print(f"  {split} instances: {summary.class_counts[split]}")


if __name__ == "__main__":
    main()
