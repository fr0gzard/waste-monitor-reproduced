"""Real-data dataset contracts, session-split validation, augmentations, and loaders.

Supports:
- ``COCOInstanceDataset``: standard COCO polygon JSON (e.g. TACO, Roboflow, CVAT)
  with optional category remapping into coarse smart-bin classes.
- ``YOLOInstanceDataset``: standard YOLO-seg polygon ``.txt`` annotations.
- ``InstanceAugmenter``: mask- and box-consistent geometric + photometric
  augmentations (flips, rotation, scale/shift, brightness/contrast).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)


@dataclass
class InstanceTarget:
    """Ground-truth instance annotations for a single image."""

    boxes_xyxy: torch.Tensor  # [M, 4] float32 in pixel coordinates
    labels: torch.Tensor  # [M] int64 class IDs in [0, num_classes)
    masks: torch.Tensor  # [M, H, W] float32 binary masks in {0.0, 1.0}
    session_id: str
    image_id: str


@dataclass
class InstanceSample:
    """One (image, target) training/evaluation example."""

    image: torch.Tensor  # [3, H, W] float32 in [0, 1]
    target: InstanceTarget


def collate_instance_batch(
    batch: Sequence[InstanceSample],
) -> tuple[torch.Tensor, list[InstanceTarget]]:
    """Collate variable-instance samples into a batched image tensor + target list."""
    images = torch.stack([sample.image for sample in batch], dim=0)
    targets = [sample.target for sample in batch]
    return images, targets


def validate_session_split(
    train_sessions: Iterable[str],
    val_sessions: Iterable[str],
    test_sessions: Iterable[str] = (),
) -> None:
    """Enforce session/object-instance disjointness across splits.

    Raises ValueError if any recording session appears in more than one split,
    preventing leaky random frame-level splits.
    """
    train_set = set(train_sessions)
    val_set = set(val_sessions)
    test_set = set(test_sessions)

    tv = train_set & val_set
    tt = train_set & test_set
    vt = val_set & test_set
    if tv or tt or vt:
        overlaps = {
            "train_val": sorted(tv),
            "train_test": sorted(tt),
            "val_test": sorted(vt),
        }
        raise ValueError(f"Leaky split detected — overlapping sessions: {overlaps}")


class InstanceAugmenter:
    """Mask- and box-consistent augmentations for instance segmentation training.

    Applies random horizontal/vertical flips, random in-plane rotation and scale
    (helping rotated / overlapping waste generalize), and mild brightness/contrast
    jitter, then recomputes tight bounding boxes directly from the transformed
    binary masks so boxes and masks never drift out of alignment.
    """

    def __init__(
        self,
        *,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.0,
        max_rotate_deg: float = 25.0,
        scale_range: tuple[float, float] = (0.85, 1.15),
        brightness_jitter: float = 0.12,
        contrast_jitter: float = 0.12,
        min_mask_pixels: int = 16,
        seed: int | None = None,
    ) -> None:
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.max_rotate_deg = max_rotate_deg
        self.scale_range = scale_range
        self.brightness_jitter = brightness_jitter
        self.contrast_jitter = contrast_jitter
        self.min_mask_pixels = min_mask_pixels
        self._rng = np.random.default_rng(seed)

    def __call__(self, sample: InstanceSample) -> InstanceSample:
        img = (
            sample.image.numpy().transpose(1, 2, 0).copy()
        )  # [H, W, 3] float32 in [0, 1]
        H, W = img.shape[:2]
        tgt = sample.target
        masks_np = tgt.masks.numpy().copy()  # [M, H, W]
        labels_np = tgt.labels.numpy().copy()

        if self._rng.random() < self.hflip_prob:
            img = img[:, ::-1, :].copy()
            if masks_np.shape[0] > 0:
                masks_np = masks_np[:, :, ::-1].copy()

        if self._rng.random() < self.vflip_prob:
            img = img[::-1, :, :].copy()
            if masks_np.shape[0] > 0:
                masks_np = masks_np[:, ::-1, :].copy()

        angle = (
            float(self._rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
            if self.max_rotate_deg > 0
            else 0.0
        )
        scale = float(self._rng.uniform(self.scale_range[0], self.scale_range[1]))
        if abs(angle) > 1e-3 or abs(scale - 1.0) > 1e-3:
            M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, scale)
            img = cv2.warpAffine(
                img,
                M,
                (W, H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            if masks_np.shape[0] > 0:
                warped = []
                for m in masks_np:
                    warped.append(
                        cv2.warpAffine(
                            m, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0.0
                        )
                    )
                masks_np = np.stack(warped, axis=0)

        if self.contrast_jitter > 0 or self.brightness_jitter > 0:
            contrast = 1.0 + float(
                self._rng.uniform(-self.contrast_jitter, self.contrast_jitter)
            )
            brightness = float(
                self._rng.uniform(-self.brightness_jitter, self.brightness_jitter)
            )
            mean_val = float(img.mean())
            img = np.clip((img - mean_val) * contrast + mean_val + brightness, 0.0, 1.0)

        kept_boxes: list[list[float]] = []
        kept_labels: list[int] = []
        kept_masks: list[np.ndarray] = []
        for m, lbl in zip(masks_np, labels_np):
            ys, xs = np.nonzero(m > 0.5)
            if ys.size < self.min_mask_pixels:
                continue
            kept_boxes.append(
                [
                    float(xs.min()),
                    float(ys.min()),
                    float(xs.max() + 1),
                    float(ys.max() + 1),
                ]
            )
            kept_labels.append(int(lbl))
            kept_masks.append((m > 0.5).astype(np.float32))

        if kept_boxes:
            boxes_t = torch.tensor(kept_boxes, dtype=torch.float32)
            labels_t = torch.tensor(kept_labels, dtype=torch.long)
            masks_t = torch.from_numpy(np.stack(kept_masks, axis=0))
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)
            masks_t = torch.zeros((0, H, W), dtype=torch.float32)

        return InstanceSample(
            image=torch.from_numpy(img.transpose(2, 0, 1)).contiguous().float(),
            target=InstanceTarget(
                boxes_xyxy=boxes_t,
                labels=labels_t,
                masks=masks_t,
                session_id=tgt.session_id,
                image_id=tgt.image_id,
            ),
        )


def _load_and_letterbox_cv2(
    img_path: Path, target_size: int, letterbox: bool
) -> tuple[np.ndarray, int, int, float, int, int]:
    """Fast OpenCV decode + optional aspect-preserving letterbox to uint8 RGB."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        pil_img = Image.open(img_path).convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = rgb.shape[:2]
    if not letterbox:
        resized = cv2.resize(
            rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR
        )
        return resized, orig_w, orig_h, 0.0, 0, 0

    scale = target_size / float(max(orig_w, orig_h))
    nw = max(1, int(round(orig_w * scale)))
    nh = max(1, int(round(orig_h * scale)))
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, orig_w, orig_h, scale, pad_x, pad_y


class COCOInstanceDataset(Dataset[InstanceSample]):
    """COCO-format polygon instance-segmentation dataset (TACO, Roboflow, CVAT).

    Expects a standard COCO JSON file with ``images``, ``annotations`` (polygon
    ``segmentation``), and ``categories``.

    Args:
        images_dir: Directory containing the referenced image files.
        annotations_json: Path to the COCO annotations JSON file.
        image_size: Square input resolution (default ``416``).
        letterbox: Preserve aspect ratio with padding (recommended) vs. stretch.
        category_map: Optional mapping from raw COCO category name (or
            supercategory) to a target class name (e.g. grouping TACO's 60
            labels into a small set of bin classes). Categories not in
            ``category_map`` are skipped when the map is provided.
        transform: Optional callable applied to each ``InstanceSample``.
        cache_images: When ``True``, decodes and resizes each image once into
            compact uint8 RAM (~0.5 MB/img @ 416 px) to avoid repeated disk
            JPEG decoding every epoch.
    """

    def __init__(
        self,
        images_dir: str | Path,
        annotations_json: str | Path,
        *,
        image_size: int = 416,
        letterbox: bool = True,
        category_map: Mapping[str, str] | None = None,
        transform: Callable[[InstanceSample], InstanceSample] | None = None,
        cache_images: bool = False,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.letterbox = letterbox
        self.transform = transform
        self.cache_images = cache_images
        self._cache: dict[int, tuple[np.ndarray, int, int, float, int, int]] = {}

        with Path(annotations_json).open("r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = sorted(coco["categories"], key=lambda c: c["id"])
        # Roboflow COCO exports insert a dummy root category with
        # supercategory == "none" and zero annotations. Drop unused root
        # placeholders so they never add a 0.0 AP ghost class.
        used_cat_ids = {
            ann["category_id"]
            for ann in coco["annotations"]
            if not ann.get("iscrowd", 0)
        }
        filtered_categories = [
            c
            for c in categories
            if not (
                str(c.get("supercategory", "")).lower() == "none"
                and c["id"] not in used_cat_ids
            )
        ]
        if filtered_categories:
            categories = filtered_categories

        if category_map is not None:
            target_names = sorted(set(category_map.values()))
            self.class_names = tuple(target_names)
            name_to_idx = {name: i for i, name in enumerate(self.class_names)}
            self._cat_to_idx: dict[int, int] = {}
            for cat in categories:
                mapped = category_map.get(cat["name"]) or category_map.get(
                    cat.get("supercategory", "")
                )
                if mapped is not None:
                    self._cat_to_idx[cat["id"]] = name_to_idx[mapped]
        else:
            self.class_names = tuple(c["name"] for c in categories)
            self._cat_to_idx = {c["id"]: i for i, c in enumerate(categories)}

        self._images = list(coco["images"])
        self._anns_by_img: dict[int, list[dict]] = {
            img["id"]: [] for img in self._images
        }
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            if (
                ann["image_id"] in self._anns_by_img
                and ann["category_id"] in self._cat_to_idx
            ):
                self._anns_by_img[ann["image_id"]].append(ann)

        if self.cache_images:
            self.warm_cache()

    def warm_cache(self) -> None:
        """Pre-decode and resize all images in parallel into compact uint8 memory."""
        missing = [i for i in range(len(self._images)) if i not in self._cache]
        if not missing:
            return
        workers = min(8, max(1, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, item in zip(missing, pool.map(self._load_resized, missing)):
                self._cache[idx] = item

    def _load_resized(
        self, idx: int
    ) -> tuple[np.ndarray, int, int, float, int, int]:
        meta = self._images[idx]
        img_path = self.images_dir / meta["file_name"]
        return _load_and_letterbox_cv2(img_path, self.image_size, self.letterbox)

    def __len__(self) -> int:
        return len(self._images)

    def session_ids(self) -> list[str]:
        return [
            str(
                img.get(
                    "session_id",
                    Path(img["file_name"]).parent.name or Path(img["file_name"]).stem,
                )
            )
            for img in self._images
        ]

    def __getitem__(self, idx: int) -> InstanceSample:
        meta = self._images[idx]
        S = self.image_size
        if idx in self._cache:
            img_u8, orig_w, orig_h, scale, pad_x, pad_y = self._cache[idx]
        else:
            img_u8, orig_w, orig_h, scale, pad_x, pad_y = self._load_resized(idx)
            if self.cache_images:
                self._cache[idx] = (img_u8, orig_w, orig_h, scale, pad_x, pad_y)

        img_np = img_u8.astype(np.float32) / 255.0
        if self.letterbox:
            sx = sy = scale
        else:
            sx = S / float(orig_w)
            sy = S / float(orig_h)

        boxes: list[list[float]] = []
        labels: list[int] = []
        masks: list[np.ndarray] = []

        for ann in self._anns_by_img[meta["id"]]:
            seg = ann.get("segmentation")
            if not isinstance(seg, list) or not seg:
                continue
            mask = np.zeros((S, S), dtype=np.uint8)
            for poly in seg:
                if len(poly) < 6:
                    continue
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] = pts[:, 0] * sx + pad_x
                pts[:, 1] = pts[:, 1] * sy + pad_y
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
            ys_m, xs_m = np.nonzero(mask)
            if ys_m.size == 0:
                continue
            boxes.append(
                [
                    float(xs_m.min()),
                    float(ys_m.min()),
                    float(xs_m.max() + 1),
                    float(ys_m.max() + 1),
                ]
            )
            labels.append(self._cat_to_idx[ann["category_id"]])
            masks.append(mask.astype(np.float32))

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.long)
            masks_t = torch.from_numpy(np.stack(masks, axis=0))
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)
            masks_t = torch.zeros((0, S, S), dtype=torch.float32)

        session_id = str(
            meta.get(
                "session_id",
                Path(meta["file_name"]).parent.name or Path(meta["file_name"]).stem,
            )
        )
        sample = InstanceSample(
            image=torch.from_numpy(img_np.transpose(2, 0, 1)).contiguous(),
            target=InstanceTarget(
                boxes_xyxy=boxes_t,
                labels=labels_t,
                masks=masks_t,
                session_id=session_id,
                image_id=str(meta["id"]),
            ),
        )
        return self.transform(sample) if self.transform is not None else sample


class YOLOInstanceDataset(Dataset[InstanceSample]):
    """YOLO-seg polygon instance-segmentation dataset.

    Each image ``<name>.jpg`` pairs with ``<name>.txt`` where every non-empty
    line has normalized polygon coordinates::

        <class_id> x1 y1 x2 y2 x3 y3 ...

    Session IDs are inferred from each image's parent subdirectory name (relative
    to ``images_dir``) when present, or the filename stem prefix before ``_``.
    """

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        class_names: Sequence[str],
        *,
        image_size: int = 416,
        letterbox: bool = True,
        transform: Callable[[InstanceSample], InstanceSample] | None = None,
        cache_images: bool = False,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.class_names = tuple(class_names)
        self.image_size = image_size
        self.letterbox = letterbox
        self.transform = transform
        self.cache_images = cache_images
        self._cache: dict[int, tuple[np.ndarray, int, int, float, int, int]] = {}

        self._image_paths = sorted(
            p
            for p in self.images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self._image_paths:
            raise FileNotFoundError(f"No images found under {self.images_dir}")

        if self.cache_images:
            self.warm_cache()

    def warm_cache(self) -> None:
        missing = [i for i in range(len(self._image_paths)) if i not in self._cache]
        if not missing:
            return
        workers = min(8, max(1, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, item in zip(missing, pool.map(self._load_resized, missing)):
                self._cache[idx] = item

    def _load_resized(
        self, idx: int
    ) -> tuple[np.ndarray, int, int, float, int, int]:
        return _load_and_letterbox_cv2(
            self._image_paths[idx], self.image_size, self.letterbox
        )

    def __len__(self) -> int:
        return len(self._image_paths)

    def _session_for_path(self, img_path: Path) -> str:
        rel = img_path.relative_to(self.images_dir)
        if len(rel.parts) > 1:
            return rel.parts[0]
        return img_path.stem.split("_")[0]

    def session_ids(self) -> list[str]:
        return [self._session_for_path(p) for p in self._image_paths]

    def __getitem__(self, idx: int) -> InstanceSample:
        img_path = self._image_paths[idx]
        rel = img_path.relative_to(self.images_dir)
        label_path = (self.labels_dir / rel).with_suffix(".txt")

        S = self.image_size
        if idx in self._cache:
            img_u8, orig_w, orig_h, scale, pad_x, pad_y = self._cache[idx]
        else:
            img_u8, orig_w, orig_h, scale, pad_x, pad_y = self._load_resized(idx)
            if self.cache_images:
                self._cache[idx] = (img_u8, orig_w, orig_h, scale, pad_x, pad_y)

        img_np = img_u8.astype(np.float32) / 255.0
        if self.letterbox:
            eff_w = orig_w * scale
            eff_h = orig_h * scale
        else:
            eff_w = float(S)
            eff_h = float(S)

        boxes: list[list[float]] = []
        labels: list[int] = []
        masks: list[np.ndarray] = []

        if label_path.exists():
            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    continue
                cls_id = int(float(parts[0]))
                if not 0 <= cls_id < len(self.class_names):
                    continue
                coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32)
                pts = coords.reshape(-1, 2)
                pts[:, 0] = pts[:, 0] * eff_w + pad_x
                pts[:, 1] = pts[:, 1] * eff_h + pad_y

                mask = np.zeros((S, S), dtype=np.uint8)
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
                ys_m, xs_m = np.nonzero(mask)
                if ys_m.size == 0:
                    continue
                boxes.append(
                    [
                        float(xs_m.min()),
                        float(ys_m.min()),
                        float(xs_m.max() + 1),
                        float(ys_m.max() + 1),
                    ]
                )
                labels.append(cls_id)
                masks.append(mask.astype(np.float32))

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.long)
            masks_t = torch.from_numpy(np.stack(masks, axis=0))
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)
            masks_t = torch.zeros((0, S, S), dtype=torch.float32)

        sample = InstanceSample(
            image=torch.from_numpy(img_np.transpose(2, 0, 1)).contiguous(),
            target=InstanceTarget(
                boxes_xyxy=boxes_t,
                labels=labels_t,
                masks=masks_t,
                session_id=self._session_for_path(img_path),
                image_id=rel.as_posix(),
            ),
        )
        return self.transform(sample) if self.transform is not None else sample


class MosaicDataset(Dataset[InstanceSample]):
    """4-tile mask-safe Mosaic augmentation wrapper for instance segmentation.

    Stitches 4 random samples from ``base_dataset`` into a single ``S x S``
    mosaic with a random split point ``(xc, yc)``, resizing each tile's image
    and binary masks cleanly into its quadrant and recomputing tight bounding
    boxes directly from the placed masks.
    """

    def __init__(
        self,
        base_dataset: Dataset[InstanceSample],
        *,
        mosaic_prob: float = 0.5,
        min_mask_pixels: int = 16,
        seed: int | None = None,
    ) -> None:
        if not 0.0 <= mosaic_prob <= 1.0:
            raise ValueError("mosaic_prob must be in [0, 1]")
        self.base_dataset = base_dataset
        self.mosaic_prob = mosaic_prob
        self.min_mask_pixels = min_mask_pixels
        self._rng = np.random.default_rng(seed)
        if hasattr(base_dataset, "class_names"):
            self.class_names = base_dataset.class_names  # type: ignore[attr-defined]

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore[arg-type]

    def session_ids(self) -> list[str]:
        if hasattr(self.base_dataset, "session_ids"):
            return self.base_dataset.session_ids()  # type: ignore[attr-defined]
        return []

    def __getitem__(self, idx: int) -> InstanceSample:
        n = len(self)
        if n < 4 or self.mosaic_prob <= 0.0 or self._rng.random() >= self.mosaic_prob:
            return self.base_dataset[idx]

        other_idxs = self._rng.integers(0, n, size=3).tolist()
        samples = [self.base_dataset[i] for i in [idx, *other_idxs]]
        S = int(samples[0].image.shape[-1])

        xc = int(self._rng.integers(S // 4, (3 * S) // 4 + 1))
        yc = int(self._rng.integers(S // 4, (3 * S) // 4 + 1))
        quads = [
            (0, 0, xc, yc),
            (xc, 0, S, yc),
            (0, yc, xc, S),
            (xc, yc, S, S),
        ]

        canvas = np.full((S, S, 3), 114.0 / 255.0, dtype=np.float32)
        all_boxes: list[list[float]] = []
        all_labels: list[int] = []
        all_masks: list[np.ndarray] = []

        for sample, (qx1, qy1, qx2, qy2) in zip(samples, quads):
            qw, qh = qx2 - qx1, qy2 - qy1
            if qw <= 0 or qh <= 0:
                continue
            img_np = sample.image.numpy().transpose(1, 2, 0)
            tile_img = cv2.resize(img_np, (qw, qh), interpolation=cv2.INTER_LINEAR)
            canvas[qy1:qy2, qx1:qx2] = tile_img

            tgt = sample.target
            for m_t, lbl in zip(tgt.masks.numpy(), tgt.labels.tolist()):
                m_small = cv2.resize(
                    m_t, (qw, qh), interpolation=cv2.INTER_NEAREST
                )
                if (m_small > 0.5).sum() < self.min_mask_pixels:
                    continue
                full_m = np.zeros((S, S), dtype=np.float32)
                full_m[qy1:qy2, qx1:qx2] = (m_small > 0.5).astype(np.float32)
                ys, xs = np.nonzero(full_m > 0.5)
                if ys.size < self.min_mask_pixels:
                    continue
                all_boxes.append(
                    [
                        float(xs.min()),
                        float(ys.min()),
                        float(xs.max() + 1),
                        float(ys.max() + 1),
                    ]
                )
                all_labels.append(int(lbl))
                all_masks.append(full_m)

        if all_boxes:
            boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
            labels_t = torch.tensor(all_labels, dtype=torch.long)
            masks_t = torch.from_numpy(np.stack(all_masks, axis=0))
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)
            masks_t = torch.zeros((0, S, S), dtype=torch.float32)

        return InstanceSample(
            image=torch.from_numpy(canvas.transpose(2, 0, 1)).contiguous(),
            target=InstanceTarget(
                boxes_xyxy=boxes_t,
                labels=labels_t,
                masks=masks_t,
                session_id=samples[0].target.session_id,
                image_id=f"mosaic_{samples[0].target.image_id}",
            ),
        )
