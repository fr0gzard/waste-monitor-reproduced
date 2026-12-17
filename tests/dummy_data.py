"""Test-only synthetic instance fixtures (never shipped in src/waste_monitor)."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from waste_monitor.data import InstanceSample, InstanceTarget

TEST_CLASSES: tuple[str, ...] = ("bottle", "can", "cup", "box")


class DummyInstanceDataset(Dataset[InstanceSample]):
    """Minimal geometric dummy dataset used solely inside unit tests."""

    def __init__(
        self,
        num_samples: int = 8,
        *,
        image_size: int = 128,
        seed: int = 0,
        session_prefix: str = "test_train",
        num_sessions: int = 2,
        class_names: Sequence[str] = TEST_CLASSES,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.seed = seed
        self.session_prefix = session_prefix
        self.num_sessions = max(1, num_sessions)
        self.class_names = tuple(class_names)

    def __len__(self) -> int:
        return self.num_samples

    def session_ids(self) -> list[str]:
        return [
            f"{self.session_prefix}_s{i % self.num_sessions:02d}"
            for i in range(self.num_samples)
        ]

    def __getitem__(self, idx: int) -> InstanceSample:
        rng = np.random.default_rng(self.seed * 100_003 + idx)
        S = self.image_size
        img = np.full((S, S, 3), 0.2, dtype=np.float32)

        boxes: list[list[float]] = []
        labels: list[int] = []
        masks: list[np.ndarray] = []

        num_objs = int(rng.integers(1, 3))
        colors = [
            (0.2, 0.5, 0.9),
            (0.9, 0.2, 0.2),
            (0.2, 0.8, 0.3),
            (0.8, 0.6, 0.3),
        ]
        for k in range(num_objs):
            cls_id = int(rng.integers(0, len(self.class_names)))
            w = int(rng.integers(S // 5, S // 3))
            h = int(rng.integers(S // 5, S // 3))
            x1 = int(rng.integers(6, max(7, S - w - 6)))
            y1 = int(rng.integers(6, max(7, S - h - 6)))
            x2, y2 = x1 + w, y1 + h

            mask = np.zeros((S, S), dtype=np.uint8)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 1, -1)
            img[mask == 1] = colors[cls_id % len(colors)]
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            labels.append(cls_id)
            masks.append(mask.astype(np.float32))

        img_t = torch.from_numpy(img.transpose(2, 0, 1)).contiguous()
        session_id = f"{self.session_prefix}_s{idx % self.num_sessions:02d}"
        return InstanceSample(
            image=img_t,
            target=InstanceTarget(
                boxes_xyxy=torch.tensor(boxes, dtype=torch.float32),
                labels=torch.tensor(labels, dtype=torch.long),
                masks=torch.from_numpy(np.stack(masks, axis=0)),
                session_id=session_id,
                image_id=f"{self.session_prefix}_{idx:04d}",
            ),
        )
