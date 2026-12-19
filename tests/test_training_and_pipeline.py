import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from dummy_data import DummyInstanceDataset, TEST_CLASSES
from waste_monitor import (
    BoTSORTTracker,
    COCOInstanceDataset,
    EMOv2Config,
    EMOv2InstanceSegmenter,
    EventFuser,
    FrameDetections,
    InstanceAugmenter,
    InstanceSegmentationLoss,
    IoUTracker,
    MosaicDataset,
    SensorReading,
    WasteEvent,
    WasteMonitorPipeline,
    YOLOInstanceDataset,
    collate_instance_batch,
    evaluate_event_accuracy,
    evaluate_predictions,
    mask_nms,
    split_taco_coco,
    validate_session_split,
)
from waste_monitor.export_onnx import EMOv2OnnxExportWrapper
from waste_monitor.train import (
    TrainConfig,
    fit,
    load_checkpoint,
    load_pretrained_weights,
    save_checkpoint,
)


def _tiny_emov2_config() -> EMOv2Config:
    """Fast scaled-down EMOv2 config for rapid CPU unit tests."""
    return EMOv2Config(
        name="EMOv2-TestTiny",
        stem_dim=16,
        depths=(1, 1, 2, 1),
        embed_dims=(16, 24, 32, 48),
        exp_ratios=(2.0, 2.0, 2.0, 2.0),
        dim_heads=(8, 8, 16, 16),
        dw_kernel_sizes=(3, 3, 3, 3),
        attn_stages=(False, False, True, True),
        window_size=4,
    )


class TrainingAndPipelineTests(unittest.TestCase):
    def test_validate_session_split_rejects_overlap(self) -> None:
        validate_session_split(["s1", "s2"], ["s3"], ["s4"])
        with self.assertRaises(ValueError):
            validate_session_split(["s1", "s2"], ["s2", "s3"])

    def test_mask_nms_keeps_crossed_objects_and_drops_duplicate(self) -> None:
        # Mask 0: diagonal '\', Mask 1: near-duplicate of '\', Mask 2: opposite diagonal '/'
        m0 = torch.zeros((32, 32), dtype=torch.bool)
        m1 = torch.zeros((32, 32), dtype=torch.bool)
        m2 = torch.zeros((32, 32), dtype=torch.bool)
        for i in range(4, 28):
            m0[i, max(0, i - 1) : min(32, i + 2)] = True
            m1[i, max(0, i - 1) : min(32, i + 2)] = True
            m2[i, max(0, 31 - i - 1) : min(32, 31 - i + 2)] = True
        m1[4, 4] = False

        masks = torch.stack([m0, m1, m2], dim=0)
        scores = torch.tensor([0.9, 0.7, 0.8])
        class_ids = torch.tensor([0, 0, 0])

        keep = mask_nms(masks, scores, class_ids, iou_threshold=0.5)
        self.assertEqual(keep.tolist(), [0, 2])

    def test_instance_augmenter_keeps_boxes_aligned_with_masks(self) -> None:
        ds = DummyInstanceDataset(num_samples=2, image_size=128, seed=5)
        aug = InstanceAugmenter(
            hflip_prob=1.0, max_rotate_deg=20.0, scale_range=(0.9, 1.1), seed=42
        )
        out = aug(ds[0])
        self.assertEqual(tuple(out.image.shape), (3, 128, 128))
        self.assertGreaterEqual(float(out.image.min()), 0.0)
        self.assertLessEqual(float(out.image.max()), 1.0)
        for box, mask in zip(out.target.boxes_xyxy, out.target.masks):
            ys, xs = torch.nonzero(mask > 0.5, as_tuple=True)
            self.assertAlmostEqual(float(box[0]), float(xs.min()))
            self.assertAlmostEqual(float(box[1]), float(ys.min()))
            self.assertAlmostEqual(float(box[2]), float(xs.max() + 1))
            self.assertAlmostEqual(float(box[3]), float(ys.max() + 1))

    def test_mosaic_dataset_stitches_four_tiles_with_aligned_masks(self) -> None:
        base = DummyInstanceDataset(num_samples=6, image_size=128, seed=9)
        mosaic = MosaicDataset(base, mosaic_prob=1.0, seed=12)
        sample = mosaic[0]
        self.assertEqual(tuple(sample.image.shape), (3, 128, 128))
        self.assertGreaterEqual(sample.target.boxes_xyxy.shape[0], 4)
        for box, mask in zip(sample.target.boxes_xyxy, sample.target.masks):
            ys, xs = torch.nonzero(mask > 0.5, as_tuple=True)
            self.assertAlmostEqual(float(box[0]), float(xs.min()))
            self.assertAlmostEqual(float(box[1]), float(ys.min()))
            self.assertAlmostEqual(float(box[2]), float(xs.max() + 1))
            self.assertAlmostEqual(float(box[3]), float(ys.max() + 1))

    def test_yolo_and_coco_loaders_parse_polygons(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img_dir = root / "images" / "session_a"
            lbl_dir = root / "labels" / "session_a"
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)

            img_path = img_dir / "frame01.png"
            Image.new("RGB", (200, 100), (120, 120, 120)).save(img_path)
            # Normalized square polygon covering center half of image
            (lbl_dir / "frame01.txt").write_text(
                "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n", encoding="utf-8"
            )

            yolo_ds = YOLOInstanceDataset(
                root / "images", root / "labels", class_names=("bottle",), image_size=128
            )
            self.assertEqual(yolo_ds.session_ids(), ["session_a"])
            sample = yolo_ds[0]
            self.assertEqual(tuple(sample.image.shape), (3, 128, 128))
            self.assertEqual(sample.target.boxes_xyxy.shape, (1, 4))
            self.assertGreater(float(sample.target.masks.sum()), 100.0)

            # Equivalent COCO polygon JSON with category_map remapping
            coco_json = root / "ann.json"
            coco_payload = {
                "images": [
                    {
                        "id": 1,
                        "file_name": "session_a/frame01.png",
                        "width": 200,
                        "height": 100,
                        "session_id": "session_a",
                    }
                ],
                "categories": [
                    {"id": 10, "name": "Clear plastic bottle", "supercategory": "Bottle"}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 10,
                        "iscrowd": 0,
                        "segmentation": [[50, 25, 150, 25, 150, 75, 50, 75]],
                    }
                ],
            }
            coco_json.write_text(json.dumps(coco_payload), encoding="utf-8")
            coco_ds = COCOInstanceDataset(
                root / "images",
                coco_json,
                image_size=128,
                category_map={"Clear plastic bottle": "bottle"},
            )
            self.assertEqual(coco_ds.class_names, ("bottle",))
            coco_sample = coco_ds[0]
            self.assertEqual(coco_sample.target.boxes_xyxy.shape, (1, 4))
            self.assertGreater(float(coco_sample.target.masks.sum()), 100.0)

    def test_training_step_decreases_loss_on_dummy_batch(self) -> None:
        torch.manual_seed(0)
        ds = DummyInstanceDataset(num_samples=2, image_size=128, seed=7)
        images, targets = collate_instance_batch([ds[0], ds[1]])

        model = EMOv2InstanceSegmenter(
            num_classes=len(TEST_CLASSES),
            backbone_config=_tiny_emov2_config(),
            fpn_channels=32,
            num_protos=8,
            class_names=TEST_CLASSES,
        )
        criterion = InstanceSegmentationLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

        losses: list[float] = []
        for _ in range(6):
            optimizer.zero_grad(set_to_none=True)
            out = model(images)
            breakdown = criterion(out, targets)
            self.assertTrue(torch.isfinite(breakdown.total))
            self.assertGreater(breakdown.num_positives, 0)
            breakdown.total.backward()
            optimizer.step()
            losses.append(float(breakdown.total.item()))

        self.assertGreater(breakdown.num_positives, 0)
        self.assertGreater(breakdown.o2o_loss, 0.0)
        self.assertLess(losses[-1], losses[0])

    def test_botsort_temporal_smoothing_and_occlusion_recovery(self) -> None:
        tracker = BoTSORTTracker(
            class_names=("baut", "mur", "paku"),
            high_conf_threshold=0.5,
            low_conf_threshold=0.15,
            iou_threshold=0.2,
            smoothing_window=5,
        )
        mask = torch.ones((1, 64, 64), dtype=torch.bool)
        frame = torch.full((3, 64, 64), 0.4)

        def _det(box, score, cls_id):
            return FrameDetections(
                boxes_xyxy=torch.tensor([box], dtype=torch.float32),
                scores=torch.tensor([score], dtype=torch.float32),
                class_ids=torch.tensor([cls_id], dtype=torch.long),
                masks=mask,
                mask_probs=mask.float(),
            )

        # Frames 1-3: consistent high-confidence 'baut' moving right
        t1 = tracker.update(_det([10, 10, 30, 30], 0.90, 0), 1.0, frame)
        t2 = tracker.update(_det([13, 10, 33, 30], 0.88, 0), 1.1, frame)
        t3 = tracker.update(_det([16, 10, 36, 30], 0.92, 0), 1.2, frame)
        self.assertEqual(t1[0].track_id, t2[0].track_id)
        self.assertEqual(t2[0].track_id, t3[0].track_id)
        self.assertEqual(t3[0].label, "baut")

        # Frame 4: low-confidence occluded detection with a 1-frame label flicker ('mur')
        # Stage-2 association recovers the track AND temporal smoothing keeps 'baut'!
        t4 = tracker.update(_det([19, 10, 39, 30], 0.30, 1), 1.3, frame)
        self.assertEqual(len(t4), 1)
        self.assertEqual(t4[0].track_id, t1[0].track_id)
        self.assertEqual(t4[0].label, "baut")

    def test_checkpoint_save_and_load_roundtrip(self) -> None:
        model = EMOv2InstanceSegmenter(
            num_classes=4,
            backbone_config=_tiny_emov2_config(),
            fpn_channels=32,
            num_protos=8,
            class_names=TEST_CLASSES,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        cfg = TrainConfig(epochs=1, batch_size=2, input_size_px=128, device="cpu")

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = save_checkpoint(Path(tmpdir) / "test.pt", model, optimizer, 1, cfg)
            reloaded = EMOv2InstanceSegmenter(
                num_classes=4,
                backbone_config=_tiny_emov2_config(),
                fpn_channels=32,
                num_protos=8,
                class_names=TEST_CLASSES,
            )
            payload = load_checkpoint(ckpt, reloaded)
            self.assertEqual(payload["epoch"], 1)
            for p1, p2 in zip(model.parameters(), reloaded.parameters()):
                self.assertTrue(torch.equal(p1, p2))

    def test_tracker_maintains_id_and_prunes_stale_tracks(self) -> None:
        tracker = IoUTracker(
            class_names=TEST_CLASSES, iou_threshold=0.3, max_missed_frames=1
        )
        mask = torch.ones((1, 64, 64), dtype=torch.bool)
        det1 = FrameDetections(
            boxes_xyxy=torch.tensor([[10.0, 10.0, 40.0, 40.0]]),
            scores=torch.tensor([0.9]),
            class_ids=torch.tensor([0]),
            masks=mask,
            mask_probs=mask.float(),
        )
        det2 = FrameDetections(
            boxes_xyxy=torch.tensor([[12.0, 11.0, 42.0, 41.0]]),
            scores=torch.tensor([0.85]),
            class_ids=torch.tensor([0]),
            masks=mask,
            mask_probs=mask.float(),
        )
        empty = FrameDetections(
            boxes_xyxy=torch.zeros((0, 4)),
            scores=torch.zeros((0,)),
            class_ids=torch.zeros((0,), dtype=torch.long),
            masks=torch.zeros((0, 64, 64), dtype=torch.bool),
            mask_probs=torch.zeros((0, 64, 64)),
        )

        t1 = tracker.update(det1, timestamp_s=1.0)
        t2 = tracker.update(det2, timestamp_s=1.5)
        self.assertEqual(t1[0].track_id, t2[0].track_id)
        self.assertEqual(t2[0].hits, 2)

        tracker.update(empty, timestamp_s=2.0)
        tracker.update(empty, timestamp_s=2.5)
        t3 = tracker.update(det1, timestamp_s=3.0)
        self.assertNotEqual(t3[0].track_id, t1[0].track_id)

    def test_evaluate_predictions_perfect_match_is_one(self) -> None:
        ds = DummyInstanceDataset(num_samples=2, image_size=128, seed=11)
        targets = [ds[0].target, ds[1].target]
        perfect_preds = [
            FrameDetections(
                boxes_xyxy=t.boxes_xyxy,
                scores=torch.ones(t.labels.shape[0]),
                class_ids=t.labels,
                masks=t.masks > 0.5,
                mask_probs=t.masks,
            )
            for t in targets
        ]
        metrics = evaluate_predictions(perfect_preds, targets, TEST_CLASSES)
        self.assertAlmostEqual(metrics.box_map50, 1.0, places=4)
        self.assertAlmostEqual(metrics.box_map50_95, 1.0, places=4)
        self.assertAlmostEqual(metrics.mask_map50, 1.0, places=4)
        self.assertAlmostEqual(metrics.mask_map50_95, 1.0, places=4)

    def test_pipeline_and_event_accuracy(self) -> None:
        model = EMOv2InstanceSegmenter(
            num_classes=len(TEST_CLASSES),
            backbone_config=_tiny_emov2_config(),
            fpn_channels=32,
            num_protos=8,
            class_names=TEST_CLASSES,
        )
        pipeline = WasteMonitorPipeline(
            model=model,
            tracker=IoUTracker(class_names=TEST_CLASSES),
            fuser=EventFuser(min_weight_delta_g=5.0, max_time_gap_s=2.0),
            device="cpu",
            conf_threshold=0.001,
            max_detections=3,
        )
        ds = DummyInstanceDataset(num_samples=1, image_size=128, seed=3)
        img = ds[0].image
        readings = [
            SensorReading(
                timestamp_s=1.2,
                weight_delta_g=30.0,
                fill_level_pct=18.0,
                source="simulated",
            )
        ]
        results = pipeline.run_sequence([(img, 1.0), (img, 1.5)], readings)
        events = [ev for r in results for ev in r.events]
        self.assertLessEqual(len(events), 1)
        if events:
            self.assertEqual(events[0].sensor_source, "simulated")

        sample_ev = WasteEvent(
            track_id=1,
            label="bottle",
            confidence=0.9,
            timestamp_s=1.2,
            weight_delta_g=30.0,
            fill_level_pct=18.0,
            sensor_source="simulated",
        )
        report = evaluate_event_accuracy(
            [sample_ev], [(1.0, "bottle")], sensor_source="simulated"
        )
        self.assertEqual(report.f1, 1.0)
        self.assertEqual(report.label_accuracy, 1.0)
        self.assertEqual(report.sensor_source, "simulated")

    def test_taco_splitter_and_onnx_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_images = []
            raw_anns = []
            ann_id = 1
            for b_idx in range(1, 7):
                batch_dir = root / f"batch_{b_idx}"
                batch_dir.mkdir(parents=True)
                fname = f"batch_{b_idx}/img_{b_idx}.png"
                Image.new("RGB", (128, 128), (100, 100, 100)).save(root / fname)
                raw_images.append(
                    {"id": b_idx, "file_name": fname, "width": 128, "height": 128}
                )
                raw_anns.append(
                    {
                        "id": ann_id,
                        "image_id": b_idx,
                        "category_id": 1 if b_idx % 2 == 0 else 2,
                        "iscrowd": 0,
                        "segmentation": [[20, 20, 80, 20, 80, 80, 20, 80]],
                    }
                )
                ann_id += 1

            raw_json = root / "annotations.json"
            raw_json.write_text(
                json.dumps(
                    {
                        "images": raw_images,
                        "annotations": raw_anns,
                        "categories": [
                            {"id": 1, "name": "Clear plastic bottle", "supercategory": "Bottle"},
                            {"id": 2, "name": "Drink can", "supercategory": "Can"},
                            {"id": 3, "name": "Unmapped cigarette", "supercategory": "Cigarette"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out_dir = root / "splits"
            summary = split_taco_coco(raw_json, out_dir, val_ratio=0.2, test_ratio=0.2)
            validate_session_split(
                summary.train_batches, summary.val_batches, summary.test_batches
            )
            self.assertEqual(
                summary.train_images + summary.val_images + summary.test_images, 6
            )
            self.assertEqual(len(summary.classes), 6)

            train_ds = COCOInstanceDataset(root, out_dir / "train.json", image_size=128)
            cached_ds = COCOInstanceDataset(
                root, out_dir / "train.json", image_size=128, cache_images=True
            )
            self.assertEqual(len(train_ds), summary.train_images)
            self.assertEqual(train_ds[0].target.boxes_xyxy.shape, (1, 4))
            self.assertTrue(torch.equal(train_ds[0].image, cached_ds[0].image))

        # Verify shape-safe transfer learning across different class counts (6 -> 4)
        src_model = EMOv2InstanceSegmenter(
            num_classes=6,
            backbone_config=_tiny_emov2_config(),
            fpn_channels=32,
            num_protos=8,
        )
        dst_model = EMOv2InstanceSegmenter(
            num_classes=4,
            backbone_config=_tiny_emov2_config(),
            fpn_channels=32,
            num_protos=8,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = save_checkpoint(
                Path(tmpdir) / "src6.pt",
                src_model,
                torch.optim.AdamW(src_model.parameters(), lr=1e-3),
                epoch=1,
                config=TrainConfig(epochs=2, batch_size=2, device="cpu"),
            )
            loaded, skipped = load_pretrained_weights(ckpt, dst_model)
            self.assertGreater(len(loaded), 20)
            self.assertEqual(len(skipped), 4)  # o2m & o2o cls_pred weight + bias
            for p1, p2 in zip(src_model.backbone.parameters(), dst_model.backbone.parameters()):
                self.assertTrue(torch.equal(p1, p2))

            # Verify exact resume continues from epoch 2 without re-running epoch 1
            ds_tr = DummyInstanceDataset(num_samples=2, image_size=128, seed=1, session_prefix="r_tr")
            ds_va = DummyInstanceDataset(num_samples=2, image_size=128, seed=2, session_prefix="r_va")
            hist = fit(
                src_model,
                ds_tr,
                ds_va,
                TrainConfig(
                    epochs=2,
                    batch_size=2,
                    warmup_epochs=1,
                    device="cpu",
                    resume=str(ckpt),
                ),
                verbose=False,
            )
            self.assertEqual([h.epoch for h in hist], [2])

        # Verify flat-tensor ONNX export wrapper shapes
        model = EMOv2InstanceSegmenter(
            num_classes=6,
            backbone_config=_tiny_emov2_config(),
            fpn_channels=32,
            num_protos=8,
        )
        wrapper = EMOv2OnnxExportWrapper(model, nms_free=True).eval()
        with torch.no_grad():
            cls_l, boxes, coeffs, protos = wrapper(torch.randn(1, 3, 128, 128))
        self.assertEqual(cls_l.ndim, 3)
        self.assertEqual(boxes.shape[-1], 4)
        self.assertEqual(coeffs.shape[-1], 8)
        self.assertEqual(tuple(protos.shape), (1, 8, 32, 32))


if __name__ == "__main__":
    unittest.main()
