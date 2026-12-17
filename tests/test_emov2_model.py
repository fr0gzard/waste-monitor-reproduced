import unittest

import torch

from waste_monitor.models import (
    EMOv2Backbone,
    EMOv2Classifier,
    EMOv2InstanceSegmenter,
    emov2_5m_config,
    nms,
)


class EMOv2ModelTests(unittest.TestCase):
    def test_emov2_5m_backbone_shapes_and_param_budget(self) -> None:
        backbone = EMOv2Backbone(emov2_5m_config())
        clf = EMOv2Classifier(num_classes=1000, config=emov2_5m_config())

        # EMOv2-5M stays in the ~4.5M–5.5M parameter regime
        self.assertGreater(clf.parameter_count(), 4_000_000)
        self.assertLess(clf.parameter_count(), 5_600_000)

        # Standard 416 px input from project config
        x416 = torch.randn(1, 3, 416, 416)
        c2, c3, c4, c5 = backbone(x416)
        self.assertEqual(tuple(c2.shape), (1, 48, 104, 104))
        self.assertEqual(tuple(c3.shape), (1, 72, 52, 52))
        self.assertEqual(tuple(c4.shape), (1, 160, 26, 26))
        self.assertEqual(tuple(c5.shape), (1, 288, 13, 13))

    def test_sew_mhsa_handles_rectangular_non_divisible_inputs(self) -> None:
        backbone = EMOv2Backbone(emov2_5m_config())
        # Stage 4 is 4x7 — tests dynamic window clamping & non-square padding
        x = torch.randn(1, 3, 128, 224, requires_grad=True)
        feats = backbone(x)
        loss = sum(f.mean() for f in feats)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_segmenter_forward_and_predict_416(self) -> None:
        model = EMOv2InstanceSegmenter(
            num_classes=6,
            class_names=("baut", "daun", "kaca", "kaleng", "mur", "paku"),
        )
        # Hybrid EMOv2-5M + PANet(C3k2) + dual O2O head lands near ~5.4M params
        self.assertGreater(model.parameter_count(), 5_000_000)
        self.assertLess(model.parameter_count(), 5_800_000)

        x = torch.randn(1, 3, 416, 416)
        out = model(x)

        # 52*52 + 26*26 + 13*13 = 3549 grid locations on both o2m and o2o heads
        self.assertEqual(tuple(out.cls_logits.shape), (1, 3549, 6))
        self.assertEqual(tuple(out.o2o_cls_logits.shape), (1, 3549, 6))
        self.assertEqual(tuple(out.boxes_xyxy.shape), (1, 3549, 4))
        self.assertEqual(tuple(out.o2o_boxes_xyxy.shape), (1, 3549, 4))
        self.assertEqual(tuple(out.mask_coeffs.shape), (1, 3549, 32))
        self.assertEqual(tuple(out.prototypes.shape), (1, 32, 104, 104))

        # Test both NMS-free (o2o) and NMS (o2m) inference modes
        for nms_free in (True, False):
            preds = model.predict(
                x, conf_threshold=0.005, nms_free=nms_free, max_detections=5
            )
            self.assertEqual(len(preds), 1)
            self.assertLessEqual(preds[0].boxes_xyxy.shape[0], 5)
            self.assertEqual(tuple(preds[0].masks.shape[1:]), (416, 416))
            self.assertEqual(preds[0].masks.dtype, torch.bool)

    def test_segmenter_640_grid_points(self) -> None:
        model = EMOv2InstanceSegmenter(num_classes=6)
        x640 = torch.randn(1, 3, 640, 640)
        out = model(x640)
        # 80*80 + 40*40 + 20*20 = 8400
        self.assertEqual(tuple(out.cls_logits.shape), (1, 8400, 6))
        self.assertEqual(tuple(out.prototypes.shape), (1, 32, 160, 160))

    def test_shared_fpn_head_has_no_batchnorm(self) -> None:
        model = EMOv2InstanceSegmenter(num_classes=4)
        for mod in model.neck.modules():
            self.assertNotIsInstance(mod, torch.nn.BatchNorm2d)
        for mod in model.seg_head.modules():
            self.assertNotIsInstance(mod, torch.nn.BatchNorm2d)

    def test_pure_pytorch_nms(self) -> None:
        boxes = torch.tensor(
            [
                [10.0, 10.0, 50.0, 50.0],
                [12.0, 12.0, 51.0, 51.0],
                [100.0, 100.0, 140.0, 140.0],
            ]
        )
        scores = torch.tensor([0.9, 0.8, 0.7])
        keep = nms(boxes, scores, iou_threshold=0.5)
        self.assertEqual(keep.tolist(), [0, 2])


if __name__ == "__main__":
    unittest.main()
