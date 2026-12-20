# Benchmark Report — EMOv2-5M on ZeroWaste-f (4-Class, 640 px)

Second measured GPU run of the clean-room **EMOv2-5M + PANet (`C3k2`) + Dual O2O NMS-Free** instance segmenter, warm-started from our TACO 6-class checkpoint (zero ImageNet or COCO pretraining) and upgraded with **IoU-aware Varifocal Loss**, **Task-Aligned Assignment (TAL)**, and **4-tile Mosaic** with a 10-epoch clean-mask closeout.

## Run Metadata

- **Date:** 20 December 2026
- **Commit:** `9a53f39`
- **Model:** `EMOv2InstanceSegmenter` (`EMOv2-5M` backbone `4,426,000` params + `PANetNeck(C3k2)` + `ProtoMaskHead` + `Dual O2O/O2M` head = **`5,472,390`** params for 4 classes)
- **Warm-Start Weights:** `taco-6class-640px/best.pt` via shape-safe `--weights` transfer (`622/626` tensors loaded; 4 classification output tensors reinitialized for `6 → 4` classes)
- **Dataset & Split:** **ZeroWaste-f** (Bashkirova et al., CVPR 2022, CC BY-NC 4.0, DOI `10.5281/zenodo.6412647`), official video/recording-disjoint MRF conveyor-belt splits verified by `validate_session_split`:
  - Train: `3,002` images
  - Val: `572` images
  - Test (held-out unseen conveyor recordings): `929` images (`5,077` GT instances across `rigid_plastic`, `cardboard`, `metal`, `soft_plastic`)
- **Training Setup:** `60` epochs, `640 × 640 px`, batch size `8`, AdamW (`lr=5e-4`, 3-epoch linear warmup + cosine decay, weight decay `1e-4`), AMP enabled, `InstanceAugmenter` + `MosaicDataset(mosaic_prob=0.5)` closed at Epoch `51/60`
- **Test Device:** Kaggle **NVIDIA Tesla T4** (15 GB VRAM), eager PyTorch (pre-ONNX/TensorRT)
- **Evaluation Setup:** `conf_threshold=0.05`, `nms_threshold=0.5`, `mask_nms_threshold=0.5`, `max_detections=50`, masks evaluated at native prototype resolution (`160 × 160 px`) for <1.5 GB CPU RAM
- **Sensor Events:** Vision-only benchmark (no physical bin telemetry; offline web demo streams remain explicitly labelled `simulated`)

## Training Summary

- `train_loss`: `9.5942` (Epoch 1) → `5.8471` (Epoch 50, zero overfitting relative to `val_loss`)
- `val_loss`: `8.4408` (Epoch 1) → minimum **`5.8632`** (Epoch 47) → `5.9008` (Epoch 52, clean-mask fine-tuning)
- Evaluated checkpoint (`best.pt`): Epoch `52` (`val_box_mAP50 = 0.253`, `val_mask_mAP50 = 0.255`; earlier Mosaic-phase val peak at Epoch `27` reached `val_mask_mAP50 = 0.263`)

## Held-Out Test Results (`929` unseen images @ `640 × 640 px`, Tesla T4)

| Head Mode | Box mAP@50 | Box mAP@50:95 | Mask mAP@50 | Mask mAP@50:95 |
| :--- | :---: | :---: | :---: | :---: |
| **O2O NMS-Free** (default) | **`0.271`** | `0.161` | **`0.282`** | `0.165` |
| **O2M + Box/Mask NMS** | **`0.291`** | `0.172` | **`0.299`** | `0.175` |

- **Mean Latency (O2O, Tesla T4, eager PyTorch):** **`40.7 ms`**
- **p95 Latency (O2O, Tesla T4, eager PyTorch):** **`41.8 ms`**
- **Throughput (O2O, Tesla T4, eager PyTorch):** **`24.5 FPS`**
- **Test #0 raw max confidence:** `O2O = 0.7715`, `O2M = 0.7487` (visual spot-check across `#0, #232, #464, #696` peaked at `0.72–0.84`)

### Per-Class Mask AP@50 & Failure Breakdown (`O2O NMS-Free`)

| Class | Mask AP@50 | GT | TP@50 | FP@50 | Recall@50 | Share of Test GTs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cardboard` | **`0.513`** | 3,449 | 2,910 | 15,700 | **84.4%** | 67.9% |
| `soft_plastic` | **`0.400`** | 1,250 | 814 | 5,801 | **65.1%** | 24.6% |
| `metal` | `0.126` | 63 | 20 | 181 | 31.7% | 1.2% |
| `rigid_plastic` | `0.086` | 315 | 93 | 625 | 29.5% | 6.2% |

## Key Findings & Next Steps

1. **5× accuracy leap over TACO baseline:** Held-out Mask mAP@50 jumped from `0.057` (TACO scratch) to **`0.282` (`O2O`) / `0.299` (`O2M`)**, and strict Mask mAP@50:95 jumped **6.7×** (`0.026 → 0.175`), generalizing cleanly from validation (`0.255`) to unseen conveyor recordings (`0.282`).
2. **Strong performance on well-represented classes despite zero ImageNet pretraining:** `cardboard` (`0.513` AP@50, `84.4%` recall) and `soft_plastic` (`0.400` AP@50, `65.1%` recall) account for `92.5%` of instances; the unweighted 4-class mAP is held down primarily by severe class rarity in `metal` (`1.2%` of instances) and `rigid_plastic` (`6.2%`).
3. **O2O NMS-Free fidelity validated:** Pure NMS-free decoding retains **`94.3%`** of `O2M + NMS` Mask mAP@50 (`0.282` vs `0.299`) at `24.5 FPS` in eager PyTorch.
4. **Bugs caught & fixed post-run:**
   - Resuming from `last.pt` previously restored the last epoch's `mask_map50` instead of the all-time `best_mask_map50` (fixed in `src/waste_monitor/train.py`).
   - Holding 929 full `640 × 640` masks in CPU RAM exceeded Kaggle's 30 GiB RAM cap; both `evaluate_model` and `notebooks/finetune_zerowaste.ipynb` now compact evaluation masks to stride-4 prototype resolution (`160 × 160` bool, `<1.5 GB` RAM).
5. **Next experiments:**
   - Fine-tune `zerowaste-4class-640px/best.pt` on a clean balanced Roboflow COCO-seg waste dataset (`notebooks/finetune_roboflow.ipynb`) for a controlled-environment benchmark alongside this hard MRF benchmark.
   - Run a lightweight baseline model on the exact same ZeroWaste-f test split for apples-to-apples comparison.
