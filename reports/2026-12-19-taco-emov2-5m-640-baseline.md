# Baseline Report — EMOv2-5M on TACO (6-Class, 640 px)

First end-to-end trained baseline of the clean-room **EMOv2-5M + PANet (`C3k2`) + Dual O2O NMS-Free** instance segmenter trained from scratch (random initialization, zero ImageNet/COCO pretraining).

## Run Metadata

- **Date:** 19 December 2026
- **Commit:** `3488607`
- **Model:** `EMOv2InstanceSegmenter` (`EMOv2-5M` backbone `4,426,000` params + `PANetNeck(C3k2)` + `ProtoMaskHead` + `Dual O2O/O2M` head = **`5,473,546`** params)
- **Dataset & Split:** TACO (`kneroma/tacotrashdataset`), remapped via `TACO_DEFAULT_CATEGORY_MAP` into 6 classes (`bottle`, `can`, `carton`, `cup`, `glass`, `plastic_bag`), split strictly by `batch_*` directory via `split_taco_coco` + `validate_session_split`:
  - Train: `878` images
  - Val: `171` images
  - Test (held-out unseen batches): `93` images
- **Training Setup:** `100` epochs, `640 × 640 px`, AdamW (`lr=1e-3`, 3-epoch linear warmup + cosine decay to `1e-5`, weight decay `1e-4`), AMP enabled, `InstanceAugmenter` enabled
- **Test Device:** Kaggle **NVIDIA Tesla T4** (15 GB VRAM), eager PyTorch (pre-ONNX/TensorRT)
- **Evaluation Mode:** Pure NMS-free one-to-one head (`nms_free=True`, `conf_threshold=0.05`)
- **Sensor Events:** Vision-only benchmark (no physical bin sensor telemetry; offline web demo streams remain explicitly labelled `simulated`)

## Training Summary

- `train_loss`: `8.2498` (Epoch 1) → `3.1584` (Epoch 100)
- `val_loss`: `7.3828` (Epoch 1) → minimum **`4.2365`** (Epoch 51) → `4.4261` (Epoch 100)
- Best validation checkpoint (`best.pt`): Epoch 58 (matched again at Epoch 88) — **`box_mAP50 = 0.074`**, **`mask_mAP50 = 0.080`**

## Held-Out Test Results (`93` unseen images @ `640 × 640 px`, Tesla T4)

| Metric | Value |
| :--- | :---: |
| **Box mAP@50** | `0.063` |
| **Box mAP@50:95** | `0.030` |
| **Mask mAP@50** | `0.057` |
| **Mask mAP@50:95** | `0.026` |
| **Mean Latency (Tesla T4, eager PyTorch)** | **`37.9 ms`** |
| **p95 Latency (Tesla T4, eager PyTorch)** | **`43.7 ms`** |
| **Throughput (Tesla T4, eager PyTorch)** | **`26.4 FPS`** |

### Per-Class Mask AP@50 & Failure Breakdown

| Class | Mask AP@50 | GT | TP@50 | FP@50 | FN@50 | Recall@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `plastic_bag` | `0.182` | 72 | 40 | 1,733 | 32 | 55.6% |
| `bottle` | `0.121` | 39 | 17 | 267 | 22 | 43.6% |
| `can` | `0.022` | 10 | 5 | 366 | 5 | 50.0% |
| `carton` | `0.012` | 29 | 5 | 191 | 24 | 17.2% |
| `cup` | `0.004` | 26 | 3 | 154 | 23 | 11.5% |
| `glass` | `0.000` | 6 | 0 | 307 | 6 | 0.0% |

## Diagnosis & Planned Next Steps

1. **Real-time throughput verified:** `26.4 FPS` (`37.9 ms` mean) at full `640 × 640 px` on a T4 GPU in pure eager PyTorch before ONNX/TensorRT optimization.
2. **Primary accuracy bottlenecks:**
   - **Data scarcity from scratch:** Training `5.47M` random parameters on `878` cluttered outdoor TACO images causes mild overfitting after Epoch ~55 and high low-confidence background FPs (`3,018` FPs across 93 images at `conf=0.05`).
   - **Severe class imbalance:** `glass` (`6` test GTs) and `can` (`10` test GTs) are heavily underrepresented relative to `plastic_bag` (`72` test GTs).
   - **Small-dataset residual init:** `layer_scale_init_value=1e-6` (standard for 300-epoch ImageNet pretraining) slows Stage 3/4 `SEW-MHSA` convergence on <1k-image runs.
3. **Next experiment (Run #2):** Fine-tune from this TACO `best.pt` (`--weights`) on **ZeroWaste-f** (`3,002` overhead fixed-camera waste-sorting images across 4 balanced material classes: `cardboard`, `soft plastic`, `rigid plastic`, `metal`), and benchmark a lightweight stock baseline on the exact same split.
