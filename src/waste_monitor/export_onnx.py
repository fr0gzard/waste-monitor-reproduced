"""Export a trained EMOv2InstanceSegmenter checkpoint to ONNX (TensorRT / ONNX Runtime Web)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from .models import EMOv2Config, EMOv2InstanceSegmenter


class EMOv2OnnxExportWrapper(nn.Module):
    """Flat-tensor export wrapper returning (cls_logits, boxes_xyxy, mask_coeffs, prototypes)."""

    def __init__(
        self, model: EMOv2InstanceSegmenter, *, nms_free: bool = True
    ) -> None:
        super().__init__()
        self.model = model
        self.nms_free = nms_free

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(images)
        if self.nms_free and out.o2o_cls_logits is not None:
            assert out.o2o_boxes_xyxy is not None and out.o2o_mask_coeffs is not None
            return (
                out.o2o_cls_logits,
                out.o2o_boxes_xyxy,
                out.o2o_mask_coeffs,
                out.prototypes,
            )
        return (
            out.cls_logits,
            out.boxes_xyxy,
            out.mask_coeffs,
            out.prototypes,
        )


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    *,
    image_size: int = 416,
    opset: int = 17,
    nms_free: bool = True,
) -> Path:
    """Load a saved training checkpoint and export to a static-shape ONNX graph."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    bcfg_dict = payload["backbone_config"]
    bcfg = EMOv2Config(
        name=bcfg_dict["name"],
        in_channels=bcfg_dict["in_channels"],
        stem_dim=bcfg_dict["stem_dim"],
        depths=tuple(bcfg_dict["depths"]),
        embed_dims=tuple(bcfg_dict["embed_dims"]),
        exp_ratios=tuple(bcfg_dict["exp_ratios"]),
        dim_heads=tuple(bcfg_dict["dim_heads"]),
        dw_kernel_sizes=tuple(bcfg_dict["dw_kernel_sizes"]),
        attn_stages=tuple(bcfg_dict["attn_stages"]),
        window_size=bcfg_dict["window_size"],
        drop_path_rate=bcfg_dict["drop_path_rate"],
        layer_scale_init_value=bcfg_dict["layer_scale_init_value"],
    )
    class_names = tuple(payload["class_names"])
    model = EMOv2InstanceSegmenter(
        num_classes=len(class_names),
        backbone_config=bcfg,
        class_names=class_names,
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    wrapper = EMOv2OnnxExportWrapper(model, nms_free=nms_free).eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    dest = Path(onnx_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs: dict[str, object] = {
        "opset_version": opset,
        "input_names": ["images"],
        "output_names": ["cls_logits", "boxes_xyxy", "mask_coeffs", "prototypes"],
        "do_constant_folding": True,
    }
    import inspect

    sig_params = inspect.signature(torch.onnx.export).parameters
    if "dynamo" in sig_params:
        # Use TorchScript exporter so export produces a single self-contained .onnx
        # file (required for browser onnxruntime-web) without requiring onnxscript.
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (dummy,), str(dest), **export_kwargs)
    return dest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a trained EMOv2-5M checkpoint (.pt) to ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("models/emov2_5m.onnx"))
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--use-o2m",
        action="store_true",
        help="Export the one-to-many head instead of the NMS-free one-to-one head.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    out_path = export_checkpoint_to_onnx(
        args.checkpoint,
        args.out,
        image_size=args.image_size,
        opset=args.opset,
        nms_free=not args.use_o2m,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX model to {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
