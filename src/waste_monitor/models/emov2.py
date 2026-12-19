"""Clean-room PyTorch implementation of the EMOv2-5M backbone.

Architectural design follows the published paper:
    Zhang et al., "EMOv2: Pushing 5M Vision Model Frontier" (arXiv:2412.06674v1).

Implemented from scratch using the paper's one-residual Meta Mobile Block
(MMBlock), Improved Inverted Residual Mobile Block (i2RMB), and Spanning
Expanded-Window Multi-Head Self-Attention (SEW-MHSA). No code is copied from
upstream repositories without a licence.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class EMOv2Config:
    """Configuration for a 4-stage hierarchical EMOv2 backbone."""

    name: str
    in_channels: int = 3
    stem_dim: int = 24
    depths: tuple[int, int, int, int] = (3, 3, 9, 3)
    embed_dims: tuple[int, int, int, int] = (48, 72, 160, 288)
    exp_ratios: tuple[float, float, float, float] = (2.0, 3.0, 4.0, 4.0)
    dim_heads: tuple[int, int, int, int] = (16, 24, 32, 32)
    dw_kernel_sizes: tuple[int, int, int, int] = (5, 5, 5, 5)
    attn_stages: tuple[bool, bool, bool, bool] = (False, False, True, True)
    window_size: int = 7
    drop_path_rate: float = 0.05
    layer_scale_init_value: float = 1e-6


def emov2_5m_config(
    *,
    in_channels: int = 3,
    window_size: int = 7,
    drop_path_rate: float = 0.05,
    layer_scale_init_value: float = 0.1,
) -> EMOv2Config:
    """Return the EMOv2-5M configuration (~5.1M params with 1000-class head).

    Uses ``layer_scale_init_value=0.1`` by default so deep Stage 3/4 SEW-MHSA
    blocks wake up rapidly on small/medium downstream datasets without 300-epoch
    ImageNet pretraining.
    """
    return EMOv2Config(
        name="EMOv2-5M",
        in_channels=in_channels,
        stem_dim=24,
        depths=(3, 3, 9, 3),
        embed_dims=(48, 72, 160, 288),
        exp_ratios=(2.0, 3.0, 4.0, 4.0),
        dim_heads=(16, 24, 32, 32),
        dw_kernel_sizes=(5, 5, 5, 5),
        attn_stages=(False, False, True, True),
        window_size=window_size,
        drop_path_rate=drop_path_rate,
        layer_scale_init_value=layer_scale_init_value,
    )


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm over NCHW feature maps."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight[:, None, None] + self.bias[:, None, None]


class DropPath(nn.Module):
    """Stochastic depth per sample for residual branches."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor.div(keep_prob)


class SpanningExpandedWindowAttention(nn.Module):
    """Spanning Expanded-Window Multi-Head Self-Attention (SEW-MHSA).

    Follows the EMOv2 paper formulation:
    - Queries (Q) and Keys (K) stay in the unexpanded channel space ``dim`` to
      keep attention-matrix computation lightweight.
    - Values (V) are projected into the expanded channel space ``expanded_dim``.
    - Parameter-shared dual window attention runs over both:
      1. Local neighbor windows (contiguous ``w x w`` patches).
      2. Distant spanning windows (strided ``w x w`` samples across windows).
    - Arbitrary spatial resolutions (including 26x26 and 13x13 from 416 px
      inputs) are handled via dynamic padding and attention masking.
    """

    def __init__(
        self,
        dim: int,
        expanded_dim: int,
        dim_head: int,
        window_size: int = 7,
        attn_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % dim_head != 0:
            raise ValueError(f"dim ({dim}) must be divisible by dim_head ({dim_head})")
        self.dim = dim
        self.expanded_dim = expanded_dim
        self.num_heads = dim // dim_head
        if expanded_dim % self.num_heads != 0:
            raise ValueError(
                f"expanded_dim ({expanded_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        self.dim_head = dim_head
        self.v_dim_head = expanded_dim // self.num_heads
        self.window_size = window_size
        self.attn_drop = attn_drop

        # Unexpanded Q, K projections; expanded V projection
        self.qk_proj = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, expanded_dim, kernel_size=1, bias=False)

    def _window_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run multi-head attention over partitioned windows.

        Args:
            q, k: [B_win, num_heads, tokens, dim_head]
            v:    [B_win, num_heads, tokens, v_dim_head]
            valid_mask: Optional boolean mask [B_win, 1, 1, tokens] where True
                indicates real (non-padded) spatial positions.
        """
        attn_mask = None
        if valid_mask is not None:
            # Mask out padded keys while keeping at least self-attention safe
            # for padded query slots (cropped out afterwards).
            attn_mask = valid_mask.expand(-1, 1, q.shape[2], -1)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Clamp window size by both H and W so window (0, 0) always contains valid tokens.
        ws = min(self.window_size, H, W)
        if ws <= 1:
            return self.v_proj(x)

        # Pad bottom/right so H_p and W_p are multiples of ws
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        H_p, W_p = H + pad_h, W + pad_w
        nH, nW = H_p // ws, W_p // ws

        qk = self.qk_proj(x)
        q, k = qk.chunk(2, dim=1)
        v = self.v_proj(x)

        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            k = F.pad(k, (0, pad_w, 0, pad_h))
            v = F.pad(v, (0, pad_w, 0, pad_h))
            valid = torch.zeros((B, 1, H_p, W_p), dtype=torch.bool, device=x.device)
            valid[:, :, :H, :W] = True
        else:
            valid = None

        # --- Path 1: Local neighbor windows [B * nH * nW, heads, ws*ws, head_dim] ---
        q_local = (
            q.view(B, self.num_heads, self.dim_head, nH, ws, nW, ws)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(B * nH * nW, self.num_heads, ws * ws, self.dim_head)
        )
        k_local = (
            k.view(B, self.num_heads, self.dim_head, nH, ws, nW, ws)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(B * nH * nW, self.num_heads, ws * ws, self.dim_head)
        )
        v_local = (
            v.view(B, self.num_heads, self.v_dim_head, nH, ws, nW, ws)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(B * nH * nW, self.num_heads, ws * ws, self.v_dim_head)
        )
        if valid is not None:
            valid_local = (
                valid.view(B, 1, nH, ws, nW, ws)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(B * nH * nW, 1, 1, ws * ws)
            )
        else:
            valid_local = None

        out_local = self._window_attention(q_local, k_local, v_local, valid_local)
        out_local = (
            out_local.view(B, nH, nW, self.num_heads, ws, ws, self.v_dim_head)
            .permute(0, 3, 6, 1, 4, 2, 5)
            .reshape(B, self.expanded_dim, H_p, W_p)
        )

        # --- Path 2: Distant spanning windows (parameter-shared) ---
        # Only distinct from local attention when there is more than 1 window.
        if nH > 1 or nW > 1:
            # Swap window-index axes (nH, nW) and intra-window axes (ws, ws):
            # each distant group picks one token from the same offset across windows.
            q_dist = (
                q.view(B, self.num_heads, self.dim_head, nH, ws, nW, ws)
                .permute(0, 4, 6, 1, 3, 5, 2)
                .reshape(B * ws * ws, self.num_heads, nH * nW, self.dim_head)
            )
            k_dist = (
                k.view(B, self.num_heads, self.dim_head, nH, ws, nW, ws)
                .permute(0, 4, 6, 1, 3, 5, 2)
                .reshape(B * ws * ws, self.num_heads, nH * nW, self.dim_head)
            )
            v_dist = (
                v.view(B, self.num_heads, self.v_dim_head, nH, ws, nW, ws)
                .permute(0, 4, 6, 1, 3, 5, 2)
                .reshape(B * ws * ws, self.num_heads, nH * nW, self.v_dim_head)
            )
            if valid is not None:
                valid_dist = (
                    valid.view(B, 1, nH, ws, nW, ws)
                    .permute(0, 3, 5, 1, 2, 4)
                    .reshape(B * ws * ws, 1, 1, nH * nW)
                )
            else:
                valid_dist = None

            out_dist = self._window_attention(q_dist, k_dist, v_dist, valid_dist)
            out_dist = (
                out_dist.view(B, ws, ws, self.num_heads, nH, nW, self.v_dim_head)
                .permute(0, 3, 6, 4, 1, 5, 2)
                .reshape(B, self.expanded_dim, H_p, W_p)
            )
            out = 0.5 * (out_local + out_dist)
        else:
            out = out_local

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W]
        return out


class I2RMB(nn.Module):
    """Improved Inverted Residual Mobile Block (i2RMB).

    Single-residual Meta Mobile Block combining:
    1. Pre-norm (LayerNorm2d when using attention, BatchNorm2d for pure conv).
    2. Channel expansion via SEW-MHSA (in attention stages with stride=1) or
       1x1 pointwise convolution.
    3. Local spatial mixing via k x k depthwise convolution (supporting stride=2
       downsampling at stage boundaries).
    4. Channel projection back to ``dim_out`` with optional LayerScale &
       DropPath residual connection.
    """

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        *,
        stride: int = 1,
        exp_ratio: float = 4.0,
        use_attn: bool = False,
        dim_head: int = 32,
        window_size: int = 7,
        dw_kernel_size: int = 5,
        drop_path: float = 0.0,
        layer_scale_init_value: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.stride = stride
        self.use_residual = stride == 1 and dim_in == dim_out
        self.use_attn = use_attn and stride == 1

        # Round expanded channels to a multiple of num_heads (when using attn)
        # or 8 for clean hardware alignment.
        raw_exp = int(round(dim_in * exp_ratio))
        if self.use_attn:
            num_heads = max(1, dim_in // dim_head)
            expanded_dim = max(num_heads, int(math.ceil(raw_exp / num_heads) * num_heads))
        else:
            expanded_dim = max(8, int(math.ceil(raw_exp / 8) * 8))

        self.norm = LayerNorm2d(dim_in) if self.use_attn else nn.BatchNorm2d(dim_in)

        if self.use_attn:
            self.expand_or_attn: nn.Module = SpanningExpandedWindowAttention(
                dim=dim_in,
                expanded_dim=expanded_dim,
                dim_head=dim_head,
                window_size=window_size,
            )
            self.mid_act: nn.Module = nn.SiLU(inplace=True)
        else:
            self.expand_or_attn = nn.Sequential(
                nn.Conv2d(dim_in, expanded_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(expanded_dim),
                nn.SiLU(inplace=True),
            )
            self.mid_act = nn.Identity()

        padding = dw_kernel_size // 2
        self.dw_conv = nn.Sequential(
            nn.Conv2d(
                expanded_dim,
                expanded_dim,
                kernel_size=dw_kernel_size,
                stride=stride,
                padding=padding,
                groups=expanded_dim,
                bias=False,
            ),
            nn.BatchNorm2d(expanded_dim),
            nn.SiLU(inplace=True),
        )

        self.proj = nn.Sequential(
            nn.Conv2d(expanded_dim, dim_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim_out),
        )

        if self.use_residual and layer_scale_init_value > 0:
            self.layer_scale = nn.Parameter(
                torch.full((dim_out, 1, 1), layer_scale_init_value)
            )
        else:
            self.layer_scale = None

        self.drop_path = DropPath(drop_path) if self.use_residual else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        h = self.expand_or_attn(h)
        h = self.mid_act(h)
        if self.use_attn:
            # Additive skip inside the expanded space fuses global SEW-MHSA and local DWConv
            h = h + self.dw_conv(h)
        else:
            h = self.dw_conv(h)
        h = self.proj(h)

        if self.use_residual:
            if self.layer_scale is not None:
                h = h * self.layer_scale
            return residual + self.drop_path(h)
        return h


class EMOv2Backbone(nn.Module):
    """Four-stage hierarchical EMOv2 feature extractor.

    Returns multi-scale feature maps ``(C2, C3, C4, C5)`` at strides
    ``(4, 8, 16, 32)``. For ``EMOv2-5M`` on a ``416x416`` input:
    - C2: ``[B,  48, 104, 104]``
    - C3: ``[B,  72,  52,  52]``
    - C4: ``[B, 160,  26,  26]``
    - C5: ``[B, 288,  13,  13]``
    """

    def __init__(self, config: EMOv2Config | None = None) -> None:
        super().__init__()
        self.config = config or emov2_5m_config()
        cfg = self.config

        # Stride-2 stem -> Stage 1 first block adds another stride-2 (total stride 4)
        self.stem = nn.Sequential(
            nn.Conv2d(
                cfg.in_channels,
                cfg.stem_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(cfg.stem_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                cfg.stem_dim,
                cfg.stem_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=cfg.stem_dim,
                bias=False,
            ),
            nn.BatchNorm2d(cfg.stem_dim),
            nn.SiLU(inplace=True),
        )

        total_blocks = sum(cfg.depths)
        dpr = torch.linspace(0.0, cfg.drop_path_rate, total_blocks).tolist()

        stages: list[nn.Sequential] = []
        block_idx = 0
        in_dim = cfg.stem_dim
        for stage_idx, (depth, out_dim, exp_ratio, dim_head, dw_ks, use_attn) in enumerate(
            zip(
                cfg.depths,
                cfg.embed_dims,
                cfg.exp_ratios,
                cfg.dim_heads,
                cfg.dw_kernel_sizes,
                cfg.attn_stages,
            )
        ):
            blocks: list[nn.Module] = []
            for i in range(depth):
                stride = 2 if i == 0 else 1
                blocks.append(
                    I2RMB(
                        dim_in=in_dim if i == 0 else out_dim,
                        dim_out=out_dim,
                        stride=stride,
                        exp_ratio=exp_ratio,
                        use_attn=use_attn,
                        dim_head=dim_head,
                        window_size=cfg.window_size,
                        dw_kernel_size=dw_ks,
                        drop_path=dpr[block_idx],
                        layer_scale_init_value=cfg.layer_scale_init_value,
                    )
                )
                block_idx += 1
            stages.append(nn.Sequential(*blocks))
            in_dim = out_dim

        self.stages = nn.ModuleList(stages)
        self.out_channels: tuple[int, int, int, int] = cfg.embed_dims
        self.out_strides: tuple[int, int, int, int] = (4, 8, 16, 32)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.stem(x)
        features: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return tuple(features)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class EMOv2Classifier(nn.Module):
    """Optional classification wrapper around EMOv2Backbone (e.g. for pretraining)."""

    def __init__(
        self,
        num_classes: int = 1000,
        config: EMOv2Config | None = None,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = EMOv2Backbone(config=config)
        final_dim = self.backbone.out_channels[-1]
        self.norm = LayerNorm2d(final_dim)
        self.drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()
        self.head = nn.Linear(final_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)[-1]
        feat = self.norm(feat).mean(dim=(2, 3))
        return self.head(self.drop(feat))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
