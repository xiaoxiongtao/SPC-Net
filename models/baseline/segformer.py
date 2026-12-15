"""SegFormer-style 2D medical image segmentation network.

Reference implementation, not official code; no pretrained weights.

This module follows the main ideas of the SegFormer paper (Xie et al., 2021)
in a compact, dependency-free form:

* A MiT-style hierarchical encoder with overlap patch embeddings at strides
  4, 8, 16, 32.
* Efficient (spatial-reduction) self-attention at every stage.
* Mix-FFN blocks, i.e. a feed-forward network with a depth-wise 3x3 conv
  between the two linear layers (this replaces explicit positional encoding).
* An all-MLP style decoder that projects every stage to a common width,
  upsamples all four maps to stride 4, concatenates, fuses with a 3x3 conv,
  and bilinearly upsamples logits to the input resolution.

Only ``torch`` / ``torch.nn`` / ``torch.nn.functional`` and ``math`` are used.
The implementation handles non-square inputs such as 256x512.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SegFormer",
    "OverlapPatchEmbed",
    "EfficientSelfAttention",
    "MixFFN",
    "MiTBlock",
    "SegFormerEncoder",
    "SegFormerHead",
]


class OverlapPatchEmbed(nn.Module):
    """Overlapping convolution patch embedding with channel LayerNorm.

    Input ``[B, C_in, H, W]`` -> output ``[B, C_out, H // stride, W // stride]``.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        x = self.norm(x)
        return x.transpose(1, 2).reshape(b, c, h, w)


class EfficientSelfAttention(nn.Module):
    """Multi-head self-attention with spatial reduction of keys/values.

    The keys and values are computed from a feature map reduced by a strided
    convolution (``sr_ratio``), which keeps attention cost linear-ish in the
    number of tokens.  ``H`` and ``W`` must be passed because feature maps are
    typically rectangular in this project.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        sr_ratio: int = 1,
        qkv_bias: bool = True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = None
            self.norm = None

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)  # [B, heads, N, head_dim]

        if self.sr is not None:
            x_ = x.transpose(1, 2).reshape(b, c, h, w)
            x_ = self.sr(x_)
            x_ = x_.flatten(2).transpose(1, 2)
            x_ = self.norm(x_)
        else:
            x_ = x
        kv = self.kv(x_).reshape(b, -1, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)  # [2, B, heads, N_kv, head_dim]
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class MixFFN(nn.Module):
    """Feed-forward network with a depth-wise 3x3 conv (Mix-FFN)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim
        )
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        x = self.fc1(x)
        x = x.transpose(1, 2).reshape(b, -1, h, w)
        x = self.act(self.dwconv(x))
        x = x.flatten(2).transpose(1, 2)
        return self.fc2(x)


class MiTBlock(nn.Module):
    """Transformer block: LayerNorm -> efficient attention -> Mix-FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.ffn = MixFFN(dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), h, w))
        x = x + self.drop(self.ffn(self.norm2(x), h, w))
        return x


class SegFormerEncoder(nn.Module):
    """MiT-style encoder producing features at strides 4, 8, 16 and 32.

    ``depth`` controls the number of transformer blocks per stage
    (``max(1, depth // 2)``); the number of stages is always four so that the
    decoder interface stays fixed.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dims = [base_channels * (2 ** i) for i in range(4)]
        self.num_heads = [max(1, d // 32) for d in self.dims]
        sr_ratios = [8, 4, 2, 1]
        kernels = [7, 3, 3, 3]
        strides = [4, 2, 2, 2]
        paddings = [3, 1, 1, 1]
        blocks_per_stage = max(1, depth // 2)

        self.patch_embeds = nn.ModuleList()
        self.stages = nn.ModuleList()
        self.norms = nn.ModuleList()
        cur_in = in_channels
        for i, dim in enumerate(self.dims):
            self.patch_embeds.append(
                OverlapPatchEmbed(
                    cur_in,
                    dim,
                    kernel_size=kernels[i],
                    stride=strides[i],
                    padding=paddings[i],
                )
            )
            self.stages.append(
                nn.ModuleList(
                    [
                        MiTBlock(
                            dim,
                            num_heads=self.num_heads[i],
                            sr_ratio=sr_ratios[i],
                            mlp_ratio=mlp_ratio,
                            dropout=dropout,
                        )
                        for _ in range(blocks_per_stage)
                    ]
                )
            )
            self.norms.append(nn.LayerNorm(dim))
            cur_in = dim

    def forward(self, x: torch.Tensor):
        feats = []
        for patch_embed, blocks, norm in zip(
            self.patch_embeds, self.stages, self.norms
        ):
            x = patch_embed(x)
            b, c, h, w = x.shape
            tokens = x.flatten(2).transpose(1, 2)
            for block in blocks:
                tokens = block(tokens, h, w)
            tokens = norm(tokens)
            x = tokens.transpose(1, 2).reshape(b, c, h, w)
            feats.append(x)
        return feats


class SegFormerHead(nn.Module):
    """Light all-MLP decoder fused at stride 4."""

    def __init__(
        self,
        in_dims,
        decoder_dim: int = 128,
        out_channels: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim, decoder_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(decoder_dim),
                    nn.ReLU(inplace=True),
                )
                for dim in in_dims
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * 4, decoder_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.head = nn.Conv2d(decoder_dim, out_channels, kernel_size=1)

    def forward(self, feats, out_size):
        target_hw = feats[0].shape[-2:]
        ups = [
            F.interpolate(proj(feat), size=target_hw, mode="bilinear", align_corners=False)
            for proj, feat in zip(self.proj, feats)
        ]
        x = self.fuse(torch.cat(ups, dim=1))
        logits = self.head(x)
        return F.interpolate(
            logits, size=out_size, mode="bilinear", align_corners=False
        )


class SegFormer(nn.Module):
    """SegFormer-style segmentation model returning logits.

    Args:
        in_channels: Number of input image channels.
        out_channels: Number of output channels (logits, no activation).
        base_channels: Width of the first encoder stage. Widths then double
            at each of the four stages.
        depth: Total depth hint; blocks per stage = ``max(1, depth // 2)``.
        img_size: Nominal (H, W), kept for API compatibility. The network is
            fully convolutional and does not depend on it.
        **kwargs: Ignored extra options (e.g. ``dropout``, ``mlp_ratio``).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        img_size=(256, 512),
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = tuple(img_size) if img_size is not None else None

        dropout = float(kwargs.pop("dropout", 0.0))
        mlp_ratio = float(kwargs.pop("mlp_ratio", 4.0))
        self.encoder = SegFormerEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            depth=depth,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        decoder_dim = max(64, min(256, base_channels * 4))
        self.decoder = SegFormerHead(
            self.encoder.dims,
            decoder_dim=decoder_dim,
            out_channels=out_channels,
            dropout=float(kwargs.pop("decoder_dropout", 0.1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_size = x.shape[-2:]
        feats = self.encoder(x)
        return self.decoder(feats, out_size)
