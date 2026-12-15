"""HiFormer-style dual-branch 2D medical image segmentation network.

Reference implementation, not official code; no pretrained weights.

This is a compact, dependency-free re-implementation of the main ideas of
HiFormer (Heidari et al., 2023): a CNN encoder branch and a transformer
(Swin-like) encoder branch are run in parallel, fused hierarchically with
cross-attention, and decoded to full resolution.

Documented simplifications relative to the official HiFormer:

* The hierarchical fusion module computes cross-attention on a spatially
  pooled grid (at most ``max_grid`` x ``max_grid`` tokens) instead of dense
  token-to-token attention over the full feature map.  The attended response
  is upsampled and blended with the CNN features by a 3x3 convolution.  This
  keeps CPU memory bounded for large inputs such as 512x512.
* Swin windows are not shifted; each block uses non-overlapping window
  attention with a learned relative-position bias.  Window attention pads
  feature maps to a multiple of the window size and crops afterwards.
* The decoder is a compact progressive top-down fusion (1/32 -> 1/4) followed
  by bilinear upsampling to the input resolution, rather than the exact
  official decoder.

Only ``torch`` / ``torch.nn`` / ``torch.nn.functional`` are used; all tensor
reshaping is done manually (no einops).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "HiFormer",
    "CNNEncoderBranch",
    "SwinEncoderBranch",
    "WindowAttention",
    "SwinBlock",
    "PatchMerging",
    "CrossAttentionFusion",
    "HiFormerDecoder",
    "window_partition",
    "window_reverse",
]


def _num_heads(dim: int, head_dim: int = 32, max_heads: int = 8) -> int:
    """Pick a head count that divides ``dim`` and keeps head_dim near 32."""
    heads = max(1, min(max_heads, dim // head_dim))
    while dim % heads != 0:
        heads -= 1
    return max(1, heads)


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------


class ConvBNReLU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# CNN branch
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    """Standard two-conv residual block with projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class CNNEncoderBranch(nn.Module):
    """ResNet-like CNN encoder, features at strides 4, 8, 16, 32."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32):
        super().__init__()
        self.dims = [base_channels * (2 ** i) for i in range(4)]
        self.stem = ConvBNReLU(
            in_channels, self.dims[0], kernel_size=7, stride=2, padding=3
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stages = nn.ModuleList(
            [
                ResidualBlock(self.dims[0], self.dims[0], stride=1),
                ResidualBlock(self.dims[0], self.dims[1], stride=2),
                ResidualBlock(self.dims[1], self.dims[2], stride=2),
                ResidualBlock(self.dims[2], self.dims[3], stride=2),
            ]
        )

    def forward(self, x: torch.Tensor):
        x = self.pool(self.stem(x))
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats


# ---------------------------------------------------------------------------
# Swin-like transformer branch
# ---------------------------------------------------------------------------


def window_partition(x: torch.Tensor, window_size: int):
    """Split ``[B, C, H, W]`` into square windows.

    Returns ``(windows, (H_padded, W_padded))`` where windows has shape
    ``[B * nH * nW, window_size ** 2, C]``.
    """
    b, c, h, w = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    hp, wp = x.shape[2], x.shape[3]
    x = x.reshape(b, hp // window_size, window_size, wp // window_size, window_size, c)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size * window_size, c)
    return x, (hp, wp)


def window_reverse(
    windows: torch.Tensor, window_size: int, padded_h: int, padded_w: int
) -> torch.Tensor:
    """Inverse of :func:`window_partition`; returns ``[B, C, H, W]``."""
    n_h = padded_h // window_size
    n_w = padded_w // window_size
    b = windows.shape[0] // (n_h * n_w)
    c = windows.shape[-1]
    x = windows.reshape(b, n_h, n_w, window_size, window_size, c)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, padded_h, padded_w, c)
    return x.permute(0, 3, 1, 2).contiguous()


class WindowAttention(nn.Module):
    """Non-shifted multi-head window self-attention with relative bias."""

    def __init__(
        self, dim: int, num_heads: int, window_size: int, qkv_bias: bool = True
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        table_size = (2 * window_size - 1) * (2 * window_size - 1)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(table_size, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flat = torch.flatten(coords, 1)  # [2, ws*ws]
        relative = coords_flat[:, :, None] - coords_flat[:, None, :]
        relative += window_size - 1
        relative = relative.permute(1, 2, 0).contiguous()
        relative_index = (
            relative[..., 0] * (2 * window_size - 1) + relative[..., 1]
        )
        self.register_buffer(
            "relative_position_index", relative_index, persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ]
        bias = bias.reshape(n, n, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class SwinBlock(nn.Module):
    """Pre-norm transformer block with window attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, window_size)
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        shortcut = x
        tokens = self.norm1(x.flatten(2).transpose(1, 2))
        tokens = tokens.transpose(1, 2).reshape(b, c, h, w)
        windows, (hp, wp) = window_partition(tokens, self.window_size)
        windows = self.attn(windows)
        tokens = window_reverse(windows, self.window_size, hp, wp)[..., :h, :w]
        x = shortcut + tokens

        shortcut = x
        tokens = self.norm2(x.flatten(2).transpose(1, 2))
        tokens = self.mlp(tokens)
        tokens = tokens.transpose(1, 2).reshape(b, c, h, w)
        return shortcut + tokens


class PatchMerging(nn.Module):
    """Downsample by 2 and double channels (conv-based patch merging)."""

    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv2d(dim, out_dim, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))
        x = x.transpose(1, 2).reshape(b, c, h, w)
        return self.conv(x)


class SwinEncoderBranch(nn.Module):
    """Swin-like transformer encoder, features at strides 4, 8, 16, 32."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dims = [base_channels * (2 ** i) for i in range(4)]
        self.window_size = window_size
        self.patch_embed = nn.Conv2d(
            in_channels, self.dims[0], kernel_size=4, stride=4
        )
        self.patch_norm = nn.LayerNorm(self.dims[0])

        blocks_per_stage = max(1, depth // 2)
        self.stages = nn.ModuleList()
        for dim in self.dims:
            self.stages.append(
                nn.ModuleList(
                    [
                        SwinBlock(
                            dim,
                            num_heads=_num_heads(dim),
                            window_size=window_size,
                            mlp_ratio=mlp_ratio,
                            dropout=dropout,
                        )
                        for _ in range(blocks_per_stage)
                    ]
                )
            )
        self.merges = nn.ModuleList(
            [
                PatchMerging(self.dims[i], self.dims[i + 1])
                for i in range(len(self.dims) - 1)
            ]
        )

    def forward(self, x: torch.Tensor):
        x = self.patch_embed(x)
        b, c, h, w = x.shape
        x = self.patch_norm(x.flatten(2).transpose(1, 2))
        x = x.transpose(1, 2).reshape(b, c, h, w)

        feats = []
        for i, blocks in enumerate(self.stages):
            for block in blocks:
                x = block(x)
            feats.append(x)
            if i < len(self.merges):
                x = self.merges[i](x)
        return feats


# ---------------------------------------------------------------------------
# Hierarchical cross-attention fusion
# ---------------------------------------------------------------------------


class CrossAttentionFusion(nn.Module):
    """Fuse CNN (query) and transformer (key/value) features at one scale.

    Cross-attention is computed on a pooled token grid capped at
    ``max_grid`` x ``max_grid`` to bound memory, then upsampled, projected,
    and blended with the CNN features via a 3x3 convolution.
    """

    def __init__(
        self,
        cnn_dim: int,
        trans_dim: int,
        out_dim: int | None = None,
        max_grid: int = 32,
    ):
        super().__init__()
        out_dim = out_dim if out_dim is not None else cnn_dim
        self.out_dim = out_dim
        self.num_heads = _num_heads(out_dim)
        self.head_dim = out_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.max_grid = max_grid

        self.q_proj = nn.Conv2d(cnn_dim, out_dim, kernel_size=1)
        self.kv_proj = nn.Conv2d(trans_dim, out_dim * 2, kernel_size=1)
        self.attn_proj = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(
                cnn_dim + out_dim, out_dim, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, f_cnn: torch.Tensor, f_trans: torch.Tensor) -> torch.Tensor:
        if f_trans.shape[-2:] != f_cnn.shape[-2:]:
            f_trans = F.interpolate(
                f_trans, size=f_cnn.shape[-2:], mode="bilinear", align_corners=False
            )
        b, _, h, w = f_cnn.shape
        gh, gw = min(h, self.max_grid), min(w, self.max_grid)

        q_map = self.q_proj(f_cnn)
        kv_map = self.kv_proj(f_trans)
        if (gh, gw) != (h, w):
            q_map = F.adaptive_avg_pool2d(q_map, (gh, gw))
            kv_map = F.adaptive_avg_pool2d(kv_map, (gh, gw))

        q = q_map.flatten(2).transpose(1, 2)
        q = q.reshape(b, gh * gw, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)

        kv = kv_map.flatten(2).transpose(1, 2)
        kv = kv.reshape(b, gh * gw, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, gh * gw, self.out_dim)
        out = out.transpose(1, 2).reshape(b, self.out_dim, gh, gw)

        if (gh, gw) != (h, w):
            out = F.interpolate(
                out, size=(h, w), mode="bilinear", align_corners=False
            )
        out = self.attn_proj(out)
        return self.fuse(torch.cat([f_cnn, out], dim=1))


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class HiFormerDecoder(nn.Module):
    """Progressive top-down fusion from 1/32 to 1/4, then full resolution."""

    def __init__(
        self,
        in_dims,
        decoder_dim: int = 128,
        out_channels: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.lat = nn.ModuleList(
            [nn.Conv2d(dim, decoder_dim, kernel_size=1) for dim in in_dims]
        )
        self.fuse3 = ConvBNReLU(decoder_dim * 2, decoder_dim)
        self.fuse2 = ConvBNReLU(decoder_dim * 2, decoder_dim)
        self.fuse1 = ConvBNReLU(decoder_dim * 2, decoder_dim)
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(decoder_dim, out_channels, kernel_size=1)

    def forward(self, feats, out_size):
        f1, f2, f3, f4 = [lat(f) for lat, f in zip(self.lat, feats)]

        x = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse3(torch.cat([x, f3], dim=1))
        x = F.interpolate(x, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse2(torch.cat([x, f2], dim=1))
        x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse1(torch.cat([x, f1], dim=1))
        x = self.drop(x)

        logits = self.head(x)
        return F.interpolate(
            logits, size=out_size, mode="bilinear", align_corners=False
        )


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


class HiFormer(nn.Module):
    """Compact HiFormer-style dual-branch segmentation model.

    Args:
        in_channels: Number of input image channels.
        out_channels: Number of output logits channels (no activation).
        base_channels: Width of the first encoder stage. Both branches use
            widths ``base_channels * 2**i`` for stages at strides
            4, 8, 16, 32.
        depth: Total depth hint; blocks per stage = ``max(1, depth // 2)``.
        img_size: Nominal (H, W), kept for API compatibility. The network is
            fully convolutional and does not depend on it.
        **kwargs: Optional ``window_size``, ``max_grid``, ``mlp_ratio``,
            ``dropout``, ``decoder_dim``, ``decoder_dropout``.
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

        window_size = int(kwargs.pop("window_size", 8))
        max_grid = int(kwargs.pop("max_grid", 32))
        mlp_ratio = float(kwargs.pop("mlp_ratio", 4.0))
        dropout = float(kwargs.pop("dropout", 0.0))
        decoder_dim = kwargs.pop("decoder_dim", None)
        decoder_dropout = float(kwargs.pop("decoder_dropout", 0.0))

        self.cnn_branch = CNNEncoderBranch(in_channels, base_channels)
        self.transformer_branch = SwinEncoderBranch(
            in_channels,
            base_channels,
            depth=depth,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.fusion = nn.ModuleList(
            [
                CrossAttentionFusion(
                    cnn_dim=cnn_dim,
                    trans_dim=trans_dim,
                    out_dim=cnn_dim,
                    max_grid=max_grid,
                )
                for cnn_dim, trans_dim in zip(
                    self.cnn_branch.dims, self.transformer_branch.dims
                )
            ]
        )
        if decoder_dim is None:
            decoder_dim = max(64, min(256, base_channels * 4))
        self.decoder = HiFormerDecoder(
            self.cnn_branch.dims,
            decoder_dim=int(decoder_dim),
            out_channels=out_channels,
            dropout=decoder_dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_size = x.shape[-2:]
        cnn_feats = self.cnn_branch(x)
        trans_feats = self.transformer_branch(x)
        fused = [
            fusion(cnn_feat, trans_feat)
            for fusion, cnn_feat, trans_feat in zip(
                self.fusion, cnn_feats, trans_feats
            )
        ]
        return self.decoder(fused, out_size)
