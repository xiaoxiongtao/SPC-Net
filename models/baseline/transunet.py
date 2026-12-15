"""TransUNet baseline — reference implementation, not the official code; no pretrained weights.

A compact, self-contained TransUNet for 2D carotid ultrasound segmentation:

  * ResNet-like CNN encoder implemented manually (stem + three residual stages,
    stride 2 downsampling between stages). ``base_channels`` scales the widths
    (``base, 2*base, 4*base``).
  * ViT bottleneck: 1x1 "patch embedding" of the /16 feature map (one token per
    /16 spatial cell, as in the hybrid TransUNet), on-the-fly 2D sinusoidal
    positional encoding, and pre-norm transformer blocks with manually
    implemented multi-head self-attention.
  * U-Net decoder with bilinear upsampling, skip connections and a 1x1
    segmentation head.

``forward`` returns LOGITS of shape ``[B, out_channels, H, W]`` (no sigmoid).
Arbitrary (non-square) input sizes are supported; skip connections are aligned
with bilinear interpolation and the prediction is resized back to the input
resolution.

Only ``torch`` / ``torch.nn`` / ``torch.nn.functional`` are required.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TransUNet"]


def _sincos_2d_pos_embed(
    embed_dim: int,
    grid_h: int,
    grid_w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """2D sinusoidal positional embedding of shape ``[1, grid_h*grid_w, embed_dim]``."""
    # Use as many sin/cos frequency pairs as possible; pad if embed_dim % 4 != 0.
    quarter = max(embed_dim // 4, 1)
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0 ** omega)  # [quarter]

    pos_h = torch.arange(grid_h, device=device, dtype=torch.float32).unsqueeze(1)
    pos_w = torch.arange(grid_w, device=device, dtype=torch.float32).unsqueeze(1)
    out_h = pos_h * omega.unsqueeze(0)  # [grid_h, quarter]
    out_w = pos_w * omega.unsqueeze(0)  # [grid_w, quarter]

    emb_h = torch.cat([torch.sin(out_h), torch.cos(out_h)], dim=1)  # [grid_h, 2q]
    emb_w = torch.cat([torch.sin(out_w), torch.cos(out_w)], dim=1)  # [grid_w, 2q]

    emb = torch.cat(
        [
            emb_h.unsqueeze(1).expand(grid_h, grid_w, 2 * quarter),
            emb_w.unsqueeze(0).expand(grid_h, grid_w, 2 * quarter),
        ],
        dim=-1,
    ).reshape(1, grid_h * grid_w, 4 * quarter)

    if emb.shape[-1] < embed_dim:
        emb = F.pad(emb, (0, embed_dim - emb.shape[-1]))
    elif emb.shape[-1] > embed_dim:
        emb = emb[..., :embed_dim]
    return emb.to(dtype=dtype)


class BasicBlock(nn.Module):
    """Standard ResNet basic block (two 3x3 convolutions + identity shortcut)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ConvBlock(nn.Module):
    """Two 3x3 conv-BN-ReLU layers used in the decoder."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHeadSelfAttention(nn.Module):
    """Manual multi-head self-attention (no einops / external packages)."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)  # [B, heads, N, N]
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block (attention + MLP, both residual)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransUNet(nn.Module):
    """TransUNet: CNN encoder + ViT bottleneck + U-Net decoder.

    Parameters
    ----------
    in_channels:
        Number of input image channels.
    out_channels:
        Number of output logits channels.
    base_channels:
        Width multiplier for the CNN encoder and the transformer
        (``embed_dim = 4 * base_channels`` by default).
    depth:
        Number of transformer encoder blocks.
    img_size:
        Nominal ``(H, W)``. Stored for interface compatibility; the positional
        encoding is generated on the fly, so any input size works.
    **kwargs:
        ``embed_dim``, ``num_heads``, ``mlp_ratio``, ``dropout`` are optional
        overrides. Extra keys are ignored so the shared baseline builder can
        pass generic configuration.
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
        self.img_size = tuple(img_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth

        embed_dim = int(kwargs.pop("embed_dim", max(base_channels * 4, 32)))
        mlp_ratio = float(kwargs.pop("mlp_ratio", 4.0))
        dropout = float(kwargs.pop("dropout", 0.0))

        num_heads = int(kwargs.pop("num_heads", max(1, embed_dim // 32)))
        num_heads = min(max(1, num_heads), embed_dim)
        while embed_dim % num_heads != 0:
            num_heads -= 1

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        stem_ch = max(base_channels // 2, 8)
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # ------------------------------------------------------------------
        # CNN encoder (ResNet-like). stem_conv keeps a /2 feature for a skip.
        # ------------------------------------------------------------------
        self.stem_conv = nn.Sequential(
            nn.Conv2d(in_channels, stem_ch, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU(inplace=True),
        )  # /2
        self.stem_pool = nn.MaxPool2d(3, stride=2, padding=1)  # /4

        self.layer1 = nn.Sequential(BasicBlock(stem_ch, c1), BasicBlock(c1, c1))  # /4
        self.layer2 = nn.Sequential(
            BasicBlock(c1, c2, stride=2), BasicBlock(c2, c2)
        )  # /8
        self.layer3 = nn.Sequential(
            BasicBlock(c2, c3, stride=2), BasicBlock(c3, c3)
        )  # /16

        # ------------------------------------------------------------------
        # ViT bottleneck on the /16 feature map (one token per spatial cell).
        # ------------------------------------------------------------------
        self.patch_embed = nn.Conv2d(c3, embed_dim, kernel_size=1, stride=1)
        self.encoder_norm = nn.LayerNorm(embed_dim)
        self.encoder = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(max(1, depth))
            ]
        )

        # ------------------------------------------------------------------
        # Decoder (bilinear upsampling + skip connections).
        # ------------------------------------------------------------------
        self.dec3 = ConvBlock(embed_dim + c2, c2)  # /16 -> /8
        self.dec2 = ConvBlock(c2 + c1, c1)  # /8 -> /4
        self.dec1 = ConvBlock(c1 + stem_ch, stem_ch)  # /4 -> /2
        self.head = nn.Conv2d(stem_ch, out_channels, kernel_size=1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h_in, w_in = x.shape

        stem = self.stem_conv(x)  # [B, stem_ch, H/2, W/2]
        f1 = self.layer1(self.stem_pool(stem))  # [B, c1, H/4, W/4]
        f2 = self.layer2(f1)  # [B, c2, H/8, W/8]
        f3 = self.layer3(f2)  # [B, c3, H/16, W/16]

        # Patch embedding -> tokens [B, N, C].
        tokens = self.patch_embed(f3)
        gh, gw = tokens.shape[-2], tokens.shape[-1]
        tokens = tokens.flatten(2).transpose(1, 2).contiguous()
        tokens = tokens + _sincos_2d_pos_embed(
            self.embed_dim, gh, gw, tokens.device, tokens.dtype
        )

        for block in self.encoder:
            tokens = block(tokens)
        tokens = self.encoder_norm(tokens)

        feat = tokens.transpose(1, 2).reshape(b, self.embed_dim, gh, gw)

        # Decoder with skip connections; resize to each skip's resolution so
        # non-divisible input sizes are handled gracefully.
        up = F.interpolate(feat, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        up = self.dec3(torch.cat([up, f2], dim=1))

        up = F.interpolate(up, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        up = self.dec2(torch.cat([up, f1], dim=1))

        up = F.interpolate(up, size=stem.shape[-2:], mode="bilinear", align_corners=False)
        up = self.dec1(torch.cat([up, stem], dim=1))

        up = F.interpolate(up, size=(h_in, w_in), mode="bilinear", align_corners=False)
        return self.head(up)
