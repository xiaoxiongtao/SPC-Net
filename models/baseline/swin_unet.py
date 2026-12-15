"""Swin-UNet baseline — reference implementation, not the official code; no pretrained weights.

A compact, self-contained 2D Swin-UNet:

  * Patch embedding with patch size 4.
  * Four Swin Transformer stages with **shifted-window** multi-head
    self-attention (window size 8, shift size 4, relative position bias).
    Window attention is implemented manually with ``view`` / ``permute`` and
    ``softmax`` (no einops).
  * Patch merging between stages (2x2 downsample, channel doubling).
  * Patch-expanding decoder with skip connections and a light full-resolution
    head.

Design notes / fidelity caveats
-------------------------------
  * The MLP ratio defaults to 2.0 (the official Swin uses 4.0) to keep the
    parameter count comfortably below 40M at ``base_channels=32``.
  * ``depth`` follows the shared baseline API and sets the number of Swin
    blocks **per stage** (``max(1, depth // 2)``, i.e. 2 by default). This is a
    light re-interpretation of the usual fixed ``(2, 2, 2, 2)`` schedule;
    pass ``depths=(...)`` to override explicitly.
  * Inputs are padded internally to a multiple of 32 and cropped back, so
    non-square sizes such as 256x512 are supported.
  * No external pretrained weights; ``forward`` returns LOGITS of shape
    ``[B, out_channels, H, W]`` (no sigmoid).

Only ``torch`` / ``torch.nn`` / ``torch.nn.functional`` are required.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SwinUNet"]


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Split ``[B, H, W, C]`` into non-overlapping windows.

    Returns ``[B*nH*nW, window_size, window_size, C]``.
    """
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size, window_size, c)


def window_reverse(
    windows: torch.Tensor, window_size: int, h: int, w: int
) -> torch.Tensor:
    """Inverse of :func:`window_partition`, returns ``[B, H, W, C]``."""
    b = windows.shape[0] // (h * w // (window_size * window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(b, h, w, -1)


class DropPath(nn.Module):
    """Stochastic depth (identity at inference or when ``p == 0``)."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, device=x.device, dtype=x.dtype) < keep
        return x * mask / keep


class Mlp(nn.Module):
    """Two-layer GELU MLP used inside transformer blocks."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class WindowAttention(nn.Module):
    """Multi-head self-attention inside windows, with relative position bias.

    ``x`` has shape ``[B*nW, M, C]`` where ``M = window_size**2``. ``mask`` is
    the optional shifted-window attention mask ``[nW, M, M]``.
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)

        # Relative position bias table, indexed by (dh, dw) offsets.
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)  # [2, M]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # [M, M, 2]
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)  # [M, M]
        self.register_buffer(
            "relative_position_index", relative_position_index, persistent=False
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B_, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)  # [B_, heads, N, N]

        bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ]
        bias = bias.view(n, n, self.num_heads).permute(2, 0, 1).contiguous()
        attn = attn + bias.unsqueeze(0)

        if mask is not None:
            n_windows = mask.shape[0]
            attn = attn.view(
                b_ // n_windows, n_windows, self.num_heads, n, n
            ) + mask.unsqueeze(1).unsqueeze(0).to(dtype=attn.dtype)
            attn = attn.view(-1, self.num_heads, n, n)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        return self.proj_drop(self.proj(out))


class SwinTransformerBlock(nn.Module):
    """Swin block: window attention (+ shift) followed by an MLP, both residual."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size if window_size > 1 else 0
        if not (0 <= self.shift_size < window_size):
            raise ValueError("shift_size must be in [0, window_size)")

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim,
            window_size,
            num_heads,
            qkv_bias=qkv_bias,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout=dropout)

        self._mask_cache: dict = {}

    def _get_attention_mask(
        self, h: int, w: int, device: torch.device
    ) -> torch.Tensor:
        """Build/cache the shifted-window region mask ``[nW, M, M]``."""
        key = (h, w, str(device))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached

        ws = self.window_size
        shift = self.shift_size
        img_mask = torch.zeros((1, h, w, 1), device=device, dtype=torch.float32)

        h_slices = (
            slice(0, -ws),
            slice(-ws, -shift),
            slice(-shift, None),
        )
        w_slices = (
            slice(0, -ws),
            slice(-ws, -shift),
            slice(-shift, None),
        )
        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                img_mask[:, h_slice, w_slice, :] = count
                count += 1

        mask_windows = window_partition(img_mask, ws)
        mask_windows = mask_windows.view(-1, ws * ws)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
            attn_mask == 0, 0.0
        )
        self._mask_cache[key] = attn_mask
        return attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, C]
        b, h, w, c = x.shape
        shortcut = x
        x = self.norm1(x)

        # Pad so H and W are multiples of the window size.
        pad_bottom = (self.window_size - h % self.window_size) % self.window_size
        pad_right = (self.window_size - w % self.window_size) % self.window_size
        if pad_bottom or pad_right:
            x = F.pad(x, (0, 0, 0, pad_right, 0, pad_bottom))
        hp, wp = x.shape[1], x.shape[2]

        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
            mask = self._get_attention_mask(hp, wp, x.device)
        else:
            shifted_x = x
            mask = None

        windows = window_partition(shifted_x, self.window_size)
        windows = windows.view(-1, self.window_size * self.window_size, c)
        windows = self.attn(windows, mask)
        shifted_x = window_reverse(windows, self.window_size, hp, wp)

        if self.shift_size > 0:
            x = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted_x

        if pad_bottom or pad_right:
            x = x[:, :h, :w].contiguous()

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """Non-overlapping conv patch embedding; returns channels-last tokens."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # [B, C, H/p, W/p]
        x = x.permute(0, 2, 3, 1).contiguous()  # [B, H/p, W/p, C]
        return self.norm(x)


class PatchMerging(nn.Module):
    """2x2 patch merging: concatenate 4 neighbours and project to 2*C."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        pad_bottom = h % 2
        pad_right = w % 2
        if pad_bottom or pad_right:
            x = F.pad(x, (0, 0, 0, pad_right, 0, pad_bottom))
            h, w = h + pad_bottom, w + pad_right

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)  # [B, H/2, W/2, 4C]
        x = self.norm(x)
        return self.reduction(x)


class PatchExpand(nn.Module):
    """2x2 patch expanding + skip concatenation + channel projection.

    Input ``[B, H, W, dim]`` and skip ``[B, 2H, 2W, dim_out]``; output
    ``[B, 2H, 2W, dim_out]``.
    """

    def __init__(self, dim: int, dim_out: int):
        super().__init__()
        self.dim_out = dim_out
        self.expand = nn.Linear(dim, dim_out * 4)
        self.norm = nn.LayerNorm(dim_out)
        self.reduce = nn.Linear(dim_out * 2, dim_out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        x = self.expand(x)  # [B, H, W, 4*dim_out]
        x = x.view(b, h, w, 2, 2, self.dim_out)
        # [B, H, 2, W, 2, C] -> [B, 2H, 2W, C]
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, 2 * h, 2 * w, self.dim_out)
        x = self.norm(x)
        x = torch.cat([x, skip], dim=-1)
        return self.reduce(x)


class SwinUNet(nn.Module):
    """Swin-UNet: shifted-window transformer encoder/decoder for segmentation.

    Parameters
    ----------
    in_channels:
        Number of input image channels.
    out_channels:
        Number of output logits channels.
    base_channels:
        CNN width scale; the transformer embedding dimension defaults to
        ``4 * base_channels``.
    depth:
        Sets the number of Swin blocks per stage as ``max(1, depth // 2)``.
    img_size:
        Nominal ``(H, W)``; stored for interface compatibility. Any input size
        is padded to a multiple of 32 internally and cropped back.
    **kwargs:
        Optional overrides: ``embed_dim``, ``window_size``, ``depths``,
        ``mlp_ratio``, ``drop_rate``, ``attn_drop_rate``, ``drop_path_rate``.
        Extra keys are ignored.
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
        window_size = int(kwargs.pop("window_size", 8))
        mlp_ratio = float(kwargs.pop("mlp_ratio", 2.0))
        drop_rate = float(kwargs.pop("drop_rate", 0.0))
        attn_drop_rate = float(kwargs.pop("attn_drop_rate", 0.0))
        drop_path_rate = float(kwargs.pop("drop_path_rate", 0.0))

        depths = kwargs.pop("depths", None)
        if depths is None:
            blocks_per_stage = max(1, depth // 2)
            depths = (blocks_per_stage,) * 4
        depths = tuple(int(d) for d in depths)
        if len(depths) != 4:
            raise ValueError("SwinUNet expects exactly 4 stages")
        self.depths = depths
        self.window_size = window_size

        dims = [embed_dim * (2 ** i) for i in range(4)]
        self.dims = dims

        num_heads = []
        for dim in dims:
            heads = max(1, dim // 32)
            heads = min(heads, dim)
            while dim % heads != 0:
                heads -= 1
            num_heads.append(heads)
        self.num_heads = tuple(num_heads)

        # Encoder ---------------------------------------------------------
        self.patch_embed = PatchEmbed(in_channels, dims[0], patch_size=4)

        self.stages = nn.ModuleList()
        for stage_idx in range(4):
            blocks = []
            for block_idx in range(depths[stage_idx]):
                # Alternate no-shift / shifted windows within each stage.
                if block_idx % 2 == 0 or window_size <= 1:
                    shift = 0
                else:
                    shift = window_size // 2
                blocks.append(
                    SwinTransformerBlock(
                        dim=dims[stage_idx],
                        num_heads=num_heads[stage_idx],
                        window_size=window_size,
                        shift_size=shift,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=True,
                        dropout=drop_rate,
                        attn_dropout=attn_drop_rate,
                        drop_path=drop_path_rate,
                    )
                )
            self.stages.append(nn.ModuleList(blocks))

        self.patch_merges = nn.ModuleList(
            [PatchMerging(dims[i]) for i in range(3)]
        )

        # Decoder ---------------------------------------------------------
        self.dec3 = PatchExpand(dims[3], dims[2])  # /32 -> /16
        self.dec2 = PatchExpand(dims[2], dims[1])  # /16 -> /8
        self.dec1 = PatchExpand(dims[1], dims[0])  # /8  -> /4

        # Light head: 1x1 projection at full resolution, then a 3x3 classifier.
        self.final_up = nn.Sequential(
            nn.Conv2d(dims[0], base_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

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
        # Restore conv bias initialisation where present (kaiming above only
        # touches weights via the functional call on ``weight``).
        for module in self.modules():
            if isinstance(module, nn.Conv2d) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _run_stage(self, stage_idx: int, x: torch.Tensor) -> torch.Tensor:
        for block in self.stages[stage_idx]:
            x = block(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h_in, w_in = x.shape

        # Pad to a multiple of 32 so all four downsampling steps are exact.
        pad_bottom = (-h_in) % 32
        pad_right = (-w_in) % 32
        if pad_bottom or pad_right:
            x = F.pad(x, (0, pad_right, 0, pad_bottom))
        h, w = x.shape[-2:]

        x0 = self.patch_embed(x)  # /4
        s1 = self._run_stage(0, x0)  # /4
        s2 = self._run_stage(1, self.patch_merges[0](s1))  # /8
        s3 = self._run_stage(2, self.patch_merges[1](s2))  # /16
        s4 = self._run_stage(3, self.patch_merges[2](s3))  # /32

        d3 = self.dec3(s4, s3)  # /16
        d2 = self.dec2(d3, s2)  # /8
        d1 = self.dec1(d2, s1)  # /4

        d1 = d1.permute(0, 3, 1, 2).contiguous()  # [B, C, H/4, W/4]
        d1 = F.interpolate(d1, size=(h, w), mode="bilinear", align_corners=False)
        logits = self.head(self.final_up(d1))

        # Crop any padding and guarantee the input resolution.
        return logits[:, :, :h_in, :w_in]
