"""MSEU-Net-style reference baseline (multi-scale squeeze-and-excitation U-Net).

This is a compact, self-contained re-implementation of the *architecture* of an
"MSEUnet"-style segmentation network: a U-Net encoder/decoder in which a
Squeeze-and-Excitation (SE) block follows every down-sampling and up-sampling
stage, plus a lightweight multi-scale (dilated) context module at the
bottleneck.

Fidelity caveats
----------------
* This is an architecture-level reference, not a copy of the authors' code.
  Details of the original channel schedule, SE reduction ratio, context module
  and regularisation are not reproduced exactly.
* The original MSEUnet work uses a patch-wise Dice loss during training.  That
  is a *training* choice, not part of the architecture, so it is not
  implemented here.  ``forward`` returns raw logits; apply ``sigmoid`` for
  probabilities and pair with any segmentation loss (Dice/BCE/...).
* ``depth`` controls the number of encoder/decoder stages.  With the default
  ``depth=4`` and ``base_channels=32`` the channel schedule is
  32 -> 64 -> 128 -> 256 -> 512, which is about 8M parameters.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MSEUNet", "SEBlock", "MultiScaleContext"]


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel recalibration (Hu et al., 2018)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=(2, 3), keepdim=True)
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(scale), inplace=True)))
        return x * scale


class DoubleConv(nn.Module):
    """(3x3 conv -> BN -> ReLU) x 2."""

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


class Down(nn.Module):
    """Down-sampling stage: max-pool -> double conv -> SE."""

    def __init__(self, in_channels: int, out_channels: int, se_ratio: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )
        self.se = SEBlock(out_channels, se_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.net(x))


class Up(nn.Module):
    """Up-sampling stage: transposed conv -> skip concat -> double conv -> SE."""

    def __init__(self, in_channels: int, out_channels: int, se_ratio: int = 8):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(out_channels * 2, out_channels)
        self.se = SEBlock(out_channels, se_ratio)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.se(self.conv(torch.cat([x, skip], dim=1)))


class MultiScaleContext(nn.Module):
    """Lightweight dilated multi-scale context block (bottleneck).

    A 1x1 reduction followed by parallel depth-wise dilated 3x3 convolutions
    and a 1x1 fusion.  This keeps the block cheap even with 512 channels.
    """

    def __init__(self, channels: int, dilations: tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        hidden = max(8, channels // 4)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(
                    hidden,
                    hidden,
                    kernel_size=3,
                    padding=d,
                    dilation=d,
                    groups=hidden,
                    bias=False,
                )
                for d in dilations
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(hidden * len(dilations), channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.reduce(x)
        z = torch.cat([branch(z) for branch in self.branches], dim=1)
        return x + self.project(z)


class MSEUNet(nn.Module):
    """Multi-scale SE U-Net returning segmentation logits ``[B, C, H, W]``."""

    task = "segmentation"

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        img_size: tuple[int, int] = (256, 512),
        **kwargs,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.depth = max(1, int(depth))
        self.img_size = tuple(img_size)
        self.se_ratio = int(kwargs.get("se_ratio", kwargs.get("reduction", 8)))

        self.inc = DoubleConv(self.in_channels, self.base_channels)
        self.inc_se = SEBlock(self.base_channels, self.se_ratio)

        self.downs = nn.ModuleList()
        channels = self.base_channels
        for _ in range(self.depth):
            self.downs.append(Down(channels, channels * 2, self.se_ratio))
            channels *= 2

        self.context = MultiScaleContext(
            channels, tuple(kwargs.get("dilations", (1, 2, 4)))
        )

        self.ups = nn.ModuleList()
        for _ in range(self.depth):
            self.ups.append(Up(channels, channels // 2, self.se_ratio))
            channels //= 2

        self.outc = nn.Conv2d(channels, self.out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        skips = [self.inc_se(self.inc(x))]
        for down in self.downs:
            skips.append(down(skips[-1]))

        z = self.context(skips[-1])
        for index, up in enumerate(self.ups):
            z = up(z, skips[-2 - index])

        logits = self.outc(z)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(
                logits, size=input_size, mode="bilinear", align_corners=False
            )
        return logits
