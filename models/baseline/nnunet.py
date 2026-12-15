"""nnU-Net-style 2D baseline.

This is the 2D network architecture used by nnU-Net (instance normalization,
LeakyReLU, encoder-decoder with skip connections, optional deep supervision),
not the official self-configuring pipeline (preprocessing, planner, 5-fold
ensembling and post-processing).  Use the official ``nnunetv2`` package if
you need exact nnU-Net numbers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), ConvBlock(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class NNUNet2D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 5,
        deep_supervision: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.depth = int(depth)
        self.deep_supervision = bool(deep_supervision)

        self.inc = ConvBlock(in_channels, base_channels)

        self.downs = nn.ModuleList()
        ch = base_channels
        for _ in range(self.depth):
            self.downs.append(Down(ch, ch * 2))
            ch *= 2

        self.ups = nn.ModuleList()
        self.ds_heads = nn.ModuleList()
        for _ in range(self.depth):
            self.ups.append(Up(ch, ch // 2))
            ch //= 2
            if self.deep_supervision:
                self.ds_heads.append(nn.Conv2d(ch, out_channels, 1))

        self.outc = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x: torch.Tensor):
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        x = skips[-1]
        ds_outputs = []
        for i, up in enumerate(self.ups):
            x = up(x, skips[-2 - i])
            if self.deep_supervision and i < len(self.ds_heads):
                ds_outputs.append(self.ds_heads[i](x))

        logits = self.outc(x)
        if self.deep_supervision:
            # Highest-resolution output first; auxiliary outputs follow.
            return logits, ds_outputs
        return logits


NNUNet = NNUNet2D

__all__ = ["NNUNet2D", "NNUNet"]
