"""Plain U-Net plaque baseline with an optional presence branch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNReLU


class _DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_channels, out_channels, 3),
            ConvBNReLU(out_channels, out_channels, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Standard U-Net with an optional global presence classifier."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        with_presence: bool = False,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.with_presence = bool(with_presence)

        widths = [base_channels * (2**i) for i in range(self.depth + 1)]
        self.encoders = nn.ModuleList()
        in_ch = in_channels
        for width in widths[:-1]:
            self.encoders.append(_DoubleConv(in_ch, width))
            in_ch = width
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(widths[-2], widths[-1])

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in range(self.depth - 1, -1, -1):
            self.upconvs.append(
                nn.ConvTranspose2d(widths[level + 1], widths[level], 2, stride=2)
            )
            self.decoders.append(_DoubleConv(widths[level] * 2, widths[level]))

        self.head = nn.Conv2d(widths[0], out_channels, 1)
        if self.with_presence:
            self.presence = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(widths[-1], 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
            )
        else:
            self.presence = None

    def forward(self, image: torch.Tensor):
        skips: list[torch.Tensor] = []
        x = image
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        bottleneck = x
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(
                    x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            x = decoder(torch.cat([x, skip], dim=1))

        logits = self.head(x)
        if logits.shape[-2:] != image.shape[-2:]:
            logits = F.interpolate(
                logits, size=image.shape[-2:], mode="bilinear", align_corners=False
            )
        if not self.with_presence:
            return logits
        return {"mask": logits, "exist": self.presence(bottleneck).squeeze(1)}
