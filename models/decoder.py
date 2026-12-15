"""Shared convolutional decoder for pretrained-encoder models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNReLU, upsample_to


class FourStageDecoder(nn.Module):
    """Top-down decoder over four encoder stages (strides 4/8/16/32).

    ``encoder_channels`` are ordered from the finest to the coarsest stage.
    """

    def __init__(
        self,
        encoder_channels: list[int],
        decoder_channels: tuple[int, int, int] = (256, 128, 64),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        d3, d2, d1 = decoder_channels
        self.dec3 = ConvBNReLU(c4 + c3, d3, 3)
        self.dec2 = ConvBNReLU(d3 + c2, d2, 3)
        self.dec1 = ConvBNReLU(d2 + c1, d1, 3)
        self.refine = nn.Sequential(
            ConvBNReLU(d1, d1, 3), ConvBNReLU(d1, d1, 3)
        )
        self.out_channels = d1

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3, f4 = feats
        d3 = self.dec3(torch.cat([upsample_to(f4, f3), f3], dim=1))
        d2 = self.dec2(torch.cat([upsample_to(d3, f2), f2], dim=1))
        d1 = self.dec1(torch.cat([upsample_to(d2, f1), f1], dim=1))
        return self.refine(d1)


def upsample_logits(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if logits.shape[-2:] == tuple(size):
        return logits
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
