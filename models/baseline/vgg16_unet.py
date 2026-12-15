"""U-Net with a torchvision VGG16 encoder (dataset paper model A).

The encoder is ImageNet-pretrained and the 1-channel stem is obtained by
summing the RGB kernels, as in the ConvNeXt models.  ``freeze_encoder=True``
keeps the encoder (and its BatchNorm statistics) fixed, matching the dataset
paper's frozen-encoder protocol; the default is fine-tuning.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torchvision.models import VGG16_Weights, vgg16

from ..common import ConvBNReLU, adapt_first_conv, upsample_to
from ..decoder import upsample_logits


class VGG16UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        pretrained: bool = True,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        weights = VGG16_Weights.DEFAULT if pretrained else None
        try:
            net = vgg16(weights=weights)
        except Exception as exc:  # noqa: BLE001 - offline training machines
            warnings.warn(
                f"Could not load VGG16 pretrained weights ({exc}). "
                "Falling back to random initialisation.",
                RuntimeWarning,
            )
            net = vgg16(weights=None)

        self.features = net.features
        self.features[0] = adapt_first_conv(self.features[0], in_channels)
        self.register_buffer("mean", torch.tensor(0.449))
        self.register_buffer("std", torch.tensor(0.226))

        # relu outputs at /2, /4, /8, /16 (block4) and /16 (block5)
        self.taps = (3, 8, 15, 22, 29)

        self.dec4 = ConvBNReLU(512 + 512, 512, 3)
        self.dec3 = ConvBNReLU(512 + 256, 256, 3)
        self.dec2 = ConvBNReLU(256 + 128, 128, 3)
        self.dec1 = ConvBNReLU(128 + 64, 64, 3)
        self.refine = nn.Sequential(
            ConvBNReLU(64, 64, 3),
            ConvBNReLU(64, 64, 3),
        )
        self.head = nn.Conv2d(64, out_channels, 1)

        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            for parameter in self.features.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.features.eval()
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        feats: list[torch.Tensor] = []
        last = self.taps[-1]
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.taps:
                feats.append(x)
            if index == last:
                break
        f1, f2, f3, f4, f5 = feats

        d4 = self.dec4(torch.cat([upsample_to(f5, f4), f4], dim=1))
        d3 = self.dec3(torch.cat([upsample_to(d4, f3), f3], dim=1))
        d2 = self.dec2(torch.cat([upsample_to(d3, f2), f2], dim=1))
        d1 = self.dec1(torch.cat([upsample_to(d2, f1), f1], dim=1))
        d1 = self.refine(d1)
        logits = self.head(d1)
        return upsample_logits(logits, image.shape[-2:])


__all__ = ["VGG16UNet"]
