"""ConvNeXt-Tiny U-Net plaque baseline.

Uses a torchvision ImageNet-pretrained ConvNeXt-Tiny encoder
(96/192/384/768 channels at strides 4/8/16/32) and a light four-stage U-Net
decoder, producing full-resolution logits.  The optional presence branch
mirrors the ``mask + existence score`` output of SPC-Net.

Inputs are grayscale in ``[0, 1]``; ImageNet normalisation is applied inside
the model, and the 1-channel stem is obtained by summing the RGB kernels.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from .common import adapt_first_conv
from .decoder import FourStageDecoder, upsample_logits


class ConvNeXtUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        decoder_channels: tuple[int, int, int] = (256, 128, 64),
        with_presence: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        try:
            net = convnext_tiny(weights=weights)
        except Exception as exc:  # noqa: BLE001 - offline training machines
            warnings.warn(
                f"Could not load ConvNeXt-Tiny pretrained weights ({exc}). "
                "Falling back to random initialisation.",
                RuntimeWarning,
            )
            net = convnext_tiny(weights=None)

        self.features = net.features
        stem = self.features[0][0]
        self.features[0][0] = adapt_first_conv(stem, in_channels)
        self.register_buffer("mean", torch.tensor(0.449))
        self.register_buffer("std", torch.tensor(0.226))

        self.with_presence = bool(with_presence)

        taps, channels = self._discover_taps(in_channels)
        self.taps = taps
        c4 = channels[-1]

        self.decoder = FourStageDecoder(channels, decoder_channels)
        self.head = nn.Conv2d(self.decoder.out_channels, out_channels, 1)

        if self.with_presence:
            self.presence = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(c4, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
            )
        else:
            self.presence = None

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _discover_taps(self, in_channels: int) -> tuple[list[int], list[int]]:
        was_training = self.features.training
        self.features.eval()
        x = torch.zeros(1, in_channels, 128, 128)
        by_stride: dict[int, tuple[int, int]] = {}
        for index, block in enumerate(self.features):
            x = block(x)
            stride = max(1, 128 // x.shape[-1])
            by_stride[stride] = (index, x.shape[1])
        self.features.train(was_training)

        chosen = [s for s in (4, 8, 16, 32) if s in by_stride]
        if len(chosen) < 4:  # fall back to the four deepest available stages
            chosen = sorted(by_stride)[-4:]
        indices = [by_stride[s][0] for s in chosen]
        channels = [by_stride[s][1] for s in chosen]
        return indices, channels

    # ------------------------------------------------------------------
    def forward(self, image: torch.Tensor):
        x = (image - self.mean) / self.std
        feats = []
        tap_set = set(self.taps)
        for index, block in enumerate(self.features):
            x = block(x)
            if index in tap_set:
                feats.append(x)
        f4 = feats[-1]

        d1 = self.decoder(feats)
        logits = self.head(d1)
        logits = upsample_logits(logits, image.shape[-2:])
        if self.presence is None:
            return logits
        return {"mask": logits, "exist": self.presence(f4).squeeze(1)}
