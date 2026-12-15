"""U-Net with torchvision ResNet-50/152 encoders (dataset paper models B/C).

``arch`` selects the encoder.  ImageNet weights are adapted to a 1-channel
stem by summing the RGB kernels.  ``freeze_encoder=True`` keeps the encoder
(and its BatchNorm statistics) fixed, matching the dataset paper's frozen
encoder protocol; the default is fine-tuning.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torchvision.models import (
    ResNet50_Weights,
    ResNet152_Weights,
    resnet50,
    resnet152,
)

from ..common import adapt_first_conv
from ..decoder import FourStageDecoder, upsample_logits

_WEIGHTS = {
    "resnet50": ResNet50_Weights.DEFAULT,
    "resnet152": ResNet152_Weights.DEFAULT,
}
_BUILDERS = {
    "resnet50": resnet50,
    "resnet152": resnet152,
}
_CHANNELS = {
    # bottleneck ResNets: layer1..layer4 channels
    "resnet50": (256, 512, 1024, 2048),
    "resnet152": (256, 512, 1024, 2048),
}


class ResNetUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        arch: str = "resnet50",
        pretrained: bool = True,
        decoder_channels: tuple[int, int, int] = (256, 128, 64),
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        arch = str(arch).lower()
        if arch not in _BUILDERS:
            raise ValueError(f"arch must be one of {sorted(_BUILDERS)}, got {arch!r}")
        self.arch = arch

        weights = _WEIGHTS[arch] if pretrained else None
        try:
            net = _BUILDERS[arch](weights=weights)
        except Exception as exc:  # noqa: BLE001 - offline training machines
            warnings.warn(
                f"Could not load {arch} pretrained weights ({exc}). "
                "Falling back to random initialisation.",
                RuntimeWarning,
            )
            net = _BUILDERS[arch](weights=None)

        # The classifier is unused; remove it so it is not optimised/counted.
        net.fc = nn.Identity()
        net.conv1 = adapt_first_conv(net.conv1, in_channels)
        self.encoder = net
        self.register_buffer("mean", torch.tensor(0.449))
        self.register_buffer("std", torch.tensor(0.226))

        self.decoder = FourStageDecoder(list(_CHANNELS[arch]), decoder_channels)
        self.head = nn.Conv2d(self.decoder.out_channels, out_channels, 1)

        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        enc = self.encoder
        x = enc.relu(enc.bn1(enc.conv1(x)))
        x = enc.maxpool(x)
        f1 = enc.layer1(x)
        f2 = enc.layer2(f1)
        f3 = enc.layer3(f2)
        f4 = enc.layer4(f3)
        d1 = self.decoder([f1, f2, f3, f4])
        logits = self.head(d1)
        return upsample_logits(logits, image.shape[-2:])


__all__ = ["ResNetUNet"]
