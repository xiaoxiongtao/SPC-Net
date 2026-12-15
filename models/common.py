"""Building blocks shared by the plaque segmentation models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    """``Conv2d -> BatchNorm2d -> ReLU`` (bias disabled, BN follows)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
    ) -> None:
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


def upsample_to(x: torch.Tensor, ref: torch.Tensor | tuple[int, int]) -> torch.Tensor:
    """Bilinear resize of ``x`` to the spatial size of ``ref``."""
    size = ref.shape[-2:] if torch.is_tensor(ref) else ref
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def adapt_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Return a copy of ``conv`` accepting ``in_channels`` grayscale inputs.

    For a single channel the RGB kernels are summed, which is exact when a
    grayscale image is replicated to three channels.  Pretrained ImageNet
    weights therefore keep their activation statistics.
    """
    if conv.in_channels == in_channels:
        return conv
    weight = conv.weight.data
    if in_channels == 1:
        new_weight = weight.sum(dim=1, keepdim=True)
    else:
        new_weight = weight.mean(dim=1, keepdim=True).repeat(
            1, in_channels, 1, 1
        ) * (3.0 / in_channels)
    new_conv = nn.Conv2d(
        in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    new_conv.weight.data = new_weight
    if conv.bias is not None:
        new_conv.bias.data = conv.bias.data.clone()
    return new_conv
