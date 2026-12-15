"""UNet++ baseline (nested skip pathways, single output, no deep supervision)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import DoubleConv, Down


class UNetPlusPlus(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
    ):
        super().__init__()
        self.depth = depth
        self.inc = DoubleConv(in_channels, base_channels)

        self.downs = nn.ModuleList()
        ch = base_channels
        for _ in range(depth):
            self.downs.append(Down(ch, ch * 2))
            ch *= 2

        # Node (i, j): level i, nested depth j.  Its inputs are the upsampled
        # node (i+1, j-1) (base*2^(i+1) channels) and node (i, j-1)
        # (base*2^i channels).
        self.node_convs = nn.ModuleDict()
        for i in range(depth):
            for j in range(1, depth - i + 1):
                level_ch = base_channels * (2 ** i)
                in_ch = base_channels * (2 ** (i + 1)) + level_ch
                self.node_convs[f"{i}_{j}"] = DoubleConv(in_ch, level_ch)

        self.outc = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [self.inc(x)]
        for down in self.downs:
            feats.append(down(feats[-1]))

        nodes: dict[tuple[int, int], torch.Tensor] = {
            (i, 0): feats[i] for i in range(self.depth + 1)
        }

        for j in range(1, self.depth + 1):
            for i in range(self.depth - j + 1):
                lower = nodes[(i + 1, j - 1)]
                left = nodes[(i, j - 1)]
                up = F.interpolate(
                    lower, size=left.shape[-2:], mode="bilinear", align_corners=False
                )
                nodes[(i, j)] = self.node_convs[f"{i}_{j}"](
                    torch.cat([up, left], dim=1)
                )

        return self.outc(nodes[(0, self.depth)])
