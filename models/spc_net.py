"""SPC-Net: Segmentation-Presence Consistency Network for carotid plaque segmentation.

Architecture
------------
* Encoder: ImageNet-pretrained ConvNeXt-Tiny adapted to single-channel input.
* Decoder: four-stage convolutional U-Net decoder with a main segmentation
  head (stride 4) and three auxiliary heads (strides 8/16/32).  The four
  segmentation outputs are also used by the presence branch and for deep
  supervision.
* Presence branch: region-confidence fusion (``presence_mode="rcm"``).  Region
  weights are obtained by a softmax across the four segmentation outputs:

      p_i = softmax_i( downsample( sigmoid(s_i) ) )     (across the four levels)
      F_M = sum_i alpha_i * p_i * M                     (M = coarsest encoder map)

  ``F_M`` is pooled and passed to the binary presence classifier, so the
  classifier sees plaque-aware features rather than the whole image.  Other
  aggregation modes (``gap``, ``confident_pool``, ``rcm_v2``) are provided for
  the presence-branch ablations.

The segmentation and presence branches are trained jointly; the cross-task
consistency objective is implemented in
:class:`losses.objectives.SPCObjective`.  The forward returns
``{"mask", "exist", "aux"}``; ``aux`` holds the three coarser segmentation
logits.

Note: the region-confidence aggregation follows the RCM idea of Gan et al.
(IEEE JBHI 2025).  The backbone, decoder, binary plaque task and consistency
objective differ from that work.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from .common import ConvBNReLU, adapt_first_conv, upsample_to
from .decoder import upsample_logits


class SPCNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        decoder_channels: tuple[int, int, int] = (256, 128, 64),
        pretrained: bool = True,
        presence_mode: str = "rcm",
    ) -> None:
        super().__init__()
        if presence_mode not in {"rcm", "rcm_v2", "confident_pool", "gap"}:
            raise ValueError(
                "presence_mode must be 'rcm', 'rcm_v2', 'confident_pool' or 'gap'"
            )
        self.presence_mode = presence_mode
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
        self.features[0][0] = adapt_first_conv(self.features[0][0], in_channels)
        self.register_buffer("mean", torch.tensor(0.449))
        self.register_buffer("std", torch.tensor(0.226))

        self.taps, channels = self._discover_taps(in_channels)
        c1, c2, c3, c4 = channels
        d3, d2, d1 = decoder_channels

        # convolutional U-Net decoder (shared with the ConvNeXt-UNet baseline)
        self.dec3 = ConvBNReLU(c4 + c3, d3, 3)
        self.dec2 = ConvBNReLU(d3 + c2, d2, 3)
        self.dec1 = ConvBNReLU(d2 + c1, d1, 3)
        self.refine = nn.Sequential(ConvBNReLU(d1, d1, 3), ConvBNReLU(d1, d1, 3))

        # four segmentation outputs used by the RCM (strides 4/8/16/32)
        self.main_head = nn.Conv2d(d1, out_channels, 1)
        self.aux_heads = nn.ModuleList(
            [
                nn.Conv2d(d2, out_channels, 1),
                nn.Conv2d(d3, out_channels, 1),
                nn.Conv2d(c4, out_channels, 1),
            ]
        )

        if self.presence_mode in {"rcm", "rcm_v2"}:
            # Region Confidence Module (paper Eq. 1-2).
            self.rcm_alpha = nn.Parameter(torch.ones(4))

        if self.presence_mode == "rcm":
            self.presence = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(c4, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
            )
        elif self.presence_mode == "rcm_v2":
            # RCM-HR: f3 region fusion + [GAP, max, global, mask_area].
            self.presence = nn.Sequential(
                nn.Linear(3 * c3 + 1, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
            )
        elif self.presence_mode == "gap":
            # Plain GAP presence baseline: same head as RCM, but without
            # region-guided fusion of the four segmentation outputs.
            self.presence = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(c4, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
            )
        else:
            # CADP: confidence-aware foreground/background/global pooling.
            # [fg, bg, global, mask_area] -> binary presence.
            self.presence = nn.Sequential(
                nn.Linear(3 * c4 + 1, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
            )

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
        if len(chosen) < 4:
            chosen = sorted(by_stride)[-4:]
        indices = [by_stride[s][0] for s in chosen]
        channels = [by_stride[s][1] for s in chosen]
        return indices, channels

    # ------------------------------------------------------------------
    def forward(self, image: torch.Tensor):
        x = (image - self.mean) / self.std
        feats: list[torch.Tensor] = []
        tap_set = set(self.taps)
        for index, block in enumerate(self.features):
            x = block(x)
            if index in tap_set:
                feats.append(x)
        f1, f2, f3, f4 = feats

        d3 = self.dec3(torch.cat([upsample_to(f4, f3), f3], dim=1))
        d2 = self.dec2(torch.cat([upsample_to(d3, f2), f2], dim=1))
        d1 = self.dec1(torch.cat([upsample_to(d2, f1), f1], dim=1))
        ref = self.refine(d1)

        main_logits = self.main_head(ref)  # /4
        aux_logits = [
            self.aux_heads[0](d2),  # /8
            self.aux_heads[1](d3),  # /16
            self.aux_heads[2](f4),  # /32
        ]

        if self.presence_mode == "rcm":
            # RCM: region weights from the four segmentation outputs.
            region = [main_logits] + aux_logits
            probs = [
                F.adaptive_avg_pool2d(torch.sigmoid(level), f4.shape[-2:])
                for level in region
            ]
            weights = torch.softmax(torch.cat(probs, dim=1), dim=1)  # (B,4,h,w)
            fused = None
            for i in range(4):
                term = self.rcm_alpha[i] * weights[:, i : i + 1] * f4
                fused = term if fused is None else fused + term
            exist = self.presence(fused).squeeze(1)
        elif self.presence_mode == "rcm_v2":
            # RCM-HR: same region-softmax fusion, but at f3 (stride 16) and
            # with GAP + max + global + mask-area presence pooling.  The
            # higher-resolution map keeps small plaques from collapsing to a
            # single f4 cell.
            region = [main_logits] + aux_logits
            probs = [
                F.adaptive_avg_pool2d(torch.sigmoid(level), f3.shape[-2:])
                for level in region
            ]
            weights = torch.softmax(torch.cat(probs, dim=1), dim=1)
            fused = None
            for i in range(4):
                term = self.rcm_alpha[i] * weights[:, i : i + 1] * f3
                fused = term if fused is None else fused + term
            gap = fused.mean(dim=(2, 3))
            mx = fused.amax(dim=(2, 3))
            glob = f3.mean(dim=(2, 3))
            area = probs[0].mean(dim=(2, 3))
            exist = self.presence(torch.cat([gap, mx, glob, area], dim=1)).squeeze(1)
        elif self.presence_mode == "gap":
            # Plain GAP: pool the coarsest encoder feature only.
            exist = self.presence(f4).squeeze(1)
        else:
            # CADP: pool the encoder feature with the main segmentation mask.
            # Confident foreground/background regions are selected by
            # (2p-1)^2; the global branch keeps presence robust when the mask
            # is empty or uncertain.
            p = F.adaptive_avg_pool2d(torch.sigmoid(main_logits), f4.shape[-2:])
            confidence = (2.0 * p - 1.0).pow(2)
            fg_w = p * confidence
            bg_w = (1.0 - p) * confidence
            eps = 1e-6
            fg = (fg_w * f4).sum(dim=(2, 3)) / fg_w.sum(dim=(2, 3)).clamp_min(eps)
            bg = (bg_w * f4).sum(dim=(2, 3)) / bg_w.sum(dim=(2, 3)).clamp_min(eps)
            glob = f4.mean(dim=(2, 3))
            area = p.mean(dim=(2, 3))
            fused = torch.cat([fg, bg, glob, area], dim=1)
            exist = self.presence(fused).squeeze(1)

        return {
            "mask": upsample_logits(main_logits, image.shape[-2:]),
            "exist": exist,
            "aux": aux_logits,
        }
