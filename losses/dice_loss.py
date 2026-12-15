"""Dice and Dice+BCE losses for binary segmentation (logits in, scalar out)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (prob * target).sum(dims)
        denom = prob.sum(dims) + target.sum(dims)
        dice = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)
        return dice.mean()


class DiceBCELoss(nn.Module):
    """Dice + BCE; optionally penalize any activation on empty-mask samples."""

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        empty_fp_weight: float = 0.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.empty_fp_weight = empty_fp_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target)

        dims = (1, 2, 3)
        inter = (prob * target).sum(dims)
        denom = prob.sum(dims) + target.sum(dims)
        dice = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)

        loss = self.dice_weight * dice.mean() + self.bce_weight * bce

        if self.empty_fp_weight > 0:
            empty = target.sum(dim=dims) == 0
            if empty.any():
                loss = loss + self.empty_fp_weight * prob[empty].mean()
        return loss
