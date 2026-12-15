"""Plaque losses and objectives."""

from __future__ import annotations

import torch.nn as nn

from .dice_loss import DiceBCELoss, DiceLoss
from .objectives import SPCObjective, PlaqueSupervisedObjective

__all__ = [
    "DiceLoss",
    "DiceBCELoss",
    "PlaqueSupervisedObjective",
    "SPCObjective",
    "build_objective",
]


def build_objective(config: dict | None = None) -> nn.Module:
    """Create the plaque objective for model training.

    Any of the SPC-Net-specific switches (``ccm_enabled``, ``aux_weight``,
    ``consistency_weight``, ``positive_seg_only``) selects the multi-task
    objective; otherwise a plain Dice+BCE + presence objective is used.
    """
    cfg = dict((config or {}).get("loss", {}) or {})

    if (
        cfg.get("ccm_enabled", False)
        or float(cfg.get("aux_weight", 0.0)) > 0
        or float(cfg.get("consistency_weight", 0.0)) > 0
        or bool(cfg.get("positive_seg_only", False))
    ):
        return SPCObjective(
            seg_scale=float(cfg.get("seg_scale", 1.0)),
            exist_weight=float(cfg.get("exist_weight", 0.5)),
            dice_weight=float(cfg.get("dice_weight", 1.0)),
            bce_weight=float(cfg.get("bce_weight", 1.0)),
            empty_fp_weight=float(cfg.get("empty_fp_weight", 0.0)),
            aux_weight=float(cfg.get("aux_weight", 0.4)),
            ccm_enabled=bool(cfg.get("ccm_enabled", True)),
            ccm_mode=str(cfg.get("ccm_mode", "confidence")),
            ccm_normalize=bool(cfg.get("ccm_normalize", True)),
            loss_mode=str(cfg.get("loss_mode", "dice")),
            entropy_weight=float(cfg.get("entropy_weight", 0.0)),
            positive_seg_only=bool(cfg.get("positive_seg_only", False)),
            positive_weight=float(cfg.get("positive_weight", 1.0)),
            negative_weight=float(cfg.get("negative_weight", 1.0)),
            consistency_weight=float(cfg.get("consistency_weight", 0.0)),
            consistency_tau=float(cfg.get("consistency_tau", 0.002)),
        )

    return PlaqueSupervisedObjective(
        seg_scale=float(cfg.get("seg_scale", 1.0)),
        exist_weight=float(cfg.get("exist_weight", 0.5)),
        dice_weight=float(cfg.get("dice_weight", 1.0)),
        bce_weight=float(cfg.get("bce_weight", 1.0)),
        empty_fp_weight=float(cfg.get("empty_fp_weight", 0.0)),
        positive_weight=float(cfg.get("positive_weight", 1.0)),
        negative_weight=float(cfg.get("negative_weight", 1.0)),
    )
