"""Plaque segmentation and presence objectives.

Only the binary plaque task is kept in this standalone project.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_dict(outputs) -> dict:
    return outputs if isinstance(outputs, dict) else {"mask": outputs}


def _per_image_seg(
    logits: torch.Tensor,
    target: torch.Tensor,
    dice_weight: float = 1.0,
    bce_weight: float = 1.0,
    empty_fp_weight: float | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Dice+BCE (+ optional empty-mask FP term) for every image."""
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (prob * target).sum(dims)
    denom = prob.sum(dims) + target.sum(dims)
    dice = 1.0 - (2.0 * inter + eps) / (denom + eps)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dims)
    loss = dice_weight * dice + bce_weight * bce
    if empty_fp_weight is None:
        empty_fp_weight = 0.0
    if empty_fp_weight > 0:
        empty = (target.sum(dims) == 0).float()
        loss = loss + empty_fp_weight * prob.mean(dims) * empty
    return loss


def _binary_entropy(logits: torch.Tensor, dims=(1, 2, 3)) -> torch.Tensor:
    p = torch.sigmoid(logits)
    ent = -(p * torch.log(p.clamp_min(1e-6)) + (1.0 - p) * torch.log((1.0 - p).clamp_min(1e-6)))
    return ent.mean(dims)


class SPCObjective(nn.Module):
    """Segmentation-presence objective for SPC-Net.

    The total loss combines:

    * weighted Dice + BCE segmentation loss (positive/negative image weights
      and an optional empty-mask false-positive penalty),
    * deep supervision on the three auxiliary segmentation heads,
    * binary cross-entropy for image-level plaque presence, and
    * a segmentation-presence consistency term (symmetric MSE between the
      presence-head probability and a differentiable mask-evidence score q).

    ``ccm_mode`` optionally enables confidence-based sample weighting of the
    segmentation loss (``confidence``: ``w = p_true``; ``hard``: ``w = KL``),
    as in Gan et al., IEEE JBHI 2025.  It is disabled in the main config.

    ``positive_seg_only`` / ``positive_weight`` / ``negative_weight`` control
    the classification-to-segmentation emphasis.  ``consistency_weight`` adds
    the consistency MSE so that the two branches constrain each other without
    an inference-time gate.
    """

    def __init__(
        self,
        seg_scale: float = 1.0,
        exist_weight: float = 0.5,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        empty_fp_weight: float = 0.0,
        aux_weight: float = 0.4,
        ccm_enabled: bool = True,
        ccm_mode: str = "confidence",
        ccm_normalize: bool = True,
        ccm_min: float = 0.1,
        ccm_max: float = 5.0,
        loss_mode: str = "dice",
        entropy_weight: float = 0.0,
        positive_seg_only: bool = False,
        positive_weight: float = 1.0,
        negative_weight: float = 1.0,
        consistency_weight: float = 0.0,
        consistency_tau: float = 0.002,
    ) -> None:
        super().__init__()
        self.seg_scale = float(seg_scale)
        self.exist_weight = float(exist_weight)
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.empty_fp_weight = float(empty_fp_weight)
        self.aux_weight = float(aux_weight)
        self.ccm_enabled = bool(ccm_enabled)
        self.ccm_mode = str(ccm_mode).lower()
        self.ccm_normalize = bool(ccm_normalize)
        self.ccm_min = float(ccm_min)
        self.ccm_max = float(ccm_max)
        self.loss_mode = str(loss_mode).lower()
        self.entropy_weight = float(entropy_weight)
        self.positive_seg_only = bool(positive_seg_only)
        self.positive_weight = float(positive_weight)
        self.negative_weight = float(negative_weight)
        self.consistency_weight = float(consistency_weight)
        self.consistency_tau = float(consistency_tau)

    def _seg(self, logits, target, empty_fp_weight: float | None = None):
        return _per_image_seg(
            logits,
            target,
            dice_weight=self.dice_weight,
            bce_weight=self.bce_weight,
            empty_fp_weight=(
                self.empty_fp_weight if empty_fp_weight is None else empty_fp_weight
            ),
        )

    def _paper_seg(self, logits, target):
        """Paper Eq. (4): per-sample weighted CE and (unweighted) entropy."""
        dims = (1, 2, 3)
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        ce = ce.mean(dims)
        ent = _binary_entropy(logits, dims)
        return ce, ent

    def forward(self, outputs, batch) -> dict[str, torch.Tensor]:
        out = _as_dict(outputs)
        target = batch["mask"]
        presence = batch["presence"]
        exist_logit = out["exist"]

        aux_list = out.get("aux") or []
        aux_levels = [
            F.interpolate(level, size=target.shape[-2:], mode="bilinear", align_corners=False)
            for level in aux_list
        ]

        # CCM: per-sample confidence weight from the binary classification head.
        if self.ccm_enabled:
            p = torch.sigmoid(exist_logit)
            p_true = torch.where(presence > 0.5, p, 1.0 - p).clamp(1e-4, 1.0 - 1e-4)
            kl = -torch.log(p_true)
            if self.ccm_mode == "hard":
                weight = kl
            elif self.ccm_mode == "one_minus":
                weight = 1.0 - p_true
            else:  # confidence
                weight = p_true
            weight = weight.detach().clamp(self.ccm_min, self.ccm_max)
            if self.ccm_normalize:
                weight = weight / weight.mean().clamp_min(1e-6)
        else:
            weight = torch.ones_like(presence)

        # Classification -> segmentation: positives carry the segmentation
        # loss; negatives are handled by the empty-mask term.  With
        # ``positive_seg_only=False`` the two weights can be used for a softer
        # prioritisation instead.
        if self.positive_seg_only:
            seg_weight = presence
        else:
            seg_weight = (
                presence * self.positive_weight
                + (1.0 - presence) * self.negative_weight
            )
        if self.ccm_enabled:
            seg_weight = seg_weight * weight
        prob_main = torch.sigmoid(out["mask"])

        if self.loss_mode == "paper":
            # Paper Eq. (4): per-sample weighted CE + entropy.
            main_ce, main_ent = self._paper_seg(out["mask"], target)
            main_seg = (seg_weight * main_ce).mean() + self.entropy_weight * main_ent.mean()
            aux_term = target.new_zeros(())
            if aux_levels:
                aux_terms = []
                for level in aux_levels:
                    ce, ent = self._paper_seg(level, target)
                    aux_terms.append((seg_weight * ce).mean() + self.entropy_weight * ent.mean())
                aux_term = torch.stack(aux_terms).mean()
            seg = main_seg + self.aux_weight * aux_term
            # Paper Eq. (5): CE + entropy for the binary presence head.
            cls = F.binary_cross_entropy_with_logits(exist_logit, presence)
            if self.entropy_weight > 0:
                p = torch.sigmoid(exist_logit)
                ent = -(
                    p * torch.log(p.clamp_min(1e-6))
                    + (1.0 - p) * torch.log((1.0 - p).clamp_min(1e-6))
                ).mean()
                cls = cls + self.entropy_weight * ent
        else:
            # Project loss: Dice + BCE (+ empty-FP), weighted by CCM.
            # In positive-only mode the empty-mask penalty is added once for
            # the main head; it must not be multiplied by the zero negative
            # segmentation weight.
            main = self._seg(
                out["mask"],
                target,
                empty_fp_weight=0.0 if self.positive_seg_only else None,
            )
            main_seg = (seg_weight * main).mean()
            if self.positive_seg_only and self.empty_fp_weight > 0:
                empty = 1.0 - presence
                main_seg = main_seg + self.empty_fp_weight * (
                    empty * prob_main.mean(dim=(1, 2, 3))
                ).mean()
            aux_term = target.new_zeros(())
            if aux_levels:
                aux_terms = [
                    self._seg(
                        level,
                        target,
                        empty_fp_weight=0.0 if self.positive_seg_only else None,
                    )
                    for level in aux_levels
                ]
                aux_term = torch.stack(aux_terms).mean()
            seg = main_seg + self.aux_weight * (seg_weight * aux_term).mean()
            cls = F.binary_cross_entropy_with_logits(exist_logit, presence)

        # Segmentation <-> classification consistency.  q is a differentiable
        # "mask evidence" score: only pixels above 0.5 contribute, so soft
        # background noise does not make a negative image look positive.
        consistency = target.new_zeros(())
        if self.consistency_weight > 0:
            tau = max(self.consistency_tau, 1e-6)
            soft_area = (torch.relu(prob_main - 0.5) * 2.0).mean(dim=(1, 2, 3))
            q = 1.0 - torch.exp(-soft_area / tau)
            consistency = F.mse_loss(torch.sigmoid(exist_logit), q)

        total = (
            self.seg_scale * seg
            + self.exist_weight * cls
            + self.consistency_weight * consistency
        )
        return {
            "loss": total,
            "plaque/seg": main_seg.detach(),
            "plaque/aux": aux_term.detach(),
            "plaque/exist": cls.detach(),
            "plaque/ccm": weight.mean(),
            "plaque/cons": consistency.detach(),
        }

class PlaqueSupervisedObjective(nn.Module):
    """Dice+BCE segmentation plus an optional binary presence BCE.

    Per-image positive/negative weighting and the empty-mask false-positive
    term mirror :class:`SPCObjective`, so the two objectives differ only in
    the deep-supervision, confidence-weighting and consistency terms.  This
    keeps the plain segmentation baselines and ablation variants comparable
    to the full SPC-Net model.
    """

    def __init__(
        self,
        seg_scale: float = 1.0,
        exist_weight: float = 0.5,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        empty_fp_weight: float = 0.0,
        positive_weight: float = 1.0,
        negative_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.seg_scale = float(seg_scale)
        self.exist_weight = float(exist_weight)
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.empty_fp_weight = float(empty_fp_weight)
        self.positive_weight = float(positive_weight)
        self.negative_weight = float(negative_weight)

    def forward(self, outputs, batch) -> dict[str, torch.Tensor]:
        out = _as_dict(outputs)
        mask = batch["mask"]
        presence = batch.get("presence")

        per_image = _per_image_seg(
            out["mask"],
            mask,
            dice_weight=self.dice_weight,
            bce_weight=self.bce_weight,
            empty_fp_weight=self.empty_fp_weight,
        )
        if presence is not None:
            seg_weight = (
                presence * self.positive_weight
                + (1.0 - presence) * self.negative_weight
            )
            seg = (seg_weight * per_image).mean()
        else:
            seg = per_image.mean()

        total = self.seg_scale * seg
        parts = {"plaque/seg": seg.detach()}
        if out.get("exist") is not None and presence is not None:
            cls = F.binary_cross_entropy_with_logits(out["exist"], presence)
            parts["plaque/exist"] = cls.detach()
            total = total + self.exist_weight * cls
        parts["loss"] = total
        return parts


__all__ = ["PlaqueSupervisedObjective", "SPCObjective"]
