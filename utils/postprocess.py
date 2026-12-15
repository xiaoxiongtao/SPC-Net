"""Plaque presence gating used by validation and testing."""

from __future__ import annotations

import torch


def plaque_gate(
    mask_prob: torch.Tensor,
    exist_prob: torch.Tensor,
    threshold: float = 0.5,
    mode: str = "hard",
) -> torch.Tensor:
    """Suppress plaque-mask activations on images judged plaque-free.

    Parameters
    ----------
    mask_prob
        ``(B, 1, H, W)`` sigmoid probabilities.
    exist_prob
        ``(B,)`` existence probabilities.
    threshold
        Gate threshold for ``mode="hard"``.  ``threshold=0`` disables gating
        (every image is kept), which is the default of the main config.
    mode
        ``"hard"``: zero the whole map when ``exist_prob < threshold``.
        ``"soft"``: multiply by ``exist_prob``.
    """
    exist = exist_prob.reshape(-1, *([1] * (mask_prob.dim() - 1)))
    exist = exist.to(dtype=mask_prob.dtype, device=mask_prob.device)
    if mode == "soft":
        return mask_prob * exist
    if mode != "hard":
        raise ValueError(f"Unknown plaque gate mode: {mode}")
    keep = (exist >= threshold).to(mask_prob.dtype)
    return mask_prob * keep


__all__ = ["plaque_gate"]
