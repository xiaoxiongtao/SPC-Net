"""Plaque segmentation metrics used by the trainers and test.py."""

from __future__ import annotations

import numpy as np

from .cldice import cldice
from .complexity import (
    count_flops,
    count_parameters,
    measure_fps,
    model_stats,
)
from .dice import compute_overlap_metrics, dice_coeff
from .hd95 import hd95_assd
from .presence import auroc, presence_metrics

__all__ = [
    "compute_metrics",
    "aggregate_metrics",
    "compute_overlap_metrics",
    "dice_coeff",
    "hd95_assd",
    "cldice",
    "auroc",
    "presence_metrics",
    "count_parameters",
    "count_flops",
    "measure_fps",
    "model_stats",
]


def compute_metrics(
    pred,
    target,
    pixel_spacing_mm: float | None = None,
) -> dict:
    """Compute all metrics for one binary mask pair.

    Parameters
    ----------
    pred, target
        Binary masks (any numeric array; thresholded at 0.5).
    pixel_spacing_mm
        Optional pixel spacing for an area error in mm^2.  Ar-PlaqSegm1 mixes
        two acquisition resolutions, so this is ``None`` by default.

    Plaque-free ground truth is common in this dataset, so the Dice/HD95/ASSD
    values are also reported separately for positive and negative images.
    ``fp_pixels`` is the false-positive area on plaque-free images (0 on
    positive images); ``fp_pixels_all`` counts false positives everywhere.
    """
    p = np.asarray(pred) > 0.5
    t = np.asarray(target) > 0.5

    out = compute_overlap_metrics(p, t)
    hd95, assd = hd95_assd(p, t)
    out.update(
        {
            "hd95": hd95,
            "assd": assd,
            "cldice": cldice(p, t),
            "dice_pos": float(out["dice"]) if t.any() else float("nan"),
            "hd95_pos": float(hd95) if t.any() else float("nan"),
            "assd_pos": float(assd) if t.any() else float("nan"),
            "dice_neg": float(out["dice"]) if not t.any() else float("nan"),
            "hd95_neg": float(hd95) if not t.any() else float("nan"),
            "assd_neg": float(assd) if not t.any() else float("nan"),
            "fp_pixels": float(p.sum()) if not t.any() else 0.0,
            "fp_pixels_all": float(np.logical_and(p, ~t).sum()),
            "area_error_px2": float(abs(int(p.sum()) - int(t.sum()))),
        }
    )
    if pixel_spacing_mm is not None:
        out["area_error_mm2"] = float(
            out["area_error_px2"] * float(pixel_spacing_mm) ** 2
        )
    return out


def aggregate_metrics(rows: list[dict]) -> dict:
    """Mean of finite values per metric; sums for counts."""
    if not rows:
        return {}
    keys = sorted({k for row in rows for k in row})
    out: dict[str, float] = {}
    for key in keys:
        vals: list[float] = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
                vals.append(float(value))
        if not vals:
            continue
        out[key] = float(np.mean(vals))
        if key in {"tp", "fp", "fn", "tn", "fp_pixels", "fp_pixels_all", "area_error_px2"}:
            out[f"{key}_sum"] = float(np.sum(vals))
    return out
