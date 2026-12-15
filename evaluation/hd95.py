"""HD95 and ASSD (numpy + scipy).

Conventions
-----------
* both masks empty -> 0 / 0
* exactly one mask empty -> image diagonal as a penalty for both HD95 and ASSD
* otherwise -> 95th percentile / mean of the symmetric surface distances
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

_STRUCTURE = np.ones((3, 3), dtype=bool)


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask, structure=_STRUCTURE, border_value=0)
    return mask & ~eroded


def _empty_penalty(shape: tuple[int, int]) -> float:
    h, w = shape
    return float(np.hypot(h, w))


def hd95_assd(pred, target) -> tuple[float, float]:
    p = np.asarray(pred) > 0.5
    t = np.asarray(target) > 0.5
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {t.shape}")

    if not p.any() and not t.any():
        return 0.0, 0.0
    if not p.any() or not t.any():
        penalty = _empty_penalty(p.shape)
        return penalty, penalty

    sp = _surface(p)
    st = _surface(t)
    dt_to_t = distance_transform_edt(~st)
    dt_to_p = distance_transform_edt(~sp)

    d_p2t = dt_to_t[sp]
    d_t2p = dt_to_p[st]
    distances = np.concatenate([d_p2t, d_t2p])

    hd95 = float(np.percentile(distances, 95))
    assd = float(distances.mean())
    return hd95, assd
