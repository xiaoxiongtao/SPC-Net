"""clDice (centerline Dice) for binary masks."""

from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize


def cldice(pred, target, eps: float = 1e-6) -> float:
    p = np.asarray(pred) > 0.5
    t = np.asarray(target) > 0.5
    if not p.any() and not t.any():
        return 1.0
    if not p.any() or not t.any():
        return 0.0

    sp = skeletonize(p)
    st = skeletonize(t)

    tprec = float(np.logical_and(sp, t).sum()) / (float(sp.sum()) + eps)
    tsens = float(np.logical_and(st, p).sum()) / (float(st.sum()) + eps)
    return float(2.0 * tprec * tsens / (tprec + tsens + eps))
