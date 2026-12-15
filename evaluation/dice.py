"""Overlap-based segmentation metrics (numpy, no torch)."""

from __future__ import annotations

import numpy as np


def _as_bool(x) -> np.ndarray:
    return np.asarray(x) > 0.5


def dice_coeff(pred, target, eps: float = 1e-6) -> float:
    p = _as_bool(pred)
    t = _as_bool(target)
    inter = np.logical_and(p, t).sum()
    denom = p.sum() + t.sum()
    if denom == 0:
        return 1.0
    return float((2.0 * inter + eps) / (denom + eps))


def iou_coeff(pred, target, eps: float = 1e-6) -> float:
    p = _as_bool(pred)
    t = _as_bool(target)
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    if union == 0:
        return 1.0
    return float((inter + eps) / (union + eps))


def precision_recall(pred, target, eps: float = 1e-6) -> tuple[float, float]:
    p = _as_bool(pred)
    t = _as_bool(target)
    tp = np.logical_and(p, t).sum()
    fp = np.logical_and(p, ~t).sum()
    fn = np.logical_and(~p, t).sum()
    precision = 1.0 if (tp + fp) == 0 else float(tp / (tp + fp + eps))
    recall = 1.0 if (tp + fn) == 0 else float(tp / (tp + fn + eps))
    return precision, recall


def specificity(pred, target, eps: float = 1e-6) -> float:
    p = _as_bool(pred)
    t = _as_bool(target)
    tn = np.logical_and(~p, ~t).sum()
    fp = np.logical_and(p, ~t).sum()
    if (tn + fp) == 0:
        return 1.0
    return float(tn / (tn + fp + eps))


def accuracy(pred, target) -> float:
    p = _as_bool(pred)
    t = _as_bool(target)
    return float((p == t).mean())


def compute_overlap_metrics(pred, target) -> dict:
    p = _as_bool(pred)
    t = _as_bool(target)
    precision, recall = precision_recall(p, t)
    spec = specificity(p, t)
    acc = accuracy(p, t)

    tp = int(np.logical_and(p, t).sum())
    fp = int(np.logical_and(p, ~t).sum())
    fn = int(np.logical_and(~p, t).sum())
    tn = int(np.logical_and(~p, ~t).sum())

    f1 = 0.0 if (precision + recall) == 0 else float(
        2.0 * precision * recall / (precision + recall)
    )
    npv = 1.0 if (tn + fn) == 0 else float(tn / (tn + fn))
    balanced_accuracy = float((recall + spec) / 2.0)

    return {
        "dice": dice_coeff(p, t),
        "iou": iou_coeff(p, t),
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": spec,
        "accuracy": acc,
        "f1": f1,
        "npv": npv,
        "balanced_accuracy": balanced_accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
