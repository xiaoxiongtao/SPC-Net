"""Plaque-existence (binary classification) metrics.

The plaque head predicts whether an image contains plaque.  Besides the mask
quality metrics we report the existence accuracy, F1, sensitivity,
specificity, balanced accuracy and AUROC.
"""

from __future__ import annotations

import math

import numpy as np


def auroc(scores, labels) -> float:
    """Area under the ROC curve with average ranks for ties."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    n = scores.size
    sorted_ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        sorted_ranks[i : j + 1] = (i + j + 2) / 2.0  # ranks are i+1 .. j+1
        i = j + 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks

    u = ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def presence_metrics(scores, labels, threshold: float = 0.5) -> dict:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    if scores.size == 0:
        return {}

    pred = scores >= threshold
    tp = int(np.logical_and(pred, labels).sum())
    fp = int(np.logical_and(pred, ~labels).sum())
    fn = int(np.logical_and(~pred, labels).sum())
    tn = int(np.logical_and(~pred, ~labels).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "exist_accuracy": float((pred == labels).mean()),
        "exist_precision": float(precision),
        "exist_recall": float(recall),
        "exist_specificity": float(specificity),
        "exist_balanced_accuracy": float((recall + specificity) / 2.0),
        "exist_f1": float(f1),
        "exist_auroc": auroc(scores, labels),
        "n_positive": tp + fn,
        "n_negative": tn + fp,
    }


__all__ = ["auroc", "presence_metrics"]
