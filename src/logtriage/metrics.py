"""Detection metrics reported for every model (anomaly = positive class)."""

from __future__ import annotations

import numpy as np


def detection_metrics(y_true, y_pred, scores=None) -> dict:
    """Precision, recall and F1 on the anomaly class, plus counts and, when anomaly
    ``scores`` are given (higher = more anomalous), the area under the
    precision-recall curve (average precision)."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "false_alarms_per_1k": round(1000 * fp / max(int((~y_true).sum()), 1), 2),
    }
    if scores is not None:
        out["auprc"] = round(average_precision(y_true, scores), 4)
    return out


def average_precision(y_true, scores) -> float:
    """Average precision (area under the precision-recall curve), as in scikit-learn."""
    y_true = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores, dtype=float)
    if not y_true.any():
        return 0.0
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], y_true[order]
    # Treat tied scores as one threshold, like sklearn.
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    tps = np.cumsum(y)[last_of_tie]
    fps = np.cumsum(~y)[last_of_tie]
    precision = tps / (tps + fps)
    recall = tps / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def best_f1_threshold(y_true, scores, min_threshold: float = -np.inf) -> tuple[float, float]:
    """The score threshold with the highest F1 when sessions scoring ``>= threshold``
    are flagged, and that F1. Use it on the validation split only, then apply the
    threshold unchanged to the test split.

    ``min_threshold`` is a floor: only thresholds at least that strict are tried. On
    HDFS the validation split mostly repeats training sessions and has twice the test
    split's anomaly rate, so its F1 rewards thresholds that are far too lenient for the
    test period; a floor at the model's default lets tuning only cut alerts.

    The threshold is placed halfway between the lowest flagged score and the next
    lower score (but not below the floor), so test scores close to the boundary are
    not decided by a hair. Among equally good thresholds the highest (fewest alerts) wins.
    """
    y_true = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores, dtype=float)
    if not y_true.any():
        raise ValueError("need at least one anomaly to choose a threshold")
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], y_true[order]
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    cuts = s[last_of_tie]
    tps = np.cumsum(y)[last_of_tie]
    fps = np.cumsum(~y)[last_of_tie]
    f1 = 2 * tps / (tps + fps + y.sum())
    allowed = cuts >= min_threshold
    if not allowed.any():  # every score is below the floor: the floor flags nothing
        return float(min_threshold), 0.0
    best = int(np.argmax(np.where(allowed, f1, -1)))  # first maximum = highest threshold
    threshold = cuts[best] if best + 1 == len(cuts) else (cuts[best] + cuts[best + 1]) / 2
    return float(max(threshold, min_threshold)), float(f1[best])
