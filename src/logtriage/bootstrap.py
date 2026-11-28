"""Bootstrap confidence intervals and paired model comparisons (evaluation protocol §5).

A test set of a few hundred anomalies gives noisy metrics, so every result is reported
with a 95% interval, and "model A beats model B" may only be claimed when the interval
of the difference A - B excludes 0.

How it works:

1. Draw ``n_boot`` resamples of the test sessions with replacement, separately for
   anomalies and normal sessions (stratified), so every resample has the same class
   balance as the test set. A resample is stored as a count per session: how many
   times that session was drawn.
2. In each resample, compute the metrics for every seed's predictions and average them
   over seeds, as the reported numbers are seed means.
3. The interval is the 2.5th to 97.5th percentile of those averages.

The resamples depend only on the labels, ``n_boot`` and ``seed``, so two models scored
on the same test sessions in the same order get identical resamples. That pairing is
what makes the A - B interval valid; :func:`paired_difference` checks it.
"""

from __future__ import annotations

import hashlib
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

METRICS = ("precision", "recall", "f1", "auprc", "false_alarms_per_1k")
LOWER_IS_BETTER = {"false_alarms_per_1k"}


def resample_counts(y_true, n_boot: int = 1000, seed: int = 0) -> Iterator[np.ndarray]:
    """Yield ``n_boot`` stratified bootstrap resamples, each as an integer array with one
    count per session (how many times it was drawn). Anomalies and normal sessions are
    resampled separately, so each class keeps its size."""
    y = np.asarray(y_true).astype(bool)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y), np.flatnonzero(~y)]
    for _ in range(n_boot):
        counts = np.zeros(len(y), dtype=np.int64)
        for g in groups:
            if len(g):
                counts[g] = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g))
        yield counts


class _Scorer:
    """The metrics of one model's predictions on a weighted copy of the test set, where
    session i counts ``weights[i]`` times. Scores are sorted once, so each resample costs
    only a few vector operations."""

    def __init__(self, y_true, y_pred, scores):
        self.y = np.asarray(y_true).astype(bool)
        self.pred = np.asarray(y_pred).astype(bool)
        s = np.asarray(scores, dtype=float)
        if not (len(self.y) == len(self.pred) == len(s)):
            raise ValueError("y_true, y_pred and scores need one value per session")
        self.order = np.argsort(-s, kind="stable")
        s_sorted = s[self.order]
        self.last_of_tie = np.r_[s_sorted[1:] != s_sorted[:-1], True]
        self.y_sorted = self.y[self.order]

    def metrics(self, w: np.ndarray) -> dict:
        y, pred = self.y, self.pred
        tp = float(w[y & pred].sum())
        fp = float(w[~y & pred].sum())
        fn = float(w[y & ~pred].sum())
        normals = float(w[~y].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auprc": self._auprc(w),
            "false_alarms_per_1k": 1000 * fp / normals if normals else 0.0,
        }

    def _auprc(self, w: np.ndarray) -> float:
        # Average precision on the weighted data, equal to metrics.average_precision on
        # the data with every session repeated w times (tied scores are one threshold).
        ws, ys = w[self.order], self.y_sorted
        tps = np.cumsum(ws * ys)[self.last_of_tie]
        fps = np.cumsum(ws * ~ys)[self.last_of_tie]
        if tps[-1] == 0:
            return 0.0
        precision = np.divide(tps, tps + fps, out=np.zeros(len(tps)), where=(tps + fps) > 0)
        recall = tps / tps[-1]
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def weighted_metrics(y_true, y_pred, scores, weights) -> dict:
    """Precision, recall, F1, AUPRC and false alarms per 1,000 normal sessions, unrounded,
    as if session i appeared ``weights[i]`` times. With all weights 1 these match
    :func:`logtriage.metrics.detection_metrics` before rounding."""
    return _Scorer(y_true, y_pred, scores).metrics(np.asarray(weights, dtype=float))


def _resample_key(y: np.ndarray, n_boot: int, seed: int) -> str:
    digest = hashlib.sha1(np.packbits(y).tobytes()).hexdigest()[:12]
    return f"n={len(y)},anomalies={int(y.sum())},labels={digest},n_boot={n_boot},seed={seed}"


def point_estimate(y_true, flags: Sequence, scores: Sequence) -> pd.Series:
    """Each metric on the actual test set, averaged over seeds (one entry of ``flags`` and
    ``scores`` per seed)."""
    ones = np.ones(len(np.asarray(y_true)))
    rows = [weighted_metrics(y_true, f, s, ones) for f, s in zip(flags, scores)]
    return pd.DataFrame(rows, columns=list(METRICS)).mean()


def bootstrap_metrics(y_true, flags: Sequence, scores: Sequence, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """One row per resample: each metric averaged over seeds. ``flags`` and ``scores``
    hold one array per seed, aligned with ``y_true``.

    The result records which resamples were used (``attrs["resample_key"]``), so
    :func:`paired_difference` can refuse to compare models scored on different ones.
    """
    if len(flags) != len(scores) or not len(flags):
        raise ValueError("need the same number (at least one) of flag and score arrays, one per seed")
    y = np.asarray(y_true).astype(bool)
    scorers = [_Scorer(y, f, s) for f, s in zip(flags, scores)]
    rows = []
    for counts in resample_counts(y, n_boot, seed):
        w = counts.astype(float)
        per_seed = [sc.metrics(w) for sc in scorers]
        rows.append({m: float(np.mean([r[m] for r in per_seed])) for m in METRICS})
    boot = pd.DataFrame(rows, columns=list(METRICS))
    boot.attrs["resample_key"] = _resample_key(y, n_boot, seed)
    return boot


def confidence_intervals(point: pd.Series, boot: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """One row per metric: the point estimate and its percentile bootstrap interval."""
    alpha = (1 - level) / 2
    return pd.DataFrame(
        {
            "estimate": point[list(METRICS)],
            "ci_low": boot[list(METRICS)].quantile(alpha),
            "ci_high": boot[list(METRICS)].quantile(1 - alpha),
        }
    ).rename_axis("metric")


def paired_difference(
    name_a: str, point_a: pd.Series, boot_a: pd.DataFrame,
    name_b: str, point_b: pd.Series, boot_b: pd.DataFrame,
    level: float = 0.95,
) -> pd.DataFrame:
    """One row per metric: A - B, its paired bootstrap interval, and which model is better.

    ``better`` names the better model only when the interval excludes 0 (for false alarms,
    lower is better); otherwise it says "no clear difference", the only conclusion the
    protocol allows.
    """
    key_a, key_b = boot_a.attrs.get("resample_key"), boot_b.attrs.get("resample_key")
    if key_a is None or key_a != key_b:
        raise ValueError(f"the two models were not scored on the same resamples ({key_a} vs {key_b})")
    alpha = (1 - level) / 2
    diff = boot_a[list(METRICS)] - boot_b[list(METRICS)]
    out = pd.DataFrame(
        {
            "a": name_a,
            "b": name_b,
            "difference": (point_a - point_b)[list(METRICS)],
            "ci_low": diff.quantile(alpha),
            "ci_high": diff.quantile(1 - alpha),
        }
    ).rename_axis("metric")
    better = []
    for metric, row in out.iterrows():
        if row["ci_low"] <= 0 <= row["ci_high"]:
            better.append("no clear difference")
        else:
            a_higher = row["ci_low"] > 0
            better.append(name_a if a_higher != (metric in LOWER_IS_BETTER) else name_b)
    out["better"] = better
    return out
