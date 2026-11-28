import numpy as np
import pytest

from logtriage.metrics import best_f1_threshold, detection_metrics


def test_best_f1_threshold_separates_classes_halfway():
    # anomalies score 0.9 and 0.6, normals 0.7 and 0.2: flagging >= 0.6 gives F1 0.8,
    # flagging only 0.9 gives F1 0.67, so the cut falls between 0.6 and 0.2.
    t, f1 = best_f1_threshold([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.2])
    assert t == pytest.approx(0.4)
    assert f1 == pytest.approx(0.8)


def test_best_f1_threshold_matches_detection_metrics_and_prefers_fewer_alerts():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.1
    scores = np.round(np.where(y, rng.normal(0.7, 0.2, 500), rng.normal(0.3, 0.2, 500)), 2)
    t, f1 = best_f1_threshold(y, scores)
    assert detection_metrics(y, scores >= t)["f1"] == pytest.approx(f1, abs=1e-4)
    # no threshold on the observed scores does better
    for c in np.unique(scores):
        assert detection_metrics(y, scores >= c)["f1"] <= round(f1, 4)
    # ties in F1: a perfect split at any cut between 0.5 and 0.8 picks the highest
    assert best_f1_threshold([0, 1], [0.5, 0.8])[0] == pytest.approx(0.65)


def test_best_f1_threshold_needs_an_anomaly():
    with pytest.raises(ValueError):
        best_f1_threshold([0, 0], [0.1, 0.2])


def test_best_f1_threshold_floor_only_allows_stricter_thresholds():
    # Unconstrained, catching the anomaly at 0.001 is worth it on this data and the
    # threshold falls to almost zero, the failure seen on HDFS validation.
    y = [0] * 50 + [1, 1, 1]
    scores = [0.00001] * 50 + [0.001, 0.9, 0.95]
    assert best_f1_threshold(y, scores)[0] < 0.001
    t, f1 = best_f1_threshold(y, scores, min_threshold=0.5)
    assert t == pytest.approx(0.5)  # halfway down to 0.001 would undercut the floor
    assert f1 == pytest.approx(0.8)
    # nothing at or above the floor: flag nothing
    assert best_f1_threshold([0, 1], [0.1, 0.2], min_threshold=0.5) == (0.5, 0.0)
    # integer floors work for DeepLog's ranks: g must be at least 9
    ranks = np.array([0, 1, 2, 4, 10, 15, 21])
    assert best_f1_threshold([0, 0, 0, 1, 1, 1, 1], ranks)[0] == pytest.approx(3)
    assert best_f1_threshold([0, 0, 0, 1, 1, 1, 1], ranks, min_threshold=9)[0] == pytest.approx(9)
