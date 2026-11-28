import numpy as np
import pandas as pd
import pytest

from logtriage.bootstrap import (
    METRICS,
    bootstrap_metrics,
    confidence_intervals,
    paired_difference,
    point_estimate,
    resample_counts,
    weighted_metrics,
)
from logtriage.metrics import average_precision, detection_metrics


def _data(n=300, rate=0.2, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < rate
    # normals reach above the 0.6 cut too, so there are false alarms; rounding makes ties
    scores = np.round(rng.random(n) * 0.7 + 0.3 * y, 2)
    return y, scores > 0.6, scores


@pytest.mark.parametrize("seed", range(5))
def test_weighted_metrics_equal_metrics_on_repeated_sessions(seed):
    y, flags, scores = _data(seed=seed)
    w = np.random.default_rng(seed + 10).integers(0, 4, len(y))  # zeros drop sessions
    got = weighted_metrics(y, flags, scores, w)
    rep = np.repeat(np.arange(len(y)), w)
    want = detection_metrics(y[rep], flags[rep], scores[rep])
    for m in ("precision", "recall", "f1"):
        assert got[m] == pytest.approx(want[m], abs=1e-4)
    assert got["false_alarms_per_1k"] == pytest.approx(want["false_alarms_per_1k"], abs=0.01)
    assert got["auprc"] == pytest.approx(average_precision(y[rep], scores[rep]), abs=1e-12)


def test_weighted_metrics_with_unit_weights_match_detection_metrics():
    y, flags, scores = _data()
    got = weighted_metrics(y, flags, scores, np.ones(len(y)))
    want = detection_metrics(y, flags, scores)
    assert {m: round(got[m], 4) for m in ("precision", "recall", "f1", "auprc")} == \
        {m: want[m] for m in ("precision", "recall", "f1", "auprc")}


def test_resamples_are_stratified_and_reproducible():
    y = np.array([1] * 7 + [0] * 93, dtype=bool)
    a = list(resample_counts(y, n_boot=20, seed=3))
    b = list(resample_counts(y, n_boot=20, seed=3))
    c = list(resample_counts(y, n_boot=20, seed=4))
    for counts in a:
        assert counts[y].sum() == 7 and counts[~y].sum() == 93  # each class keeps its size
        assert counts.min() >= 0
    assert all((x == z).all() for x, z in zip(a, b))
    assert not all((x == z).all() for x, z in zip(a, c))


def test_bootstrap_averages_over_seeds():
    y, flags, scores = _data()
    one = bootstrap_metrics(y, [flags], [scores], n_boot=50)
    twice = bootstrap_metrics(y, [flags, flags], [scores, scores], n_boot=50)
    assert list(one.columns) == list(METRICS) and len(one) == 50
    pd.testing.assert_frame_equal(one, twice)
    y2, flags2, scores2 = _data(seed=1)
    mixed = bootstrap_metrics(y, [flags, flags2], [scores, scores2], n_boot=50)
    alone2 = bootstrap_metrics(y, [flags2], [scores2], n_boot=50)
    pd.testing.assert_frame_equal(mixed, (one + alone2) / 2)


def test_intervals_contain_the_estimate_and_are_degenerate_for_a_perfect_model():
    y, flags, scores = _data(n=500)
    point = point_estimate(y, [flags], [scores])
    ci = confidence_intervals(point, bootstrap_metrics(y, [flags], [scores], n_boot=300))
    assert ((ci["ci_low"] <= ci["estimate"]) & (ci["estimate"] <= ci["ci_high"])).all()
    assert (ci["ci_high"] > ci["ci_low"]).all()
    perfect = confidence_intervals(point_estimate(y, [y], [y.astype(float)]),
                                   bootstrap_metrics(y, [y], [y.astype(float)], n_boot=100))
    for m in ("precision", "recall", "f1", "auprc"):
        assert tuple(perfect.loc[m]) == (1.0, 1.0, 1.0)
    assert tuple(perfect.loc["false_alarms_per_1k"]) == (0.0, 0.0, 0.0)


def test_paired_difference_names_the_better_model_only_when_clear():
    y, flags, scores = _data(n=600)
    pa, ba = point_estimate(y, [flags], [scores]), bootstrap_metrics(y, [flags], [scores], n_boot=200)
    same = paired_difference("A", pa, ba, "A again", pa, ba)
    assert (same["difference"] == 0).all() and (same["ci_low"] == 0).all() and (same["ci_high"] == 0).all()
    assert (same["better"] == "no clear difference").all()

    perfect = (y, y.astype(float))
    pp, bp = point_estimate(y, [perfect[0]], [perfect[1]]), bootstrap_metrics(y, [perfect[0]], [perfect[1]], n_boot=200)
    d = paired_difference("noisy", pa, ba, "perfect", pp, bp)
    assert (d.loc[["precision", "recall", "f1", "auprc"], "better"] == "perfect").all()
    assert d.loc["false_alarms_per_1k", "difference"] > 0  # noisy has more false alarms ...
    assert d.loc["false_alarms_per_1k", "better"] == "perfect"  # ... so fewer is better


def test_paired_difference_refuses_different_resamples():
    y, flags, scores = _data()
    a = bootstrap_metrics(y, [flags], [scores], n_boot=20, seed=0)
    for other in (bootstrap_metrics(y, [flags], [scores], n_boot=20, seed=1),
                  bootstrap_metrics(~y, [flags], [scores], n_boot=20, seed=0)):
        with pytest.raises(ValueError):
            paired_difference("a", point_estimate(y, [flags], [scores]), a,
                              "b", point_estimate(y, [flags], [scores]), other)


def test_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        weighted_metrics([1, 0], [1, 0, 1], [0.1, 0.2], [1, 1])
    with pytest.raises(ValueError):
        bootstrap_metrics([1, 0], [], [], n_boot=5)
