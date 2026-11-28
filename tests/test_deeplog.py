import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from logtriage.models.deeplog import DeepLog, DeepLogConfig, windows  # noqa: E402


def test_windows_left_pad_so_every_event_is_checked():
    rows, owners = windows([np.array([4, 5, 6]), np.array([7])], h=2)
    assert rows.tolist() == [[0, 0, 4], [0, 4, 5], [4, 5, 6], [0, 0, 7]]
    assert owners.tolist() == [0, 0, 0, 1]


def test_deeplog_flags_wrong_order_and_unseen_events():
    rng = random.Random(0)
    # Two normal paths that share a middle; which event follows 3 depends on how the
    # session started, so the model must use the context window, not just the last event.
    normal = [rng.choice([[1, 2, 3, 4, 5], [6, 2, 3, 7, 5]]) for _ in range(300)]
    # g=2 because a session can start with either 1 or 6.
    cfg = DeepLogConfig(h=3, g=2, epochs=4, steps_per_epoch=100, batch_size=64, lr=1e-2, hidden=32, embed_dim=8)
    model = DeepLog(cfg, device="cpu").fit(normal, verbose=False)
    tests = [
        [1, 2, 3, 4, 5],  # normal
        [6, 2, 3, 7, 5],  # normal
        [1, 2, 3, 7, 5],  # 7 is normal only after a session that started with 6
        [1, 2, 3, 9, 5],  # event never seen in training
    ]
    flags, scores = model.detect(tests)
    assert flags[:2].tolist() == [False, False]
    assert flags[3]  # unseen events are always flagged
    # 7 after a 1-started session is only the model's second guess (within g=2), so
    # it is not flagged, but its surprise score must stand far above the normal ones.
    assert scores[2] > 0.9 > 0.6 > max(scores[0], scores[1])


def test_deeplog_save_and_load(tmp_path):
    seqs = [[1, 2, 3]] * 20
    model = DeepLog(DeepLogConfig(h=2, g=1, epochs=2, steps_per_epoch=20, batch_size=8), device="cpu").fit(seqs, verbose=False)
    path = tmp_path / "deeplog.pt"
    model.save(str(path))
    loaded = DeepLog.load(str(path), device="cpu")
    a, sa = model.detect([[1, 2, 3], [3, 2, 1]])
    b, sb = loaded.detect([[1, 2, 3], [3, 2, 1]])
    assert a.tolist() == b.tolist()
    assert np.allclose(sa, sb)


def test_score_ranks_reproduce_detect_for_every_g():
    rng = random.Random(1)
    normal = [rng.choice([[1, 2, 3, 4], [1, 3, 2, 4], [5, 2, 3, 4]]) for _ in range(100)]
    model = DeepLog(DeepLogConfig(h=2, g=1, epochs=2, steps_per_epoch=30, batch_size=16), device="cpu").fit(normal, verbose=False)
    tests = [[1, 2, 3, 4], [1, 3, 2, 4], [4, 3, 2, 1], [1, 2, 8]]
    ranks, scores = model.score(tests)
    assert ranks[3] == model.vocab.size  # unseen event: flagged for every g
    for g in range(1, model.vocab.size + 1):
        model.config.g = g
        flags, s = model.detect(tests)
        assert flags.tolist() == (ranks >= g).tolist()
        assert np.allclose(s, scores)


def test_choose_g_respects_the_floor_and_breaks_ties_towards_stricter_g():
    from logtriage.models.deeplog import choose_g

    labels = np.array([0, 0, 0, 1, 1])
    ranks = np.array([0, 1, 3, 5, 9])
    # Unconstrained: g=4 and g=5 both flag exactly the two anomalies (F1 = 1); the tie goes to g=5
    g, f1_by_g = choose_g(ranks, labels, vocab_size=10)
    assert g == 5 and f1_by_g[4] == f1_by_g[5] == 1.0 > f1_by_g[3]
    assert sorted(f1_by_g) == list(range(1, 11))
    # With a floor of 6, only one anomaly can still be flagged; g=6..9 tie, so g=9
    g, _ = choose_g(ranks, labels, vocab_size=10, min_g=6)
    assert g == 9


def test_save_and_load_with_numpy_event_numbers(tmp_path):
    # BGL windows come from Parquet, so their event numbers are numpy integers
    seqs = [np.array([1, 2, 3], dtype=np.int32)] * 20
    model = DeepLog(DeepLogConfig(h=2, g=1, epochs=1, steps_per_epoch=5, batch_size=8), device="cpu").fit(seqs, verbose=False)
    assert all(type(k) is int for k in model.vocab.index)
    path = tmp_path / "deeplog.pt"
    model.save(str(path))
    loaded = DeepLog.load(str(path), device="cpu")
    assert loaded.detect(seqs[:1])[0].tolist() == model.detect(seqs[:1])[0].tolist()
