import random

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from logtriage.experiments import Split, load_predictions, run_deeplog, run_logrobust, save_predictions  # noqa: E402

TINY_DEEPLOG = {"h": 3, "min_g": 2, "epochs": 2, "steps": 20}
TINY_LOGROBUST = {"epochs": 2, "steps": 20, "min_threshold": 0.5}


def _frame(n=240, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        anomalous = rng.random() < 0.15
        seq = rng.choice([[1, 2, 3, 4], [1, 2, 2, 3, 4], [1, 3, 4]])
        if anomalous:
            seq = seq[:2] + [5] + seq[2:]
        split = "train" if i < 0.7 * n else "val" if i < 0.8 * n else "test"
        rows.append({"block_id": f"blk_{i}", "events": seq, "label": int(anomalous), "split": split,
                     "duplicate": split == "test" and i % 3 == 0})
    return pd.DataFrame(rows)


def test_split_from_frame():
    s = Split.from_frame(_frame(), "events", "block_id")
    assert len(s.train) == 168 and len(s.val) == 24 and len(s.test) == 48
    assert s.ids[0] == "blk_192" and s.dedup.sum() == 48 - sum(i % 3 == 0 for i in range(192, 240))


def test_runners_log_rule_d_rows_and_predictions_round_trip(tmp_path):
    s = Split.from_frame(_frame(), "events", "block_id")
    csv = tmp_path / "results.csv"
    dl, dl_set = run_deeplog(s, dataset="TOY", parser="LLM", results_csv=csv, model_dir=tmp_path,
                             seeds=[0, 1], settings=TINY_DEEPLOG, batch_size=16, device="cpu", verbose=False)
    vectors = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32)
    vectors[0] = 0
    lr, lr_set = run_logrobust(s, vectors, dataset="TOY", parser="LLM", results_csv=csv, model_dir=tmp_path,
                               seeds=[0], settings=TINY_LOGROBUST, batch_size=16, device="cpu", verbose=False)
    t = pd.read_csv(csv)
    # per seed: 2 settings (floor and unconstrained) x 2 test sets
    assert len(t) == 2 * 4 + 1 * 4
    assert set(t["tuned_on"]) == {"val_full_floor", "val_full"} and set(t["test_set"]) == {"dedup", "full"}
    assert (t["parser"] == "LLM").all() and t["params"].str.contains("split=70/10/20").all()
    assert all(st.startswith("g=") and int(st[2:]) >= 2 for st in dl_set)
    assert all(st.startswith("threshold=") and float(st.split("=")[1]) >= 0.5 for st in lr_set)
    assert (tmp_path / "deeplog_toy_llm_seed1.pt").exists() and (tmp_path / "logrobust_toy_llm_seed0.pt").exists()

    path = tmp_path / "pred.npz"
    save_predictions(path, "block_id", s, dl, dl_set)
    flags, scores = load_predictions(path, "block_id", s.ids[::-1])  # reordered to the given ids
    assert (flags[0] == dl[0][0][::-1]).all() and np.allclose(scores[1], dl[1][1][::-1])
    with pytest.raises(ValueError):
        load_predictions(path, "block_id", s.ids[:-1])


def test_seed_dir_resumes_without_retraining_or_logging_twice(tmp_path, monkeypatch):
    s = Split.from_frame(_frame(), "events", "block_id")
    csv, seeds = tmp_path / "results.csv", tmp_path / "seeds"
    kw = dict(dataset="TOY", parser="LLM", results_csv=csv, model_dir=tmp_path, settings=TINY_DEEPLOG,
              batch_size=16, device="cpu", verbose=False, seed_dir=seeds)
    first, first_set = run_deeplog(s, seeds=[0], **kw)  # a session that ended after seed 0
    assert len(pd.read_csv(csv)) == 4 and (seeds / "toy_llm_deeplog_seed0.npz").exists()

    import logtriage.models.deeplog as deeplog_mod
    trained = []
    real_fit = deeplog_mod.DeepLog.fit
    monkeypatch.setattr(deeplog_mod.DeepLog, "fit", lambda self, *a, **k: trained.append(self.config.seed)
                        or real_fit(self, *a, **k))
    both, both_set = run_deeplog(s, seeds=[0, 1], **kw)  # the rerun
    assert trained == [1]                                 # seed 0 is not trained again ...
    t = pd.read_csv(csv)
    assert len(t) == 8 and sorted(t["seed"].value_counts().tolist()) == [4, 4]  # ... nor logged twice
    assert (both[0][0] == first[0][0]).all() and np.allclose(both[0][1], first[0][1]) and both_set[0] == first_set[0]


def test_stale_seed_files_are_trained_again_and_clip_runs_are_labelled(tmp_path):
    s = Split.from_frame(_frame(), "events", "block_id")
    csv, seeds = tmp_path / "results.csv", tmp_path / "seeds"
    vectors = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32)
    vectors[0] = 0
    kw = dict(dataset="TOY", parser="Mask", results_csv=csv, model_dir=tmp_path, settings=TINY_LOGROBUST,
              batch_size=16, device="cpu", verbose=False, seed_dir=seeds, seeds=[0])
    run_logrobust(s, vectors, **kw)
    run_logrobust(s, vectors, **kw)            # same inputs: reused, nothing logged
    assert len(pd.read_csv(csv)) == 4
    run_logrobust(s, 2 * vectors, **kw)        # other vectors (e.g. a new parse): stale, trained again
    assert len(pd.read_csv(csv)) == 8

    with pytest.raises(ValueError):            # a clipped run may never be logged as the primary model
        run_logrobust(s, vectors, **{**kw, "settings": {**TINY_LOGROBUST, "grad_clip": 1.0}})
    run_logrobust(s, vectors, model_name="LogRobust+clip", **{**kw, "settings": {**TINY_LOGROBUST, "grad_clip": 1.0}})
    t = pd.read_csv(csv)
    clip = t[t["model"] == "LogRobust+clip"]
    assert len(clip) == 4 and clip["params"].str.contains("grad_clip=1.0, sensitivity=D9").all()
    assert (seeds / "toy_mask_logrobust_clip_seed0.npz").exists()
