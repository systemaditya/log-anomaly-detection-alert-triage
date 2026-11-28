import pandas as pd

from logtriage.results import append_result, summarise


def test_new_column_stays_aligned(tmp_path):
    path = tmp_path / "results.csv"
    # an older row written without a seed column, as notebook 02 does today
    pd.DataFrame([{"run_at": "t0", "dataset": "HDFS_v1", "parser": "Drain", "model": "DeepLog",
                   "params": "h=10", "precision": 0.9, "f1": 0.7}]).to_csv(path, index=False)
    append_result(path, {"dataset": "HDFS_v1", "parser": "Drain", "model": "LogRobust", "seed": 0,
                         "params": "hidden=128", "precision": 0.98, "f1": 0.9})
    t = pd.read_csv(path)
    assert list(t.columns[:6]) == ["run_at", "dataset", "parser", "model", "seed", "params"]
    assert t.loc[0, "model"] == "DeepLog" and pd.isna(t.loc[0, "seed"])
    assert t.loc[1, "precision"] == 0.98 and t.loc[1, "seed"] == 0


def test_summarise_over_seeds(tmp_path):
    path = tmp_path / "r.csv"
    for seed, f1 in enumerate([0.90, 0.92, 0.94]):
        append_result(path, {"dataset": "HDFS_v1", "parser": "Drain", "model": "LogRobust", "seed": seed, "f1": f1})
    s = summarise(pd.read_csv(path))
    assert s.loc[("HDFS_v1", "Drain", "LogRobust"), ("f1", "mean")] == 0.92


def test_summarise_keeps_test_sets_apart(tmp_path):
    path = tmp_path / "r.csv"
    # a run logged before test_set existed is left out of the summary
    append_result(path, {"dataset": "HDFS_v1", "parser": "Drain", "model": "DeepLog", "f1": 0.5})
    for seed in range(2):
        for test_set, f1 in [("dedup", 0.6 + seed / 10), ("full", 0.9)]:
            append_result(path, {"dataset": "HDFS_v1", "parser": "Drain", "model": "DeepLog",
                                 "seed": seed, "test_set": test_set, "f1": f1})
    t = pd.read_csv(path)
    assert list(t.columns[:6]) == ["run_at", "dataset", "parser", "model", "seed", "test_set"]
    s = summarise(t)
    assert s.loc[("HDFS_v1", "Drain", "DeepLog", "dedup"), ("f1", "mean")] == 0.65
    assert s.loc[("HDFS_v1", "Drain", "DeepLog", "full"), ("f1", "mean")] == 0.9
    assert len(s) == 2


def test_summarise_keeps_tuned_runs_apart_from_untuned(tmp_path):
    path = tmp_path / "r.csv"
    # an older run with a fixed threshold has no tuned_on and is left out
    append_result(path, {"dataset": "HDFS_v1", "parser": "Drain", "model": "LogRobust", "seed": 0,
                         "test_set": "dedup", "f1": 0.5})
    for seed in range(2):
        append_result(path, {"dataset": "HDFS_v1", "parser": "Drain", "model": "LogRobust", "seed": seed,
                             "test_set": "dedup", "tuned_on": "val_dedup", "f1": 0.8})
    t = pd.read_csv(path)
    assert list(t.columns[:7]) == ["run_at", "dataset", "parser", "model", "seed", "test_set", "tuned_on"]
    s = summarise(t)
    assert len(s) == 1
    assert s.loc[("HDFS_v1", "Drain", "LogRobust", "dedup", "val_dedup"), ("f1", "mean")] == 0.8


def test_latest_runs_drops_rows_superseded_by_a_rerun(tmp_path):
    from logtriage.results import latest_runs
    path = tmp_path / "r.csv"
    for f1 in (0.2, 0.9):  # the same run logged twice: before and after a bug fix
        for seed in (0, 1):
            append_result(path, {"dataset": "BGL", "parser": "Mask", "model": "LogRobust", "seed": seed,
                                 "test_set": "dedup", "tuned_on": "val_full_floor", "f1": f1 + seed / 100})
    t = latest_runs(pd.read_csv(path))
    assert len(t) == 2 and t["f1"].tolist() == [0.9, 0.91]
