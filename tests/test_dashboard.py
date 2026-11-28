import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from logtriage.dashboard import (RANKINGS, DataDir, answer_quality, curves, detection_summary,
                                 load_predictions_file, load_triage, log_lines, operating_points,
                                 outcome_counts, prediction_files, review_queue, rq3_verdict)

ROOT = Path(__file__).resolve().parents[1]


def _make_demo():
    spec = importlib.util.spec_from_file_location("make_demo_data", ROOT / "dashboard" / "make_demo_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_demo


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return DataDir.at(_make_demo()(tmp_path_factory.mktemp("demo")))


# Notebook 15's test results (results/README.md, hand-checked labels)
NB15 = pd.DataFrame([
    ("llm", 0.0, 1.000, 1.0000, 2160, 38), ("llm+detector", 0.4839, 0.5526, 0.0134, 29, 21),
    ("detector", 0.9648, 0.5263, 0.0111, 24, 20), ("severity_rule", 0.0, 1.000, 1.0000, 2160, 38),
    ("time_order", 0.0487, 0.7632, 0.9514, 2055, 29), ("random (mean of 100)", np.nan, 0.92, 0.908, 1961.22, 34.96)],
    columns=["ranking", "threshold", "recall", "share_reviewed", "reviewed", "attacks_found"])


def test_rq3_verdict_on_notebook_15_is_not_met():
    v = rq3_verdict(NB15)
    assert not v["goal_met"] and v["met_by"] == []
    assert v["best_cutting"] == {"ranking": "llm+detector", "recall": 0.5526, "attacks_found": 21,
                                 "attacks": 38, "share_reviewed": 0.0134, "reviewed": 29}
    assert v["review_everything"] == ["llm", "severity_rule"]


def test_rq3_verdict_needs_a_real_workload_cut():
    r = NB15.copy()
    r.loc[r["ranking"] == "time_order", ["recall", "share_reviewed"]] = [1.0, 0.99]
    assert not rq3_verdict(r)["goal_met"]          # arrival order itself never counts
    r.loc[r["ranking"] == "detector", "recall"] = 0.97
    v = rq3_verdict(r)
    assert v["goal_met"] and v["met_by"] == ["detector"]


def test_demo_triage_pipeline(demo):
    assert demo.is_demo and demo.missing_for_triage() == []
    frames, thresholds = load_triage(demo)
    test = frames["test"]
    assert set(RANKINGS) <= set(test) and set(thresholds) == set(RANKINGS)
    assert all(isinstance(e, list) for e in test["evidence"])
    ops = operating_points(test, thresholds)
    saved = demo.read_result_csv("atlasv2_triage_results.csv").set_index("ranking")
    assert np.allclose(ops.set_index("ranking").loc[saved.index, "recall"], saved["recall"])
    # val cutoff keeps at least 95% of val attacks
    for r in RANKINGS:
        val = frames["val"]
        kept = (val.loc[val["label"] == 1, r] >= thresholds[r]).mean()
        assert kept >= 0.95
    c = curves(test)
    assert set(c["ranking"]) == set(RANKINGS) and c["recall"].max() == 1.0
    q = answer_quality(test)
    assert q["answers"] == len(test) and 0 <= q["hallucinated"] <= 1


def test_review_queue_order(demo):
    frames, thresholds = load_triage(demo)
    q = review_queue(frames["test"], "llm", thresholds["llm"])
    assert list(q["position"]) == list(range(1, len(q) + 1))
    assert (np.diff(q["score"].to_numpy()) <= 0).all()
    assert q["in_queue"].to_numpy().tolist() == (q["score"] >= thresholds["llm"]).tolist()


def test_detection_views(demo):
    s = detection_summary(demo.read_result_csv("results.csv"))
    assert (s["seeds"] == 3).all() and {"f1", "f1_sd"} <= set(s)
    p = load_predictions_file(prediction_files(demo)[0])
    f = p.frame(0)
    assert sum(outcome_counts(f).values()) == len(f) == int((~p.duplicate).sum())
    lines = log_lines(demo, "hdfs", p.ids[3])
    assert len(lines) == 5 and lines["content"].str.contains(p.ids[3]).all()
    assert log_lines(demo, "bgl", "1") is None   # no BGL files in the demo folder


def test_detection_summary_keeps_latest_run():
    t = pd.DataFrame({"dataset": "HDFS_v1", "parser": "Drain", "model": "DeepLog", "seed": [0, 0, 1],
                      "test_set": "dedup", "tuned_on": "val_full_floor", "f1": [0.1, 0.5, 0.7]})
    s = detection_summary(t)
    assert s.loc[0, "f1"] == pytest.approx(0.6) and s.loc[0, "seeds"] == 2


def test_bundle_round_trip(demo, tmp_path):
    from logtriage.dashboard import export_bundle, load_detector

    out = DataDir.at(export_bundle(demo, tmp_path / "bundle"))
    assert out.is_demo and out.missing_for_triage() == []
    assert not (out.processed / "atlasv2_items.parquet").exists()   # training items stay in Drive
    f1, t1 = load_triage(demo)
    f2, t2 = load_triage(out)
    assert t1 == pytest.approx(t2)
    pd.testing.assert_series_equal(f1["test"]["detector"], f2["test"]["detector"])
    assert f2["test"]["evidence"].map(type).eq(list).all()
    assert load_detector(out) is not None
    no_items = DataDir.at(export_bundle(demo, tmp_path / "public", include_items=False))
    assert no_items.missing_for_triage() and no_items.has("atlasv2_triage_results.csv")


def test_report_tables_verdict():
    from logtriage.dashboard import report_tables, rq3_from_report

    t = report_tables(ROOT)
    if "rq3_triage_results" not in t:
        pytest.skip("no committed report tables")
    v = rq3_verdict(rq3_from_report(t["rq3_triage_results"]))
    assert not v["goal_met"] and v["best_cutting"]["attacks_found"] == 21
