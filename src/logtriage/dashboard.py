"""Data for the demo dashboard (``dashboard/app.py``): everything it shows, read from the
files the notebooks saved in the Drive folder. No model is trained except the triage
detector baseline (a TF-IDF logistic regression on the ATLASv2 training split, refitted in
seconds exactly as notebook 15 fits it), and no LLM is called: the LLM's severities and
explanations come from ``results/atlasv2_triage_answers.parquet``.

Kept free of Streamlit so it can be tested, and reused in a notebook.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from logtriage.results import latest_runs
from logtriage.triage import (checked_labels, cutoff, detector_text, fit_detector, review_order, rule_score,
                              time_order_score, workload, workload_curve)

RANKINGS = ["llm", "detector", "llm+detector", "severity_rule", "time_order"]
RECALL_TARGET = 0.95          # RQ3: keep at least 95% of true attacks
PRIMARY_TUNED_ON = "val_full_floor"   # Rule D (protocol §4)
DEMO_MARKER = "DEMO_DATA_SYNTHETIC"   # written by dashboard/make_demo_data.py
BUNDLE_DIR = "dashboard_bundle"       # precomputed triage data for the hosted dashboard

DETECTION_METRICS = ["precision", "recall", "f1", "auprc", "false_alarms_per_1k"]


@dataclass(frozen=True)
class DataDir:
    """The shared Drive folder (``G6-log-anomaly``), or a local copy with the same layout."""
    root: Path

    @classmethod
    def at(cls, root) -> "DataDir":
        return cls(Path(root).expanduser())

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def is_demo(self) -> bool:
        return (self.root / DEMO_MARKER).exists()

    def result(self, name: str) -> Path:
        return self.results / name

    def has(self, *names: str) -> bool:
        return all((self.results / n).exists() for n in names)

    def read_result_csv(self, name: str) -> Optional[pd.DataFrame]:
        p = self.results / name
        return pd.read_csv(p) if p.exists() else None

    @property
    def bundled(self) -> Path:
        """Precomputed triage data written by :func:`export_bundle` (hosted dashboard)."""
        return self.root / BUNDLE_DIR

    def missing_for_triage(self) -> list[str]:
        if (self.bundled / "triage_scored.parquet").exists():
            return []
        need = [self.processed / "atlasv2_items.parquet", self.results / "atlasv2_attack_label_check.csv",
                self.results / "atlasv2_triage_answers.parquet"]
        return [str(p.relative_to(self.root)) for p in need if not p.exists()]


# ------------------------------------------------------------------ triage (RQ3)

def primary_labels(items: pd.DataFrame, check: pd.DataFrame) -> pd.DataFrame:
    """Hand-checked labels as notebook 15 sets them: ``label`` is the checked label and
    ``label_original`` the ATLASv2 one. If the check only covers val and test attacks, the
    training labels stay as they were."""
    items = items.copy()
    items["label_original"] = items["label"].astype(int)
    if set(check["item_id"]) >= set(items.loc[items["label"] == 1, "item_id"]):
        items["label"] = checked_labels(items, check).astype(int)
    else:
        ev = items["split"].isin(["val", "test"]).to_numpy()
        lab = items["label"].to_numpy().copy()
        lab[ev] = checked_labels(items[ev], check).astype(int)
        items["label"] = lab
    return items


def load_triage(data: DataDir) -> tuple[dict, dict]:
    """The val and test triage items with the LLM's saved answers and every ranking's score.

    Returns ``(frames, thresholds)``: ``frames["val"]`` and ``frames["test"]`` hold the item
    fields, the answer fields (``severity``, ``explanation``, ``evidence`` as a list,
    ``technique``, ``valid``, ``retried``, ``hallucinated``) and one column per ranking in
    ``RANKINGS``; ``thresholds`` maps each ranking to its val cutoff (95% of val attacks)."""
    scored = data.bundled / "triage_scored.parquet"
    if scored.exists():
        both = pd.read_parquet(scored)
        both["evidence"] = both["evidence"].map(_evidence_list)
        frames = {s: both[both["split"] == s].reset_index(drop=True) for s in ("val", "test")}
        thresholds = json.loads((data.bundled / "thresholds.json").read_text())
        return frames, thresholds
    frames, thresholds, _ = _triage_from_drive(data)
    return frames, thresholds


def _triage_from_drive(data: DataDir):
    items = pd.read_parquet(data.processed / "atlasv2_items.parquet")
    check = pd.read_csv(data.results / "atlasv2_attack_label_check.csv", dtype=str, keep_default_na=False)
    items = primary_labels(items, check)
    answers = pd.read_parquet(data.results / "atlasv2_triage_answers.parquet")
    keep = ["item_id", "severity", "explanation", "evidence", "technique", "valid", "retried", "hallucinated"]
    keep = [c for c in keep if c in answers]

    part = {s: items[items["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    detector = fit_detector(part["train"])
    frames = {}
    for s in ("val", "test"):
        d = part[s].merge(answers.loc[answers["split"] == s, keep] if "split" in answers else answers[keep],
                          on="item_id", how="left", validate="one_to_one")
        if d["severity"].isna().any():
            raise ValueError(f"{int(d['severity'].isna().sum())} {s} items have no saved LLM answer: "
                             "run notebook 15 to the end first")
        d["evidence"] = d["evidence"].map(_evidence_list)
        d["llm"] = d["severity"].astype(float)
        d["detector"] = detector.predict_proba(detector_text(d))[:, 1]
        d["llm+detector"] = (d["llm"] / 100 + d["detector"]) / 2
        d["severity_rule"] = d.apply(rule_score, axis=1).astype(float)
        d["time_order"] = time_order_score(d["time"])
        frames[s] = d
    thresholds = {r: cutoff(frames["val"][r].to_numpy(), frames["val"]["label"].to_numpy()) for r in RANKINGS}
    return frames, thresholds, detector


def load_detector(data: DataDir):
    """The triage detector saved by :func:`export_bundle`, or None (missing, or saved with
    another scikit-learn version)."""
    p = data.bundled / "detector.joblib"
    if not p.exists():
        return None
    try:
        import joblib
        import sklearn

        meta = json.loads((data.bundled / "versions.json").read_text())
        if meta.get("scikit-learn") != sklearn.__version__:
            return None
        return joblib.load(p)
    except Exception:
        return None


BUNDLE_RESULTS = ["results.csv", "atlasv2_triage_results.csv", "atlasv2_triage_ci.csv", "atlasv2_triage_paired.csv",
                  "atlasv2_val_attack_scores.csv", "atlasv2_triage_results_original_labels.csv",
                  "atlasv2_triage_curve.csv", "atlasv2_triage_workload_at_recall.csv", "atlasv2_ratings_kappa.csv"]


def export_bundle(data: DataDir, out, include_items: bool = True) -> Path:
    """Copy what the hosted dashboard shows from the Drive folder into ``out`` (same layout),
    small enough to upload to a private Hugging Face dataset: the results CSVs, the test
    predictions of every detector (``results/predictions/*.npz``), and, with
    ``include_items``, the val and test triage items with the LLM's answers and every
    ranking's score, the val cutoffs and the fitted detector. The ATLASv2 training items and
    the multi-gigabyte log-line files are left out, so the hosted app cannot show raw HDFS or
    BGL lines. ``include_items`` copies ATLASv2 command lines and user names: keep the
    bundle and the app private (protocol §6, data use)."""
    import shutil

    out = DataDir.at(out)
    (out.results / "predictions").mkdir(parents=True, exist_ok=True)
    for name in BUNDLE_RESULTS:
        if (data.results / name).exists():
            shutil.copy2(data.results / name, out.results / name)
    for p in prediction_files(data):
        shutil.copy2(p, out.results / "predictions" / p.name)
    if include_items and not data.missing_for_triage():
        import joblib
        import sklearn

        frames, thresholds, detector = _triage_from_drive(data)
        out.bundled.mkdir(parents=True, exist_ok=True)
        both = pd.concat([frames["val"], frames["test"]], ignore_index=True)
        both = both.assign(evidence=both["evidence"].map(json.dumps))
        both.to_parquet(out.bundled / "triage_scored.parquet", index=False)
        (out.bundled / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
        joblib.dump(detector, out.bundled / "detector.joblib")
        (out.bundled / "versions.json").write_text(json.dumps({"scikit-learn": sklearn.__version__}))
    if data.is_demo:
        (out.root / DEMO_MARKER).write_text((data.root / DEMO_MARKER).read_text())
    return out.root


# ------------------------------------------------------------------ the committed report tables

def report_tables(repo_root) -> dict:
    """The final tables committed in ``results/tables/``: safe to show publicly,
    since they hold only aggregate numbers."""
    d = Path(repo_root) / "results" / "tables"
    return {p.stem: pd.read_csv(p) for p in sorted(d.glob("*.csv"))} if d.exists() else {}


def rq3_from_report(table: pd.DataFrame) -> pd.DataFrame:
    """``rq3_triage_results.csv`` (primary rows) in the column names :func:`rq3_verdict` reads."""
    t = table
    if "analysis" in t:
        t = t[t["analysis"].astype(str).str.startswith("primary")]
    return t.rename(columns={"test_recall": "recall", "items_reviewed": "reviewed"})


def _evidence_list(value) -> list:
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v) for v in value]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    try:
        out = json.loads(value)
    except (TypeError, ValueError):
        return [str(value)]
    return [str(v) for v in out] if isinstance(out, list) else [str(out)]


def review_queue(test: pd.DataFrame, ranking: str, threshold: float) -> pd.DataFrame:
    """Test items in the order an analyst would review them under ``ranking``: highest score
    first, ties in time order. ``position`` starts at 1; ``in_queue`` marks the items at or
    above the val cutoff, which are the ones the analyst reviews."""
    order = review_order(test[ranking].to_numpy(), test["time"])
    q = test.iloc[order].reset_index(drop=True)
    q.insert(0, "position", np.arange(1, len(q) + 1))
    q.insert(1, "in_queue", q[ranking].to_numpy() >= threshold)
    q.insert(2, "score", q[ranking].to_numpy())
    return q


def operating_points(test: pd.DataFrame, thresholds: Mapping[str, float]) -> pd.DataFrame:
    """Each ranking at its val cutoff, on test: recall, attacks found, items and share reviewed,
    and whether it meets the RQ3 goal (recall >= 95% while reviewing less than everything)."""
    y = test["label"].to_numpy()
    rows = []
    for r in RANKINGS:
        m = workload(test[r].to_numpy(), y, thresholds[r])
        rows.append({"ranking": r, "val_cutoff": thresholds[r], **m, "attacks": int(y.sum()), "items": len(test)})
    out = pd.DataFrame(rows)
    out["meets_goal"] = _meets_goal(out, RECALL_TARGET)
    return out


def _meets_goal(results: pd.DataFrame, target: float) -> pd.Series:
    """RQ3's goal for one ranking: at least ``target`` of the test attacks found while reviewing
    a smaller share of items than reviewing in arrival order (``time_order``) at its own cutoff.
    ``time_order`` itself and the random orders never meet it."""
    name = results["ranking"].astype(str)
    base = results.loc[name == "time_order", "share_reviewed"].astype(float)
    base = float(base.iloc[0]) if len(base) else 1.0
    return ((results["recall"].astype(float) >= target) & (results["share_reviewed"].astype(float) < base)
            & (name != "time_order") & ~name.str.startswith("random"))


def curves(test: pd.DataFrame) -> pd.DataFrame:
    """Every ranking's recall-vs-share-reviewed curve on test (descriptive, protocol §6)."""
    y = test["label"].to_numpy()
    return pd.concat([workload_curve(test[r].to_numpy(), y).assign(ranking=r) for r in RANKINGS],
                     ignore_index=True)


def rq3_verdict(results: pd.DataFrame, target: float = RECALL_TARGET) -> dict:
    """The honest reading of ``atlasv2_triage_results.csv`` (or of :func:`operating_points`):
    which rankings, if any, keep ``target`` of the test attacks while reviewing fewer items
    than arrival order does; and, among the rankings that do cut the workload, what the best
    one actually reached. Rankings that review every item are listed as such, never counted
    as a success."""
    r = results[~results["ranking"].astype(str).str.startswith("random")].copy()
    r["share_reviewed"] = r["share_reviewed"].astype(float)
    met = r[_meets_goal(r, target)]
    base = r.loc[r["ranking"] == "time_order", "share_reviewed"]
    base = float(base.iloc[0]) if len(base) else 1.0
    out = {"target": target, "goal_met": not met.empty, "met_by": list(met["ranking"]),
           "review_everything": sorted(r.loc[r["share_reviewed"] >= 0.999, "ranking"])}
    cutting = r[(r["share_reviewed"] < base) & (r["ranking"] != "time_order")]
    if not cutting.empty:
        best = cutting.sort_values(["recall", "share_reviewed"], ascending=[False, True]).iloc[0]
        out["best_cutting"] = {"ranking": best["ranking"], "recall": float(best["recall"]),
                               "attacks_found": int(round(float(best["attacks_found"]))),
                               "attacks": int(round(float(best["attacks_found"]) / float(best["recall"])))
                               if float(best["recall"]) > 0 else None,
                               "share_reviewed": float(best["share_reviewed"]),
                               "reviewed": int(round(float(best["reviewed"])))}
    return out


def answer_quality(answers: pd.DataFrame) -> dict:
    """Notebook 15's answer-quality numbers for one split's answers."""
    valid = answers[answers["valid"].astype(bool)]
    n_ev = valid["evidence"].map(len) if len(valid) else pd.Series(dtype=int)
    return {"answers": len(answers),
            "retried": float(answers["retried"].astype(bool).mean()) if "retried" in answers else float("nan"),
            "parse_failures": float((~answers["valid"].astype(bool)).mean()),
            "hallucinated": float(valid["hallucinated"].astype(bool).mean()) if len(valid) else float("nan"),
            "no_evidence": float((n_ev == 0).mean()) if len(valid) else float("nan")}


# ------------------------------------------------------------------ detection (RQ1, RQ2)

def detection_summary(table: pd.DataFrame, test_set: str = "dedup",
                      tuned_on: Optional[str] = PRIMARY_TUNED_ON) -> pd.DataFrame:
    """Seed mean and standard deviation of each metric per dataset, parser and model, from
    ``results/results.csv``, keeping only the latest row of each run (protocol §9)."""
    t = latest_runs(table)
    if "test_set" in t:
        t = t[t["test_set"] == test_set]
    if tuned_on is not None and "tuned_on" in t:
        t = t[t["tuned_on"] == tuned_on]
    metrics = [m for m in DETECTION_METRICS if m in t]
    g = t.groupby(["dataset", "parser", "model"])
    out = g[metrics].mean().round(4)
    sd = g[metrics].std().round(4).add_suffix("_sd")
    out = out.join(sd)
    out["seeds"] = g.size()
    return out.reset_index().sort_values(["dataset", "parser", "model"]).reset_index(drop=True)


@dataclass
class Predictions:
    """A ``results/predictions/*.npz`` file: one row per test session (HDFS) or window (BGL)."""
    name: str
    dataset: str          # "hdfs" or "bgl"
    id_name: str          # "block_id" or "window_id"
    ids: np.ndarray
    label: np.ndarray
    duplicate: np.ndarray
    seeds: np.ndarray
    flags: np.ndarray     # seeds x rows
    scores: np.ndarray    # seeds x rows
    settings: np.ndarray

    def frame(self, seed_index: int, dedup_only: bool = True) -> pd.DataFrame:
        f = pd.DataFrame({self.id_name: self.ids, "label": self.label.astype(int),
                          "duplicate": self.duplicate.astype(bool),
                          "flagged": self.flags[seed_index].astype(bool),
                          "score": self.scores[seed_index].astype(float)})
        if dedup_only:
            f = f[~f["duplicate"]]
        f["outcome"] = np.select([f["flagged"] & (f["label"] == 1), f["flagged"] & (f["label"] == 0),
                                  ~f["flagged"] & (f["label"] == 1)],
                                 ["true alarm", "false alarm", "missed anomaly"], "quiet, normal")
        return f.reset_index(drop=True)


def prediction_files(data: DataDir) -> list[Path]:
    d = data.results / "predictions"
    return sorted(d.glob("*.npz")) if d.exists() else []


def load_predictions_file(path) -> Predictions:
    path = Path(path)
    z = np.load(path, allow_pickle=False)
    id_name = "block_id" if "block_id" in z else "window_id"
    return Predictions(name=path.stem, dataset="hdfs" if id_name == "block_id" else "bgl", id_name=id_name,
                       ids=z[id_name].astype(str), label=z["label"].astype(bool),
                       duplicate=z["duplicate"].astype(bool), seeds=z["seeds"],
                       flags=np.atleast_2d(z["flags"]), scores=np.atleast_2d(z["scores"]),
                       settings=z["settings"] if "settings" in z else np.array([]))


def outcome_counts(frame: pd.DataFrame) -> dict:
    c = frame["outcome"].value_counts()
    return {k: int(c.get(k, 0)) for k in ("true alarm", "false alarm", "missed anomaly", "quiet, normal")}


def log_lines(data: DataDir, dataset: str, unit_id: str, limit: int = 300) -> Optional[pd.DataFrame]:
    """The raw log lines of one HDFS session or BGL window, read with row filters so the
    multi-gigabyte line files are never loaded whole. None if the files are not there."""
    import pyarrow.parquet as pq

    units = data.processed / ("hdfs_sessions.parquet" if dataset == "hdfs" else "bgl_windows.parquet")
    lines = data.processed / ("hdfs_lines.parquet" if dataset == "hdfs" else "bgl_lines.parquet")
    id_name = "block_id" if dataset == "hdfs" else "window_id"
    if not (units.exists() and lines.exists()):
        return None
    value = _typed(pq.read_schema(units).field(id_name).type, unit_id)
    u = pq.read_table(units, columns=[id_name, "line_ids"], filters=[(id_name, "==", value)]).to_pandas()
    if u.empty:
        return pd.DataFrame()
    ids = [int(i) for i in list(u["line_ids"].iloc[0])[:limit]]
    cols = [c for c in pq.read_schema(lines).names if c != "block_ids"]
    out = pq.read_table(lines, columns=cols, filters=[("line_id", "in", ids)]).to_pandas()
    return out.sort_values("line_id").reset_index(drop=True)


def _typed(arrow_type, value: str):
    import pyarrow as pa

    return int(value) if pa.types.is_integer(arrow_type) else str(value)
