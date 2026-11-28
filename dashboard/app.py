"""Demo dashboard: detected anomalies, the LLM triage ranking with its explanations, and the
analyst's review queue, all read from the results the notebooks saved in the Drive folder.
No LLM is called.

    streamlit run dashboard/app.py -- --data-dir /content/drive/MyDrive/G6-log-anomaly

See dashboard/README.md for Colab.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "dashboard"))

from logtriage.dashboard import (RANKINGS, RECALL_TARGET, DataDir, answer_quality, curves, detection_summary,  # noqa: E402
                                 load_detector, load_predictions_file, load_triage, log_lines, operating_points,
                                 outcome_counts, prediction_files, report_tables, review_queue, rq3_from_report,
                                 rq3_verdict)
from live import page_live  # noqa: E402

DEFAULT_DIR = "/content/drive/MyDrive/G6-log-anomaly"

# Fixed colour per ranking (categorical slots 1-5, never reassigned by a filter)
COLOURS = {"llm": "#2a78d6", "detector": "#eb6834", "llm+detector": "#1baf7a",
           "severity_rule": "#eda100", "time_order": "#e87ba4"}
LABELS = {"llm": "LLM severity", "detector": "Detector (TF-IDF + LR)", "llm+detector": "LLM + detector",
          "severity_rule": "Severity rule", "time_order": "Arrival order"}
OUTCOME_COLOURS = {"true alarm": "#2a78d6", "false alarm": "#eb6834", "missed anomaly": "#6250d6",
                   "quiet, normal": "#b4b2a9"}


def _data_dir_arg() -> str | None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("LOGTRIAGE_DATA_DIR"))
    args, _ = ap.parse_known_args(sys.argv[1:])
    return args.data_dir


def _hf_secret() -> dict | None:
    try:
        return dict(st.secrets["bundle"]) if "bundle" in st.secrets else None
    except Exception:   # no secrets file
        return None


@st.cache_resource(ttl=3600, show_spinner="Downloading the results bundle...")
def _download_bundle(repo_id: str, token: str, revision: str | None) -> str:
    """The private Hugging Face dataset written by notebook 17's export cell (hosted app)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_id, repo_type="dataset", token=token, revision=revision)


def _resolve_data_dir() -> tuple[str | None, bool]:
    """(data folder or None, whether it came from the hosted bundle). Order: --data-dir or
    LOGTRIAGE_DATA_DIR; the [bundle] secret (a private Hugging Face dataset); Colab's Drive
    folder if it is mounted; otherwise None (report and live pages only)."""
    arg = _data_dir_arg()
    if arg:
        return arg, False
    hf = _hf_secret()
    if hf:
        return _download_bundle(hf["repo_id"], hf["token"], hf.get("revision")), True
    if _hosted():
        return None, True   # a public deployment with no bundle: report and live pages only
    if Path(DEFAULT_DIR).exists():
        return DEFAULT_DIR, False
    return None, False


def _hosted() -> bool:
    """True on a deployment (secret ``[app] hosted = true``): viewers cannot type a folder path."""
    try:
        return bool(st.secrets.get("app", {}).get("hosted", False))
    except Exception:
        return False


def _stamp(data: DataDir, *names) -> tuple:
    """File modification times, so cached data reloads when a notebook rewrites a file."""
    out = []
    for n in names:
        p = data.root / n
        out.append(p.stat().st_mtime if p.exists() else None)
    return tuple(out)


@st.cache_data(show_spinner="Reading the saved triage answers and refitting the detector baseline...")
def _triage(root: str, mtimes: tuple):
    return load_triage(DataDir.at(root))


@st.cache_data
def _csv(root: str, name: str, mtimes: tuple):
    return DataDir.at(root).read_result_csv(name)


@st.cache_data
def _predictions(path: str, mtime: float):
    return load_predictions_file(path)


@st.cache_data(show_spinner="Reading the log lines...")
def _lines(root: str, dataset: str, unit_id: str):
    return log_lines(DataDir.at(root), dataset, unit_id)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


# ------------------------------------------------------------------ pages

def page_overview(data: DataDir):
    st.title("Contextual log anomaly detection and alert triage")
    st.markdown(
        "The pipeline turns raw logs into a short, ranked, explained list of alerts "
        "(OWASP A09:2025). This dashboard replays its saved outputs; no model is retrained "
        "except the small triage detector baseline, and no LLM is called.")
    cols = st.columns(4)
    steps = [("1 · Parse", "Drain, a mask-only control and a local LLM parser (Qwen3-4B) turn log lines into events (RQ2)."),
             ("2 · Detect", "DeepLog, LogRobust and a parser-free transformer flag anomalous HDFS sessions and BGL windows (RQ1)."),
             ("3 · Triage", "The LLM gives each ATLASv2 Sysmon process start a severity, an explanation, evidence and an ATT&CK technique (RQ3)."),
             ("4 · Review", "Items are reviewed from the top of a ranking down to a cutoff set on validation to keep 95% of attacks.")]
    for c, (h, t) in zip(cols, steps):
        c.markdown(f"**{h}**")
        c.caption(t)

    st.subheader("Where the results stand")
    table = _csv(str(data.root), "results.csv", _stamp(data, "results/results.csv"))
    if table is not None:
        s = detection_summary(table)
        best = s.sort_values("f1", ascending=False).groupby("dataset").head(1)
        st.markdown("**RQ1 · detection** (`dedup` test set, Rule D, mean of seeds): best F1 per dataset")
        st.dataframe(best[["dataset", "parser", "model", "precision", "recall", "f1", "auprc",
                           "false_alarms_per_1k"]], hide_index=True, width="stretch")
    else:
        st.info("`results/results.csv` not found: the detection summary is skipped.")
    _rq3_banner(data)


def _rq3_banner(data: DataDir, results: pd.DataFrame | None = None):
    if results is None:
        results = _csv(str(data.root), "atlasv2_triage_results.csv", _stamp(data, "results/atlasv2_triage_results.csv"))
    st.markdown(f"**RQ3 · triage**: can a ranking keep at least {pct(RECALL_TARGET, 0)} of test attacks "
                "while cutting the number of items an analyst reviews?")
    if results is None:
        st.info("`results/atlasv2_triage_results.csv` not found: run notebook 15.")
        return
    v = rq3_verdict(results)
    if v["goal_met"]:
        st.success("Met on test by " + ", ".join(f"`{r}`" for r in v["met_by"]) +
                   ". Check the bootstrap intervals on the workload page before claiming it.")
        return
    b = v.get("best_cutting")
    msg = ("**Not met on test.** No ranking keeps 95% of test attacks while reviewing fewer items "
           "than reviewing in arrival order.")
    if b:
        msg += (f" The best ranking that does cut the workload, `{b['ranking']}`, reviews "
                f"{pct(b['share_reviewed'])} of test items ({b['reviewed']:,}) but finds "
                f"{b['attacks_found']} of the {b['attacks'] or ''} test attacks: recall {b['recall']:.3f}, against the 0.95 target.")
    if v["review_everything"]:
        msg += (" " + ", ".join(f"`{r}`" for r in v["review_everything"]) +
                " keep every attack only because their validation cutoff is 0, so every item is reviewed.")
    st.warning(msg)


def page_queue(data: DataDir, frames, thresholds):
    st.title("Review queue")
    st.caption("ATLASv2 test items (Sysmon process starts) in the order an analyst would review them. "
               "Severities, explanations and evidence are the LLM's saved answers from notebook 15.")
    test = frames["test"]
    c1, c2, c3 = st.columns([2, 2, 1])
    ranking = c1.selectbox("Rank by", RANKINGS, format_func=LABELS.get)
    show = c2.radio("Show", ["Items in the queue (at or above the val cutoff)", "All test items"], index=0)
    reveal = c3.toggle("Show labels", value=True, help="Hand-checked labels (primary). An analyst would not see these.")
    q = review_queue(test, ranking, thresholds[ranking])
    found = int(q.loc[q["in_queue"], "label"].sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Val cutoff", f"{thresholds[ranking]:.4g}")
    k2.metric("Items to review", f"{int(q['in_queue'].sum()):,} of {len(q):,}",
              help=f"{pct(q['in_queue'].mean())} of the test items")
    k3.metric("Attacks in the queue", f"{found} of {int(q['label'].sum())}")
    k4.metric(f"Test recall (target {RECALL_TARGET:.2f})", f"{found / max(int(q['label'].sum()), 1):.3f}")
    if found / max(int(q["label"].sum()), 1) < RECALL_TARGET:
        st.warning(f"This ranking misses {int(q['label'].sum()) - found} test attacks at its validation cutoff: "
                   "the 95% recall target is not met on test.")
    elif q["in_queue"].all():
        st.warning("Every attack is kept only because every item is in the queue: no workload is saved.")

    view = q if show.startswith("All") else q[q["in_queue"]]
    cols = ["position", "score", "severity", "Image", "explanation", "CommandLine", "ParentImage", "User", "technique"]
    if reveal:
        cols.insert(2, "label")
    disp = view[cols].copy()
    disp["Image"] = disp["Image"].astype(str).str.split("\\").str[-1]
    disp["ParentImage"] = disp["ParentImage"].astype(str).str.split("\\").str[-1]
    if reveal:
        disp["label"] = np.where(disp["label"] == 1, "attack", "benign")
    st.caption(f"{len(view):,} items. Pick a row to see the full item and the LLM's answer.")
    event = st.dataframe(disp.head(2000), hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", height=420,
                         column_config={"score": st.column_config.NumberColumn(format="%.4g"),
                                        "explanation": st.column_config.TextColumn(width="large")})
    rows = event.selection.rows if event and event.selection else []
    if rows:
        _item_detail(view.iloc[rows[0]], reveal)


def _item_detail(item: pd.Series, reveal: bool):
    st.divider()
    st.subheader(f"#{item['position']} · {str(item['Image']).split(chr(92))[-1]}")
    left, right = st.columns(2)
    with left:
        st.markdown("**What the LLM saw**")
        for col, name in [("item_id", "item_id"), ("time", "time"), ("Image", "process"),
                          ("CommandLine", "command line"), ("ParentImage", "parent process"), ("User", "user")]:
            st.markdown(f"*{name}*")
            st.code(str(item.get(col, "")), language=None)
    with right:
        st.markdown("**The LLM's answer**")
        st.metric("Severity", f"{int(item['severity'])} / 100")
        st.write(item["explanation"] or "_(no explanation: the answer could not be parsed, so it scores 0)_")
        st.markdown("*Evidence quoted from the item*")
        for e in item["evidence"] or ["(none)"]:
            st.code(e, language=None)
        st.markdown(f"*ATT&CK technique (recorded, not scored)*: `{item['technique'] if pd.notna(item['technique']) else 'none'}`")
        flags = []
        if not bool(item.get("valid", True)):
            flags.append("could not be parsed after one retry")
        if bool(item.get("retried", False)):
            flags.append("retried once")
        if bool(item.get("hallucinated", False)):
            flags.append("hallucination: cites evidence not in the item")
        if flags:
            st.warning("; ".join(flags))
        if reveal:
            lab = "attack" if item["label"] == 1 else "benign"
            orig = "attack" if item.get("label_original", item["label"]) == 1 else "benign"
            st.info(f"Hand-checked label: **{lab}**" + (f" (original ATLASv2 label: {orig})" if orig != lab else ""))


def page_workload(data: DataDir, frames, thresholds):
    st.title("Workload and recall (RQ3)")
    test = frames["test"]
    saved = _csv(str(data.root), "atlasv2_triage_results.csv", _stamp(data, "results/atlasv2_triage_results.csv"))
    _rq3_banner(data, saved)

    ops = operating_points(test, thresholds)
    if saved is not None:
        merged = ops.merge(saved[["ranking", "recall", "share_reviewed"]], on="ranking", how="left",
                           suffixes=("", "_saved"))
        ok = np.allclose(merged["recall"], merged["recall_saved"], atol=1e-4, equal_nan=True) and \
            np.allclose(merged["share_reviewed"], merged["share_reviewed_saved"], atol=1e-4, equal_nan=True)
        (st.caption if ok else st.error)(
            "Recomputed from the saved answers: matches `atlasv2_triage_results.csv`." if ok else
            "The recomputed operating points differ from `atlasv2_triage_results.csv`: the saved answers or "
            "items have changed since notebook 15 ran. The table shows the recomputed numbers.")

    st.subheader("Each ranking at its validation cutoff, on test")
    t = ops.assign(ranking=ops["ranking"].map(LABELS))
    t = t[["ranking", "val_cutoff", "recall", "attacks_found", "attacks", "share_reviewed", "reviewed", "items"]]
    st.dataframe(t, hide_index=True, width="stretch",
                 column_config={"recall": st.column_config.NumberColumn(format="%.3f"),
                                "share_reviewed": st.column_config.NumberColumn(format="%.4f"),
                                "val_cutoff": st.column_config.NumberColumn(format="%.4g")})
    ci = _csv(str(data.root), "atlasv2_triage_ci.csv", _stamp(data, "results/atlasv2_triage_ci.csv"))
    if ci is not None:
        with st.expander("95% bootstrap intervals (notebook 15)"):
            st.dataframe(ci.round(4), hide_index=True, width="stretch")
    paired = _csv(str(data.root), "atlasv2_triage_paired.csv", _stamp(data, "results/atlasv2_triage_paired.csv"))
    if paired is not None:
        with st.expander("Paired differences, `llm` minus each other ranking (notebook 15)"):
            st.dataframe(paired.round(4), hide_index=True, width="stretch")

    st.subheader("The whole trade-off on test")
    st.caption("Descriptive only (protocol §6): the share of test items reviewed to reach each recall. "
               "Points mark each ranking's validation cutoff; the dashed line is the 95% target. "
               "A cutoff is never chosen from this curve.")
    cv = curves(test)
    cv["ranking_name"] = cv["ranking"].map(LABELS)
    pts = ops.assign(ranking_name=ops["ranking"].map(LABELS))
    scale = alt.Scale(domain=[LABELS[r] for r in RANKINGS], range=[COLOURS[r] for r in RANKINGS])
    base = alt.Chart(cv).mark_line(strokeWidth=2, interpolate="step-after").encode(
        x=alt.X("share_reviewed:Q", title="Share of test items reviewed", axis=alt.Axis(format="%")),
        y=alt.Y("recall:Q", title="Test recall", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("ranking_name:N", scale=scale, title="Ranking"),
        tooltip=[alt.Tooltip("ranking_name:N", title="Ranking"),
                 alt.Tooltip("share_reviewed:Q", format=".2%", title="Reviewed"),
                 alt.Tooltip("recall:Q", format=".1%", title="Recall")])
    dots = alt.Chart(pts).mark_point(size=90, filled=True, stroke="white", strokeWidth=2).encode(
        x="share_reviewed:Q", y="recall:Q", color=alt.Color("ranking_name:N", scale=scale, legend=None),
        tooltip=[alt.Tooltip("ranking_name:N", title="Ranking"),
                 alt.Tooltip("share_reviewed:Q", format=".2%", title="Reviewed at val cutoff"),
                 alt.Tooltip("recall:Q", format=".1%", title="Recall at val cutoff")])
    target = alt.Chart(pd.DataFrame({"y": [RECALL_TARGET]})).mark_rule(strokeDash=[4, 4], color="#898781").encode(y="y:Q")
    st.altair_chart((base + dots + target).properties(height=380), width="stretch")

    va = _csv(str(data.root), "atlasv2_val_attack_scores.csv", _stamp(data, "results/atlasv2_val_attack_scores.csv"))
    if va is not None:
        with st.expander("Why the `llm` cutoff is 0: the validation attacks' scores"):
            st.caption("The cutoff is the ⌈0.95 n⌉-th highest score among the n val attacks, so a few "
                       "low-scored attacks pull it down to 0 and every item ends up in the queue.")
            st.dataframe(va.sort_values("llm").drop(columns=["CommandLine"], errors="ignore"), hide_index=True,
                         width="stretch")
    orig = _csv(str(data.root), "atlasv2_triage_results_original_labels.csv",
                _stamp(data, "results/atlasv2_triage_results_original_labels.csv"))
    if orig is not None:
        with st.expander("Sensitivity: the original ATLASv2 labels (not the primary result)"):
            st.dataframe(orig.round(4), hide_index=True, width="stretch")


def page_quality(data: DataDir, frames):
    st.title("LLM answer quality")
    test = frames["test"]
    q = answer_quality(test)
    c = st.columns(4)
    c[0].metric("Test answers", f"{q['answers']:,}")
    c[1].metric("Retried once", pct(q["retried"], 2))
    c[2].metric("Parse failures after retry (target < 1%)", pct(q["parse_failures"], 2))
    c[3].metric("Hallucination rate", pct(q["hallucinated"], 2),
                help="Valid answers that cite another item or quote evidence that is not in the item.")

    st.subheader("Severity by label (test)")
    st.caption("How far apart the LLM's severities are for attacks and benign items (hand-checked labels).")
    h = test.assign(label_name=np.where(test["label"] == 1, "attack", "benign"),
                    bin=(test["severity"] // 10 * 10).clip(upper=90))
    counts = h.groupby(["label_name", "bin"]).size().reset_index(name="items")
    counts["share"] = counts["items"] / counts.groupby("label_name")["items"].transform("sum")
    chart = alt.Chart(counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("bin:O", title="LLM severity (bins of 10)"),
        xOffset="label_name:N",
        y=alt.Y("share:Q", title="Share of items in the class", axis=alt.Axis(format="%")),
        color=alt.Color("label_name:N", title="Label",
                        scale=alt.Scale(domain=["attack", "benign"], range=["#eb6834", "#2a78d6"])),
        tooltip=["label_name", "bin", "items", alt.Tooltip("share:Q", format=".1%")])
    st.altair_chart(chart.properties(height=300), width="stretch")

    st.subheader("ATT&CK techniques named (recorded, not scored)")
    st.dataframe(test["technique"].dropna().value_counts().rename_axis("technique").reset_index(name="answers"),
                 hide_index=True)
    kappa = _csv(str(data.root), "atlasv2_ratings_kappa.csv", _stamp(data, "results/atlasv2_ratings_kappa.csv"))
    st.subheader("Blind ratings")
    if kappa is None:
        st.info("The rating sheet is written but no filled sheet is back yet, so there is no rater agreement "
                "(Cohen's kappa) to show.")
    else:
        st.dataframe(kappa.round(3), hide_index=True)


def page_detection(data: DataDir):
    st.title("Detected anomalies (RQ1, RQ2)")
    table = _csv(str(data.root), "results.csv", _stamp(data, "results/results.csv"))
    if table is not None:
        test_set = st.radio("Test set", ["dedup", "full"], horizontal=True,
                            help="`dedup` (the main result) leaves out test sessions whose event sequence already occurs in train or val.")
        s = detection_summary(table, test_set)
        st.caption("Seed mean (± SD in the `_sd` columns), Rule D thresholds, latest run of each model only.")
        st.dataframe(s, hide_index=True, width="stretch")
    files = prediction_files(data)
    if not files:
        st.info("No `results/predictions/*.npz` files found: the per-session view needs notebooks 04, 08, 10 or 11.")
        return
    st.subheader("Flagged sessions and windows")
    c1, c2, c3 = st.columns([3, 1, 1])
    path = c1.selectbox("Model predictions", files, format_func=lambda p: p.stem)
    p = _predictions(str(path), path.stat().st_mtime)
    seed_i = c2.selectbox("Seed", range(len(p.seeds)), format_func=lambda i: str(p.seeds[i]))
    dedup = c3.toggle("dedup only", value=True)
    f = p.frame(seed_i, dedup)
    oc = outcome_counts(f)
    k = st.columns(4)
    for col, (name, n) in zip(k, oc.items()):
        col.metric(name.capitalize(), f"{n:,}")
    if len(p.settings):
        st.caption(f"Setting for this seed: `{p.settings[seed_i]}`. {len(f):,} test "
                   f"{'sessions' if p.dataset == 'hdfs' else 'windows'}.")

    order = list(OUTCOME_COLOURS)
    hist = alt.Chart(f).mark_bar().encode(
        x=alt.X("score:Q", bin=alt.Bin(maxbins=40), title="Anomaly score"),
        y=alt.Y("count():Q", title="Test units", stack=True),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=order, range=[OUTCOME_COLOURS[o] for o in order]),
                        title="Outcome"),
        tooltip=["outcome", "count()"])
    st.altair_chart(hist.properties(height=260), width="stretch")

    pick = st.multiselect("Outcomes to list", order, default=["true alarm", "false alarm", "missed anomaly"])
    lst = f[f["outcome"].isin(pick)].sort_values("score", ascending=False)
    ev = st.dataframe(lst, hide_index=True, width="stretch", height=300, on_select="rerun",
                      selection_mode="single-row")
    rows = ev.selection.rows if ev and ev.selection else []
    if rows:
        uid = lst.iloc[rows[0]][p.id_name]
        lines = _lines(str(data.root), p.dataset, str(uid))
        st.markdown(f"**Log lines of `{uid}`** (first 300)")
        if lines is None:
            st.info("The processed line files are not in the data folder, so the raw lines cannot be shown.")
        elif lines.empty:
            st.info("This id is not in the processed sessions/windows file.")
        else:
            st.dataframe(lines, hide_index=True, width="stretch")


def page_report():
    st.title("Final results")
    st.caption("The tables and figures committed in `results/` (aggregate numbers only). "
               "See `report/final_report.md` for how to read them.")
    tables = report_tables(REPO)
    if "rq3_triage_results" in tables:
        _rq3_banner(None, rq3_from_report(tables["rq3_triage_results"]))
    figs = sorted((REPO / "results" / "figures").glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for c, f in zip(cols, figs[i:i + 2]):
            c.image(str(f), caption=f.stem.replace("_", " "), width="stretch")
    st.subheader("Tables")
    for name, t in tables.items():
        with st.expander(name.replace("_", " ")):
            st.dataframe(t, hide_index=True, width="stretch")


ITEM_PAGES = ["Overview", "Review queue", "Workload (RQ3)", "Answer quality", "Detected anomalies"]


def main():
    st.set_page_config(page_title="Log triage demo", page_icon="🛡️", layout="wide")
    root, hosted = _resolve_data_dir()
    with st.sidebar:
        st.header("Log anomaly triage")
        if not hosted:
            root = st.text_input("Data folder", root or "",
                                 help="The shared Drive folder G6-log-anomaly, or a local copy with the same layout. "
                                      "Leave empty for the final results and live triage only.") or None
        data = DataDir.at(root) if root and Path(root).expanduser().exists() else None
        pages = ITEM_PAGES + ["Final results", "Live triage"] if data else ["Final results", "Live triage"]
        page = st.radio("Page", pages)
        if data is None:
            st.caption("No results folder or bundle: only the committed results and live triage are shown.")
    if root and data is None:
        st.error(f"Data folder `{root}` not found. In Colab, mount Drive first; locally, pass `--data-dir`, "
                 "or try `python dashboard/make_demo_data.py demo_data` for synthetic data.")
    if data is not None and data.is_demo:
        st.warning("**Synthetic demo data.** Every number on this page is made up by `make_demo_data.py`; "
                   "none is a project result.")
    if page == "Final results":
        page_report()
        return
    if page == "Live triage":
        page_live(load_detector(data) if data else None)
        return
    if page == "Overview":
        page_overview(data)
        return
    if page == "Detected anomalies":
        page_detection(data)
        return
    missing = data.missing_for_triage()
    if missing:
        st.error("Missing for the triage pages: " + ", ".join(f"`{m}`" for m in missing) +
                 ". Run notebooks 12 and 15 first.")
        st.stop()
    frames, thresholds = _triage(str(data.root), _stamp(data, "data/processed/atlasv2_items.parquet",
                                                        "results/atlasv2_triage_answers.parquet",
                                                        "results/atlasv2_attack_label_check.csv",
                                                        "dashboard_bundle/triage_scored.parquet"))
    {"Review queue": page_queue, "Workload (RQ3)": page_workload}.get(page, lambda d, f, t: page_quality(d, f))(
        data, frames, thresholds)


main()
