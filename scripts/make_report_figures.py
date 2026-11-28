"""Draw the final report's figures from the summary tables in results/tables/.

Run from the repository root:

    pip install matplotlib pandas
    python scripts/make_report_figures.py

Every number plotted comes from a CSV in results/tables/, which in turn is
copied from the executed notebooks (see each row's `source` column). Nothing
here trains, scores or resamples anything.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

# Fixed categorical order (never cycled); each entity keeps its colour in every figure.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"

MODEL_COLOUR = {"DeepLog": BLUE, "LogRobust": ORANGE, "Transformer": AQUA}
PARSER_COLOUR = {"Drain": BLUE, "Mask": ORANGE, "LLM": AQUA, "GroundTruth": YELLOW}
RANKING_COLOUR = {
    "llm": BLUE, "detector": ORANGE, "llm+detector": AQUA,
    "severity_rule": YELLOW, "time_order": MAGENTA, "random (mean of 100)": GREEN,
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def base_model(name: str) -> str:
    return name.replace("+clip", "")


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, facecolor="white")
    plt.close(fig)
    print("wrote", FIGURES / name)


def rq1_metric(metric: str, label: str, filename: str, log: bool = False) -> None:
    df = pd.read_csv(TABLES / "rq1_detection_dedup.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharex=not log)
    for ax, dataset in zip(axes, ["HDFS", "BGL"]):
        d = df[df.dataset == dataset].reset_index(drop=True)
        ys = list(range(len(d)))[::-1]
        for y, (_, r) in zip(ys, d.iterrows()):
            colour = MODEL_COLOUR[base_model(r.model)]
            primary = r.analysis == "primary"
            lo, hi = r[f"{metric}_ci_low"], r[f"{metric}_ci_high"]
            ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle="round")
            ax.plot(r[metric], y, "o", ms=8, mew=2,
                    color=colour if primary else "white",
                    mec="white" if primary else colour)
            ax.annotate(f"{r[metric]:.3g}" if log else f"{r[metric]:.3f}",
                        (hi, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([m + ("" if a == "primary" else "  (sensitivity)")
                            for m, a in zip(d.model, d.analysis)])
        ax.set_title(f"{dataset}, dedup test set")
        ax.set_xlabel(label)
        if log:
            ax.set_xscale("log")
        ax.grid(axis="y", visible=False)
    if not log:
        axes[0].set_xlim(0, 1.08)
    fig.text(0.01, -0.06, "Seed mean (3 seeds) with 95% stratified bootstrap interval. "
             "Filled = primary result; hollow = gradient-clipping sensitivity analysis "
             "(declared after primary results were seen, D7).", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, filename)


def rq2_parsing() -> None:
    sample = pd.read_csv(TABLES / "rq2_parsing_accuracy_sample.csv")
    full = pd.read_csv(TABLES / "rq2_grouping_accuracy_full_hdfs.csv")
    rows = []
    for _, r in sample.iterrows():
        rows.append((f"{r.dataset} 2,000-line sample", r.parser.split(" ")[0], r.grouping_accuracy))
    for _, r in full.iterrows():
        rows.append(("HDFS full log (11.2M lines)", r.parser.split(" ")[0], r.grouping_accuracy))
    df = pd.DataFrame(rows, columns=["where", "parser", "ga"])
    groups = ["HDFS 2,000-line sample", "BGL 2,000-line sample", "HDFS full log (11.2M lines)"]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    offsets = {"Drain": 0.22, "Mask": 0.0, "LLM": -0.22}
    for gi, g in enumerate(groups):
        y0 = len(groups) - 1 - gi
        for _, r in df[df["where"] == g].iterrows():
            y = y0 + offsets[r.parser]
            ax.plot([0.8, r.ga], [y, y], color=GRID, lw=1.5, zorder=1)
            ax.plot(r.ga, y, "o", ms=8, color=PARSER_COLOUR[r.parser], mec="white", mew=2, zorder=3)
            ax.annotate(f"{r.ga:.3f}", (r.ga, y), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(groups))[::-1])
    ax.set_yticklabels(groups)
    ax.set_xlim(0.8, 1.03)
    ax.set_xlabel("Grouping accuracy (axis starts at 0.80)")
    ax.set_title("RQ2: grouping accuracy by parser")
    ax.grid(axis="y", visible=False)
    for p in ["Drain", "Mask", "LLM"]:
        ax.plot([], [], "o", color=PARSER_COLOUR[p], label={"Mask": "Mask-only control",
                                                         "LLM": "LLM (Qwen3-4B)"}.get(p, p))
    ax.legend(loc="upper left", fontsize=8.5, ncol=3, bbox_to_anchor=(0, -0.3))
    fig.tight_layout()
    save(fig, "fig3_rq2_grouping_accuracy.png")


def rq2_downstream() -> None:
    df = pd.read_csv(TABLES / "rq2_downstream_detection.csv")
    panels = [
        ("BGL, LogRobust", (df.dataset == "BGL") & (df.model == "LogRobust")),
        ("HDFS, LogRobust (primary)", (df.dataset == "HDFS") & (df.model == "LogRobust")),
        ("HDFS, LogRobust+clip (sensitivity)", (df.dataset == "HDFS") & (df.model == "LogRobust+clip")),
        ("HDFS, DeepLog", (df.dataset == "HDFS") & (df.model == "DeepLog")),
    ]
    order = ["Drain", "Mask", "LLM", "GroundTruth"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, (title, mask) in zip(axes, panels):
        d = df[mask].set_index("parser")
        for i, p in enumerate(order):
            if p not in d.index:
                continue
            r = d.loc[p]
            ax.errorbar(i, r.f1_mean, yerr=r.f1_sd, fmt="o", ms=8, color=PARSER_COLOUR[p],
                        mec="white", mew=2, elinewidth=2, capsize=0)
            ax.annotate(f"{r.f1_mean:.2f}", (i, r.f1_mean), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["Drain", "Mask", "LLM", "Ground\ntruth"], fontsize=8.5)
        ax.set_xlim(-0.5, 3.7)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("dedup F1 (mean ± SD, 3 seeds)")
    fig.text(0.01, -0.05, "BGL has no whole-log ground truth, so no ground-truth parser run. "
             "Clipped runs are a sensitivity analysis declared after the primary rows were seen (D9).",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "fig4_rq2_downstream_f1.png")


def rq3_workload() -> None:
    df = pd.read_csv(TABLES / "rq3_triage_results.csv")
    d = df[df.analysis == "primary"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhspan(0.95, 1.03, color="#e8f1fb", zorder=0)
    ax.axhline(0.95, color=BLUE, lw=1, ls="--", zorder=1)
    ax.text(0.3, 0.957, "goal: keep ≥ 95% of attacks", color=BLUE, fontsize=8.5,
            ha="center", va="bottom")
    nudges = {"llm": None, "severity_rule": (-10, 8, "right"),
              "detector": (8, -8, "left"), "llm+detector": (8, 6, "left"),
              "time_order": (-8, 0, "right"), "random (mean of 100)": (-8, 0, "right")}
    for _, r in d.iterrows():
        ax.plot(r.share_reviewed, r.test_recall, "o", ms=9, color=RANKING_COLOUR[r.ranking],
                mec="white", mew=2, zorder=3)
        if nudges[r.ranking] is None:
            continue
        dx, dy, ha = nudges[r.ranking]
        found = int(r.attacks_found) if float(r.attacks_found).is_integer() else r.attacks_found
        name = "llm and severity_rule" if r.ranking == "severity_rule" else r.ranking
        ax.annotate(f"{name}: {found}/38 found, {r.share_reviewed:.1%} reviewed",
                    (r.share_reviewed, r.test_recall), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=8.5, color=INK)
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(0.4, 1.03)
    ax.set_xlabel("Share of test items reviewed (workload)")
    ax.set_ylabel("Test recall at the val cutoff")
    ax.set_title("RQ3: no ranking keeps 95% of attacks while cutting workload")
    fig.text(0.01, -0.04, "Hand-checked labels (primary), 2,160 test items, 38 attacks. Each "
             "cutoff keeps ⌈0.95 n⌉ of the 20 val attacks and is then applied to test.",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "fig5_rq3_recall_vs_workload.png")


def rq3_curve() -> None:
    df = pd.read_csv(TABLES / "rq3_workload_at_recall_test_curve.csv")
    res = pd.read_csv(TABLES / "rq3_triage_results.csv")
    res = res[res.analysis == "primary"].set_index("ranking")
    order = ["detector", "llm+detector", "time_order", "random (mean of 100)", "llm", "severity_rule"]
    df = df.set_index("ranking").loc[order]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ys = list(range(len(order)))[::-1]
    for y, rk in zip(ys, order):
        at95 = df.loc[rk, "share_at_recall_0.95"]
        val = res.loc[rk, "share_reviewed"]
        c = RANKING_COLOUR[rk]
        ax.plot([min(at95, val), max(at95, val)], [y, y], color=GRID, lw=2, zorder=1)
        ax.plot(at95, y, "o", ms=9, color=c, mec="white", mew=2, zorder=3)
        ax.plot(val, y, "o", ms=8, color="white", mec=c, mew=2, zorder=3)
        lo_x, hi_x = min(at95, val), max(at95, val)
        if hi_x < 0.5:
            anchor, dx, ha = hi_x, 10, "left"
        elif lo_x > 0.5:
            anchor, dx, ha = lo_x, -10, "right"
        else:
            anchor, dx, ha = hi_x, -10, "right"
        ax.annotate(f"{at95:.1%} on the curve, {val:.1%} at the val cutoff",
                    (anchor, y), xytext=(dx, 0), textcoords="offset points",
                    ha=ha, va="center", fontsize=8, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(order)
    ax.set_xlim(-0.03, 1.05)
    ax.set_xlabel("Share of test items reviewed")
    ax.set_title("RQ3: the detector ranks well on test, but its val cutoff did not transfer")
    ax.plot([], [], "o", color=MUTED, label="smallest share reaching 95% recall on the test curve (descriptive)")
    ax.plot([], [], "o", color="white", mec=MUTED, mew=2, label="share reviewed at the val cutoff (primary)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), fontsize=8.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig6_rq3_test_curve_vs_val_cutoff.png")


def robustness() -> None:
    df = pd.read_csv(TABLES / "robustness_f1_drop.csv")
    rows = [("Drain", "DeepLog"), ("Drain", "LogRobust"), ("none", "Transformer")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, dataset in zip(axes, ["HDFS", "BGL"]):
        ends = []
        for parser, detector in rows:
            d = df[(df.dataset == dataset) & (df.parser == parser)
                   & (df.detector == detector)].sort_values("rate")
            c = MODEL_COLOUR[detector]
            x = d.rate * 100
            ax.fill_between(x, d.ci_low, d.ci_high, color=c, alpha=0.18, lw=0)
            ax.plot(x, d.f1_drop, "o-", color=c, ms=6, mec="white", mew=1.5,
                    label=f"{detector} ({'no parser' if parser == 'none' else parser})")
            ends.append(d.iloc[-1])
        # Label each line's 20% value; nudge labels apart where two ends nearly meet.
        ends.sort(key=lambda r: r.f1_drop, reverse=True)
        for i, last in enumerate(ends):
            close = [o for o in ends if o is not last and abs(o.f1_drop - last.f1_drop) < 0.015]
            dy = (6 if all(last.f1_drop >= o.f1_drop for o in close) else -6) if close else 0
            ax.annotate(f"{last.f1_drop:+.3f}", (last.rate * 100, last.f1_drop),
                        xytext=(6, dy), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks([5, 10, 20])
        ax.set_xlim(3, 24)
        ax.set_title(f"{dataset}, dedup test set")
        ax.set_xlabel("Test lines altered (%)")
    axes[0].set_ylabel("F1 drop (altered minus clean)")
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.text(0.01, -0.04, "One draw of alterations (seed 0); bands are paired 95% bootstrap "
             "intervals over test units. Notebook 18.", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "fig7_robustness_f1_drop.png")


if __name__ == "__main__":
    rq1_metric("f1", "F1 (anomaly class)", "fig1_rq1_f1.png")
    rq1_metric("false_alarms_per_1k", "False alarms per 1,000 normal sessions/windows (log scale)",
               "fig2_rq1_false_alarms.png", log=True)
    rq2_parsing()
    rq2_downstream()
    rq3_workload()
    rq3_curve()
    robustness()
