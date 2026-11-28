"""Train/validation/test splitting shared by every model, so all results use the same test set.

We split by time, never at random: training on the earliest sessions and testing on
the latest mirrors real deployment and avoids the leakage that inflates scores when
future log patterns appear in training (Le & Zhang, ICSE 2022).

The validation split sits between train and test. It is the only place to choose
settings (DeepLog's g, a decision threshold, the number of epochs), so the test split
is used once per final model.
"""

from __future__ import annotations

import pandas as pd

SPLITS = ["train", "val", "test"]


def _count(n: int, frac: float) -> int:
    # Round away float noise first: 10 * (0.7 + 0.1) is 7.999..., which must count as 8.
    return int(round(n * frac, 6))


def chronological_split(
    sessions: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
    time_col: str = "start_time",
) -> pd.DataFrame:
    """Return a copy of ``sessions`` with a ``split`` column: "train" for the earliest
    ``train_frac`` of sessions by ``time_col``, "val" for the next ``val_frac`` and
    "test" for the rest.

    The test split depends only on ``train_frac + val_frac``, so moving the line
    between train and val never changes which sessions are tested. The default
    70/10/20 has the same test split as the earlier 80/20 (``val_frac=0``).
    """
    if not (0 < train_frac < 1 and 0 <= val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("need 0 < train_frac, 0 <= val_frac and train_frac + val_frac < 1")
    out = sessions.sort_values(time_col, kind="stable").reset_index(drop=True)
    n_train = _count(len(out), train_frac)
    n_fit = _count(len(out), train_frac + val_frac)
    out["split"] = "test"
    out.loc[: n_fit - 1, "split"] = "val"
    out.loc[: n_train - 1, "split"] = "train"
    return out


def mark_duplicates(sessions: pd.DataFrame, key: str, split_col: str = "split") -> pd.DataFrame:
    """Return a copy of ``sessions`` with a boolean ``duplicate`` column.

    A val session is a duplicate if its ``key`` sequence also occurs in train; a test
    session if it occurs in train or val. Train sessions are never duplicates. A
    model can score a duplicate by remembering it rather than generalising, so
    Le & Zhang (ICSE 2022) evaluate without them.

    Rows are flagged, not dropped, so results can be reported both with and without
    duplicates. ``key`` should hold one sequence (list) per session; use a
    parser-independent sequence (the ground-truth events) so every parser and model
    is scored on the same deduplicated test set.
    """
    seqs = sessions[key].map(tuple)
    out = sessions.copy()
    out["duplicate"] = False
    seen: set = set()
    for name in SPLITS:
        rows = out[split_col] == name
        if name != SPLITS[0]:
            out.loc[rows, "duplicate"] = seqs[rows].map(seen.__contains__).astype(bool)
        seen.update(seqs[rows])
    return out


def split_summary(sessions: pd.DataFrame, time_col: str = "start_time") -> pd.DataFrame:
    """One row per split: session count, anomaly count and rate, time range and, if
    ``mark_duplicates`` was run, the sessions and anomalies left after removing duplicates."""
    agg = {"sessions": ("split", "size"), "first": (time_col, "min"), "last": (time_col, "max")}
    if "label" in sessions:
        agg["anomalies"] = ("label", "sum")
    summary = sessions.groupby("split").agg(**agg)
    if "anomalies" in summary:
        summary["anomaly_rate"] = (summary["anomalies"] / summary["sessions"]).round(4)
    if "duplicate" in sessions:
        kept = sessions[~sessions["duplicate"]].groupby("split")
        summary["sessions_dedup"] = kept.size().reindex(summary.index, fill_value=0)
        if "label" in sessions:
            summary["anomalies_dedup"] = kept["label"].sum().reindex(summary.index, fill_value=0)
    return summary.reindex([s for s in SPLITS if s in summary.index])
