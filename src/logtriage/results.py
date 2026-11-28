"""The shared results table: one row per model run, kept in the Drive folder."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

FIRST_COLUMNS = ["run_at", "dataset", "parser", "model", "seed", "test_set", "tuned_on", "params"]


def append_result(path: str | Path, row: dict) -> pd.DataFrame:
    """Add one run to the results CSV and return the whole table.

    Unlike ``to_csv(mode="a")``, this keeps columns lined up when a new column
    (such as ``seed``) appears: older rows simply get an empty value for it.
    """
    path = Path(path)
    row = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **row}
    table = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True) if path.exists() \
        else pd.DataFrame([row])
    order = [c for c in FIRST_COLUMNS if c in table] + [c for c in table if c not in FIRST_COLUMNS]
    table = table[order]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


RUN_KEYS = ["dataset", "parser", "model", "seed", "test_set", "tuned_on"]


def latest_runs(table: pd.DataFrame) -> pd.DataFrame:
    """Keep only the latest row of each run (dataset, parser, model, seed, test set and
    ``tuned_on``), as protocol §9 (D3, D9) says summaries do: a rerun after a bug fix appends
    new rows and leaves the old ones in the table, which must not be averaged in."""
    keys = [k for k in RUN_KEYS if k in table]
    return table.drop_duplicates(keys, keep="last")


def summarise(table: pd.DataFrame, metrics=("precision", "recall", "f1", "auprc", "false_alarms_per_1k")) -> pd.DataFrame:
    """Mean and standard deviation over seeds for each dataset, parser and model, for
    each ``test_set`` ("dedup" or "full") and for each ``tuned_on`` (the validation
    data the decision threshold was chosen on) when the table has those columns.
    Rows with an empty key, such as runs logged before ``test_set`` existed or with an
    untuned threshold, are left out."""
    keys = ["dataset", "parser", "model"] + [k for k in ("test_set", "tuned_on") if k in table]
    present = [m for m in metrics if m in table]
    return table.groupby(keys)[present].agg(["mean", "std"]).round(4)
