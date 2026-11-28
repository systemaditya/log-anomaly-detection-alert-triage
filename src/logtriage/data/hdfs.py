"""Load the Loghub HDFS_v1 dataset and group it into labelled block sessions.

HDFS_v1 lines look like:

    081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating

i.e. date (yymmdd), time (hhmmss), pid, level, component, then the message.
Labels are given per block ID in ``anomaly_label.csv``, so a "session" is every
line that mentions the same block ID (the standard grouping used by DeepLog,
LogRobust and the Loghub benchmark).
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

LINE_RE = re.compile(r"^(\d{6}) (\d{6}) (\d+) (\w+) ([^:]+): (.*)$")
BLOCK_RE = re.compile(r"blk_-?\d+")

LINE_SCHEMA = pa.schema(
    [
        ("line_id", pa.int64()),
        ("timestamp", pa.timestamp("s")),
        ("pid", pa.int32()),
        ("level", pa.string()),
        ("component", pa.string()),
        ("content", pa.string()),
        ("block_ids", pa.list_(pa.string())),
    ]
)


def parse_line(line: str) -> Optional[dict]:
    """Parse one raw HDFS line. Returns None if the line does not match the format."""
    m = LINE_RE.match(line.rstrip("\n"))
    if m is None:
        return None
    date, time, pid, level, component, content = m.groups()
    return {
        "timestamp": datetime(
            2000 + int(date[:2]), int(date[2:4]), int(date[4:6]),
            int(time[:2]), int(time[2:4]), int(time[4:6]),
        ),
        "pid": int(pid),
        "level": level,
        "component": component,
        "content": content,
        # A line can mention more than one block (e.g. delete requests); keep each once.
        "block_ids": list(dict.fromkeys(BLOCK_RE.findall(content))),
    }


def _iter_parsed(path: Path, max_lines: Optional[int]) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_id, line in enumerate(f, start=1):
            if max_lines is not None and line_id > max_lines:
                break
            rec = parse_line(line)
            if rec is None:
                continue
            rec["line_id"] = line_id
            yield rec


def log_to_parquet(
    log_path: str | Path,
    out_path: str | Path,
    max_lines: Optional[int] = None,
    chunk_size: int = 1_000_000,
) -> int:
    """Parse HDFS.log into a Parquet file, one row per line, in chunks to keep RAM low.

    Returns the number of lines written. ``line_id`` is the 1-based line number in the
    raw file, so it can always be traced back to the original log.
    """
    log_path, out_path = Path(log_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = LINE_SCHEMA.names
    written = 0
    buf: list[dict] = []
    with pq.ParquetWriter(out_path, LINE_SCHEMA) as writer:
        for rec in _iter_parsed(log_path, max_lines):
            buf.append(rec)
            if len(buf) >= chunk_size:
                writer.write_table(pa.Table.from_pylist(buf, schema=LINE_SCHEMA))
                written += len(buf)
                buf = []
        if buf:
            writer.write_table(pa.Table.from_pylist(buf, schema=LINE_SCHEMA))
            written += len(buf)
    return written


def load_labels(label_path: str | Path) -> pd.DataFrame:
    """Read anomaly_label.csv into columns ``block_id`` and ``label`` (1 = anomaly, 0 = normal)."""
    df = pd.read_csv(label_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"BlockId": "block_id", "Label": "label"})
    df["label"] = (df["label"].astype(str).str.strip().str.lower() == "anomaly").astype(int)
    return df[["block_id", "label"]]


def load_event_traces(traces_path: str | Path) -> pd.DataFrame:
    """Read Loghub's ``preprocessed/Event_traces.csv``: the ground-truth event sequence
    of every block, made by Loghub with hand-written templates rather than a parser.

    Output columns: ``block_id``; ``gt_events``, the list of event numbers in log order
    (event 5 is template E5 in ``HDFS.log_templates.csv``); ``gt_label`` (1 = "Fail");
    and ``anomaly_type``, Loghub's anomaly category (missing for normal blocks).
    """
    df = pd.read_csv(traces_path, usecols=["BlockId", "Label", "Type", "Features"])
    # Features look like "[E5,E22,E5,E11]".
    events = df["Features"].str.strip("[]").str.split(",").map(
        lambda ids: [int(e.strip()[1:]) for e in ids if e.strip()]
    )
    return pd.DataFrame(
        {
            "block_id": df["BlockId"],
            "gt_events": events,
            "gt_label": (df["Label"].astype(str).str.strip() == "Fail").astype(int),
            "anomaly_type": df["Type"],
        }
    )


def build_sessions(lines: pd.DataFrame, labels: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Group parsed lines into one row per block ID.

    Output columns: ``block_id``, ``start_time``, ``end_time``, ``n_lines``,
    ``line_ids`` (list, in log order) and, if labels are given, ``label``.
    Lines without a block ID are dropped; lines with several block IDs count
    towards each of them.
    """
    exploded = (
        lines[["line_id", "timestamp", "block_ids"]]
        .explode("block_ids")
        .dropna(subset=["block_ids"])
        .rename(columns={"block_ids": "block_id"})
        .sort_values("line_id", kind="stable")
    )
    sessions = (
        exploded.groupby("block_id", sort=False)
        .agg(
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            n_lines=("line_id", "size"),
            line_ids=("line_id", list),
        )
        .reset_index()
    )
    if labels is not None:
        sessions = sessions.merge(labels, on="block_id", how="left")
        missing = int(sessions["label"].isna().sum())
        if missing:
            print(f"warning: {missing} sessions have no label and were dropped")
            sessions = sessions.dropna(subset=["label"])
        sessions["label"] = sessions["label"].astype(int)
    return sessions.sort_values("start_time", kind="stable").reset_index(drop=True)
