"""Load the Loghub BGL (Blue Gene/L) dataset and group it into fixed windows.

BGL lines look like:

    - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected

i.e. alert tag, Unix time, date, node, time (to the microsecond), node again, type,
component, level, then the message. The alert tag is the label: "-" marks a normal
line, anything else (for example ``KERNDTLB``) is the alert category of an anomalous
line. Unlike HDFS, BGL has no session identifier, so lines are grouped into fixed
windows of consecutive lines in time order (evaluation protocol §2).
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

LINE_RE = re.compile(
    r"^(\S+) (\d+) (\d{4}\.\d\d\.\d\d) (\S+) (\d{4}-\d\d-\d\d-\d\d\.\d\d\.\d\d\.\d{6}) (\S+) (\S+) (\S+) (\S+)(?: (.*))?$"
)

LINE_SCHEMA = pa.schema(
    [
        ("line_id", pa.int64()),
        ("timestamp", pa.timestamp("us")),
        ("node", pa.string()),
        ("component", pa.string()),
        ("level", pa.string()),
        ("content", pa.string()),
        ("alert", pa.string()),  # alert category; null for a normal line
    ]
)


def parse_line(line: str) -> Optional[dict]:
    """Parse one raw BGL line. Returns None if the line does not match the format."""
    m = LINE_RE.match(line.rstrip("\n"))
    if m is None:
        return None
    tag, _, _, node, time, _, _, component, level, content = m.groups()
    return {
        "timestamp": datetime.strptime(time, "%Y-%m-%d-%H.%M.%S.%f"),
        "node": node,
        "component": component,
        "level": level,
        "content": content or "",
        "alert": None if tag == "-" else tag,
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
    """Parse BGL.log into a Parquet file, one row per line, in chunks to keep RAM low.

    Returns the number of lines written. ``line_id`` is the 1-based line number in the
    raw file, so it can always be traced back to the original log.
    """
    log_path, out_path = Path(log_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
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


def fixed_windows(lines: pd.DataFrame, size: int = 100) -> pd.DataFrame:
    """Group lines into non-overlapping windows of ``size`` consecutive lines in time order.

    ``lines`` needs ``line_id``, ``timestamp`` and ``alert`` columns. Lines are ordered by
    timestamp (ties keep log order); window 0 holds the first ``size`` lines, and so on;
    the last window may be shorter. A window is anomalous (``label`` 1) if any of its
    lines is an alert. Output columns: ``window_id``, ``start_time``, ``end_time``,
    ``n_lines``, ``line_ids`` (list, in time order), ``n_alert_lines`` and ``label``,
    sorted by ``start_time`` like ``hdfs.build_sessions``, so ``chronological_split``
    applies unchanged.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    ordered = (
        lines[["line_id", "timestamp", "alert"]]
        .sort_values(["timestamp", "line_id"], kind="stable")
        .reset_index(drop=True)
    )
    windows = (
        ordered.assign(window_id=np.arange(len(ordered)) // size)
        .groupby("window_id", sort=True)
        .agg(
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            n_lines=("line_id", "size"),
            line_ids=("line_id", list),
            n_alert_lines=("alert", "count"),
        )
        .reset_index()
    )
    windows["label"] = (windows["n_alert_lines"] > 0).astype(int)
    return windows
