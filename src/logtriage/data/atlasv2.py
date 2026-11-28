"""Load ATLASv2's Sysmon logs as triage items, labelled and split by time (protocol §6, RQ3).

ATLASv2 (Riddle, Westfall and Bates, 2023) recorded two Windows 7 hosts (h1, h2) for
four benign days and one attack day. Its Sysmon logs are Event Viewer XML exports:

    data/benign/h1/sysmon/sysmon-h1-benign-3.xml    one file per benign day (cumulative)
    data/attack/h1/sysmon/sysmon-h1-m1.xml          one file per host and attack run

Sysmon was configured for process start (EventID 1) and end (5) only. Each triage item
is one process start: program, command line, parent, user and time.

The benign exports are cumulative (day 3's file repeats days 1 and 2), and attack files
overlap, so events are de-duplicated on ``(host, record_id, time)``. The time is needed
because every attack ran on a fresh snapshot of the virtual machine, which rewinds the
event counter: different runs reuse record ids for different events.

Ground truth comes from the Windows Security logs, extracted once by
``scripts/extract_atlas_labels.py`` into ``atlasv2_groundtruth_events.csv``. An item is an
attack if its ``(host, process id, program)`` matches a labelled event of an attack run,
within that run's labelled time span ± 5 minutes. Process id **and** program must match,
because Windows reuses process ids. Each labelled event names the process it is about:
the new process of a process creation (4688), the acting process of a file access (4663)
or network connection (5156); a creator's id is never paired with its child's name.
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

# Split boundaries (protocol §6, RQ3): train = benign days and s1-s3, val = m1-m3,
# test = m4-m6 and s4. Fixed before any RQ3 run.
TRAIN_END = pd.Timestamp("2022-07-19 15:30", tz="UTC")
VAL_END = pd.Timestamp("2022-07-19 21:30", tz="UTC")
LABEL_MARGIN = pd.Timedelta("5min")

# Fields kept from each Sysmon event. Only the process fields are shown to a triage model;
# file name, run name and period are bookkeeping and must never reach it (protocol §6).
FIELDS = ["ProcessId", "ProcessGuid", "Image", "CommandLine", "ParentProcessId",
          "ParentImage", "ParentCommandLine", "User", "IntegrityLevel", "CurrentDirectory"]
ITEM_COLUMNS = ["item_id", "host", "time", "Image", "CommandLine", "ParentImage",
                "ParentCommandLine", "User", "IntegrityLevel", "CurrentDirectory"]

_FILE_RE = re.compile(r"sysmon-(h\d+)-(.+)\.xml$", re.I)
_DATA_RE = re.compile(r"<Data Name=['\"]([^'\"]+)['\"]>(.*?)</Data>", re.S)
_XML_ESCAPES = {"&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'", "&amp;": "&"}


def _unescape(s: str) -> str:
    for k, v in _XML_ESCAPES.items():  # &amp; last, so "&amp;lt;" stays "&lt;"
        s = s.replace(k, v)
    return s


def _one(pattern: str, text: str) -> str:
    m = re.search(pattern, text)
    return m.group(1) if m else ""


def read_text(path: str | Path) -> str:
    """Read an Event Viewer export whatever its encoding (UTF-16 is common on Windows)."""
    raw = Path(path).read_bytes()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return raw.decode(enc, errors="replace")


def extract_zip(zip_path: str | Path, out_dir: str | Path) -> Path:
    """Unzip, also when the zip was made on Windows with backslashes in its paths."""
    out_dir = Path(out_dir)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            name = m.filename.replace("\\", "/")
            if m.is_dir() or name.endswith("/"):
                continue
            target = out_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
    return out_dir


def parse_sysmon_file(path: str | Path) -> list[dict]:
    """One dict per event in a Sysmon XML export."""
    path = Path(path)
    m = _FILE_RE.search(path.name)
    if m is None:
        raise ValueError(f"not a Sysmon export name: {path.name}")
    host, run = m.group(1).lower(), m.group(2)
    rows = []
    for ev in read_text(path).split("</Event>")[:-1]:
        data = {k: _unescape(v.strip()) for k, v in _DATA_RE.findall(ev)}
        rows.append({
            "host": host,
            "run": run,
            "period": "benign" if run.startswith("benign") else "attack",
            "source_file": path.name,
            "record_id": int(_one(r"<EventRecordID>(\d+)<", ev) or -1),
            "event_id": int(_one(r"<EventID[^>]*>(\d+)<", ev) or -1),
            "time": _one(r"SystemTime=['\"]([^'\"]+)['\"]", ev),
            "computer": _one(r"<Computer>([^<]*)<", ev),
            **{f: data.get(f, "") for f in FIELDS},
        })
    return rows


def sysmon_files(root: str | Path) -> list[Path]:
    """All Sysmon exports under ``root`` (os.walk also follows OneDrive-style links)."""
    found = []
    for dirpath, _dirs, files in os.walk(root, followlinks=True):
        found += [Path(dirpath) / f for f in files if _FILE_RE.search(f)]
    return sorted(found)


def load_sysmon(files: Iterable[str | Path]) -> tuple[pd.DataFrame, int]:
    """All events of the given files, de-duplicated on (host, record_id, time).

    Returns the events, sorted by time, and how many duplicate rows were dropped.
    The first file (in sorted order) that holds an event is kept as its ``source_file``.
    """
    df = pd.DataFrame([r for f in files for r in parse_sysmon_file(f)])
    if df.empty:
        raise ValueError("no Sysmon events found")
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    for c in ("ProcessId", "ParentProcessId"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    before = len(df)
    df = df.drop_duplicates(["host", "record_id", "time"], keep="first")
    df = df.sort_values(["time", "host", "record_id"], kind="mergesort").reset_index(drop=True)
    return df, before - len(df)


def _pid(value) -> Optional[int]:
    """Security logs write process ids in hex ('0x9bc'); Sysmon in decimal."""
    if isinstance(value, str) and value.strip():
        v = value.strip()
        try:
            return int(v, 16) if v.lower().startswith("0x") else int(v)
        except ValueError:
            return None
    return None


_DEVICE_RE = re.compile(r"^\\device\\harddiskvolume\d+\\", re.I)


def _image(value) -> str:
    """Lower-case Windows path; '\\device\\harddiskvolume2\\x' (network events) -> 'c:\\x'."""
    if not isinstance(value, str):
        return ""
    return _DEVICE_RE.sub("c:\\\\", value.strip()).lower()


def groundtruth_keys(data: dict) -> list[tuple[int, str]]:
    """The (process id, program) pairs a labelled Security event is about.

    4688 (process created): the new process (``NewProcessId``, ``NewProcessName``); its
    ``ProcessId`` is the creator, whose name Windows 7 does not record, so it is not used.
    4663 (file access): ``ProcessId``, ``ProcessName``. 5156 (network): ``ProcessID``
    (decimal), ``Application`` (a device path).
    """
    keys = []
    for pid_field, name_field in (("NewProcessId", "NewProcessName"),
                                  ("ProcessId", "ProcessName"),
                                  ("ProcessID", "Application")):
        pid, name = _pid(data.get(pid_field)), _image(data.get(name_field))
        if pid is not None and name:
            keys.append((pid, name))
    return keys


def load_groundtruth(path: str | Path) -> pd.DataFrame:
    """The labelled Security events (output of scripts/extract_atlas_labels.py),
    with ``keys``: the (process id, program) pairs each event is about."""
    gt = pd.read_csv(path)
    gt["time"] = pd.to_datetime(gt["time_utc"], utc=True, format="ISO8601")
    gt["keys"] = gt["data_json"].map(lambda j: groundtruth_keys(json.loads(j)))
    return gt


def label_items(items: pd.DataFrame, gt: pd.DataFrame,
                margin: pd.Timedelta = LABEL_MARGIN) -> pd.DataFrame:
    """Add ``label`` (1 attack, 0 benign) and ``attack_run`` (e.g. 'm1', '' if benign).

    An item is an attack if (host, ProcessId, Image) matches a labelled event of an attack
    run and its time lies within that run's labelled span ± ``margin``.
    """
    out = items.copy()
    out["label"] = 0
    out["attack_run"] = ""
    img = out["Image"].map(_image)
    for (host, run), g in gt.groupby(["host", "attack"]):
        keys = {k for ks in g["keys"] for k in ks}
        if not keys:
            continue
        lo, hi = g["time"].min() - margin, g["time"].max() + margin
        in_run = (out["host"] == host) & (out["time"] >= lo) & (out["time"] <= hi)
        pairs = zip(out.loc[in_run, "ProcessId"], img[in_run])
        hit = [pd.notna(p) and (int(p), i) in keys for p, i in pairs]
        idx = out.index[in_run][hit]
        out.loc[idx, "label"] = 1
        out.loc[idx, "attack_run"] = run
    return out


def time_split(times: pd.Series, train_end: pd.Timestamp = TRAIN_END,
               val_end: pd.Timestamp = VAL_END) -> pd.Series:
    """'train' before ``train_end``, 'val' before ``val_end``, otherwise 'test'."""
    split = pd.Series("test", index=times.index)
    split[times < val_end] = "val"
    split[times < train_end] = "train"
    return split


def build_items(sysmon_root: str | Path, groundtruth_csv: str | Path) -> tuple[pd.DataFrame, dict]:
    """Triage items: Sysmon process starts, de-duplicated, labelled and split.

    Returns the items and a dict of counts for the notebook's sanity checks.
    """
    events, n_dup = load_sysmon(sysmon_files(sysmon_root))
    starts = events[events["event_id"] == 1].copy()
    # record ids repeat across snapshot runs, so the id also carries the time (ms)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    ms = ((starts["time"] - epoch) // pd.Timedelta("1ms")).astype("int64").astype(str)
    starts["item_id"] = starts["host"] + "-" + starts["record_id"].astype(str) + "-" + ms
    assert starts["item_id"].is_unique
    gt = load_groundtruth(groundtruth_csv)
    items = label_items(starts, gt)
    items["split"] = time_split(items["time"])
    info = {
        "events": len(events) + n_dup,
        "duplicates_dropped": n_dup,
        "unique_events": len(events),
        "event_ids": events["event_id"].value_counts().to_dict(),
        "process_starts": len(items),
        "groundtruth_events": len(gt),
    }
    return items.reset_index(drop=True), info
