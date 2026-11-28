"""Extract the ATLASv2 ground-truth events from the Windows Security logs.

ATLASv2 labels attacks with lists of EventRecordIDs (data/attack/h*/msft-security/
groundtruth/h1_m1, ...), pointing into the large Security-log XML files. This script
reads those files once, keeps only the labelled events, and writes a small CSV
(atlasv2_groundtruth_events.csv) that can be uploaded instead of the 4.3 GB of logs.

Run it from the folder that contains `data` (the atlasv2\\atlasv2 folder):
    python extract_atlas_labels.py
Uses only the Python standard library.
"""

import csv
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
OUT = ROOT / "atlasv2_groundtruth_events.csv"
CHUNK = 16 * 1024 * 1024  # characters read at a time

RECORD_RE = re.compile(r"<EventRecordID>(\d+)</EventRecordID>")
EVENTID_RE = re.compile(r"<EventID[^>]*>(\d+)</EventID>")
TIME_RE = re.compile(r"<TimeCreated SystemTime=['\"]([^'\"]+)['\"]")
COMPUTER_RE = re.compile(r"<Computer>([^<]*)</Computer>")
DATA_RE = re.compile(r"<Data Name=['\"]([^'\"]+)['\"]\s*(?:/>|>(.*?)</Data>)", re.S)


def open_text(path):
    """Open an XML log whatever its encoding (UTF-16 exports are common on Windows)."""
    with open(path, "rb") as f:
        head = f.read(4)
    enc = "utf-16" if head[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return open(path, encoding=enc, errors="replace")


def iter_events(path):
    """Yield the text of each <Event>...</Event> in a (possibly huge, one-line) file."""
    buf = ""
    with open_text(path) as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            buf += chunk
            parts = buf.split("</Event>")
            buf = parts.pop()  # incomplete tail, keep for the next chunk
            for p in parts:
                yield p
    if "<EventRecordID>" in buf:
        yield buf


def security_files(host_dir, attack):
    """Security-log files of one host that belong to one attack (e.g. 'm1', not 'm10')."""
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(attack)}(?![a-z0-9])", re.I)
    folder = host_dir / "msft-security"
    return sorted(folder / n for n in os.listdir(folder)
                  if pattern.search(n) and os.path.isfile(folder / n))


def find_groundtruth(attack_dir):
    """All files inside any 'groundtruth' folder. os.walk with followlinks=True also
    works when OneDrive marks folders as reparse points, where Path.glob can fail."""
    found = []
    for dirpath, _dirs, files in os.walk(attack_dir, followlinks=True):
        if Path(dirpath).name.lower() == "groundtruth":
            found += [Path(dirpath) / f for f in files]
    return sorted(found)


def main():
    attack_dir = ROOT / "data" / "attack"
    gt_files = find_groundtruth(attack_dir)
    if not gt_files:
        print(f"No ground-truth files found under {attack_dir}. What Python can see there:")
        for dirpath, dirs, files in os.walk(attack_dir, followlinks=True):
            depth = Path(dirpath).relative_to(attack_dir).parts
            if len(depth) <= 3:
                print(f"  {dirpath}  dirs={dirs[:8]} files={files[:5]}")
        sys.exit(1)

    rows, summary = [], []
    for gt in gt_files:
        host, attack = gt.name.split("_", 1)  # 'h1_m1' -> ('h1', 'm1')
        wanted = {int(x) for x in gt.read_text().split() if x.strip().isdigit()}
        host_dir = gt.parent.parent.parent
        files = security_files(host_dir, attack)
        found = set()
        for path in files:
            for ev in iter_events(path):
                m = RECORD_RE.search(ev)
                if not m or int(m.group(1)) not in wanted:
                    continue
                rid = int(m.group(1))
                found.add(rid)
                data = {k: (v or "").strip() for k, v in DATA_RE.findall(ev)}
                rows.append({
                    "host": host, "attack": attack, "record_id": rid,
                    "event_id": (EVENTID_RE.search(ev) or [None, ""])[1],
                    "time_utc": (TIME_RE.search(ev) or [None, ""])[1],
                    "computer": (COMPUTER_RE.search(ev) or [None, ""])[1],
                    # the process the event is about: the new process of a 4688, else the actor
                    "process_id": data.get("NewProcessId") or data.get("ProcessId") or data.get("ProcessID", ""),
                    "process_name": (data.get("NewProcessName") if data.get("NewProcessId")
                                     else data.get("ProcessName") or data.get("Application", "")),
                    "source_file": path.name,
                    "data_json": json.dumps(data, ensure_ascii=False),
                })
        summary.append((host, attack, len(wanted), len(found), [p.name for p in files]))
        print(f"{host}_{attack}: {len(found)}/{len(wanted)} labelled events found "
              f"in {[p.name for p in files]}", flush=True)

    fields = ["host", "attack", "record_id", "event_id", "time_utc", "computer",
              "process_id", "process_name", "source_file", "data_json"]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {OUT}")
    print("\nProcesses in the labelled events (count, name):")
    counts = {}
    for r in rows:
        counts[r["process_name"]] = counts.get(r["process_name"], 0) + 1
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1])[:25]:
        print(f"  {n:5d}  {name}")
    missing = [(h, a, w - f) for h, a, w, f, _ in summary if f < w]
    if missing:
        print("\nWARNING: some labelled record IDs were not found:", missing)


if __name__ == "__main__":
    main()
