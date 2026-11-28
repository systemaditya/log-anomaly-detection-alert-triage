"""Write a small, made-up data folder with the same layout as the Drive folder, so the
dashboard can be tried without Drive access (and tested in CI).

Every number and log line it writes is SYNTHETIC: random, made up here, and not a project
result. The dashboard shows a banner whenever it reads a folder written by this script.

    python dashboard/make_demo_data.py demo_data
    streamlit run dashboard/app.py -- --data-dir demo_data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logtriage.dashboard import DEMO_MARKER, DataDir, load_triage, operating_points  # noqa: E402

BENIGN = [("C:\\Windows\\System32\\svchost.exe", "C:\\Windows\\System32\\services.exe", "svchost.exe -k netsvcs"),
          ("C:\\Windows\\System32\\SearchProtocolHost.exe", "C:\\Windows\\System32\\SearchIndexer.exe",
           "SearchProtocolHost.exe Global\\UsGthrFltPipeMssGthrPipe1"),
          ("C:\\Program Files\\Mozilla Firefox\\firefox.exe", "C:\\Windows\\explorer.exe", "firefox.exe"),
          ("C:\\Windows\\System32\\taskhost.exe", "C:\\Windows\\System32\\services.exe", "taskhost.exe"),
          ("C:\\Windows\\System32\\conhost.exe", "C:\\Windows\\System32\\csrss.exe", "conhost.exe 0x4")]
ATTACK = [("C:\\Users\\demo\\Downloads\\payload.exe", "C:\\Program Files\\Mozilla Firefox\\firefox.exe",
           "payload.exe"),
          ("C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "C:\\Windows\\System32\\cmd.exe",
           "powershell.exe -nop -w hidden -enc SQBFAFgA"),
          ("C:\\Windows\\System32\\cmd.exe", "C:\\Users\\demo\\Downloads\\payload.exe", "cmd.exe /c whoami")]


def _items(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    spans = {"train": ("2022-07-15 13:00", "2022-07-19 15:29", 3000, 12),
             "val": ("2022-07-19 15:30", "2022-07-19 20:41", 400, 20),
             "test": ("2022-07-19 22:30", "2022-07-20 01:05", 400, 20)}
    for split, (a, b, n, n_att) in spans.items():
        times = np.sort(rng.uniform(pd.Timestamp(a, tz="UTC").value, pd.Timestamp(b, tz="UTC").value, n))
        attack_rows = set(rng.choice(n, n_att, replace=False))
        for i, t in enumerate(times):
            att = i in attack_rows
            # a third of the attacks look like routine programs, as some ATLASv2 attacks do
            pool = ATTACK if att and rng.random() > 1 / 3 else BENIGN
            img, par, cmd = pool[rng.integers(len(pool))]
            rows.append({"item_id": f"demo-{split}-{i}", "host": "h1", "time": pd.Timestamp(int(t), tz="UTC"),
                         "Image": img, "CommandLine": cmd, "ParentImage": par, "ParentCommandLine": "",
                         "User": "DEMO\\user", "IntegrityLevel": "Medium", "CurrentDirectory": "C:\\",
                         "split": split, "label": int(att)})
    return pd.DataFrame(rows)


def _answers(items: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for r in items[items["split"].isin(["val", "test"])].itertuples():
        looks_bad = any(r.Image == a[0] for a in ATTACK)
        sev = int(np.clip(rng.normal(70 if looks_bad else 15, 25), 0, 100))
        prog = r.Image.split("\\")[-1]
        rows.append({"item_id": r.item_id, "split": r.split, "label": r.label, "label_original": r.label,
                     "answer": "", "first_answer": "", "retried": bool(rng.random() < 0.01),
                     "valid": True, "severity": sev,
                     "explanation": f"SYNTHETIC demo explanation: {prog} started by {r.ParentImage.split(chr(92))[-1]}.",
                     "evidence": json.dumps([prog]), "technique": "T1059.001" if "powershell" in prog else None,
                     "hallucinated": bool(rng.random() < 0.02)})
    return pd.DataFrame(rows)


def _detection(root: Path, rng: np.random.Generator) -> None:
    rows = []
    for dataset, parser, model, f1 in [("HDFS_v1", "Drain", "DeepLog", 0.6), ("HDFS_v1", "Drain", "LogRobust", 0.5),
                                       ("HDFS_v1", "none", "Transformer", 0.9), ("BGL", "Drain", "LogRobust", 0.9)]:
        for seed in range(3):
            for test_set in ("dedup", "full"):
                v = float(np.clip(f1 + rng.normal(0, 0.03), 0, 1))
                rows.append({"run_at": "2026-01-01T00:00:00+00:00", "dataset": dataset, "parser": parser,
                             "model": model, "seed": seed, "test_set": test_set, "tuned_on": "val_full_floor",
                             "params": "SYNTHETIC", "precision": v, "recall": v, "f1": v, "auprc": v,
                             "false_alarms_per_1k": float(rng.uniform(1, 50))})
    pd.DataFrame(rows).to_csv(root / "results" / "results.csv", index=False)

    n = 300
    label = rng.random(n) < 0.2
    ids = np.array([f"blk_{1000 + i}" for i in range(n)])
    scores = np.stack([np.clip(label * 0.6 + rng.normal(0.2, 0.2, n), 0, 1) for _ in range(3)])
    (root / "results" / "predictions").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "results" / "predictions" / "hdfs_none_transformer.npz", block_id=ids, label=label,
                        duplicate=rng.random(n) < 0.3, seeds=np.arange(3), flags=scores >= 0.5, scores=scores,
                        settings=np.array(["threshold=0.5"] * 3))

    lines, sessions, line_id = [], [], 1
    for b in ids:
        start = line_id
        for k in range(5):
            lines.append({"line_id": line_id, "timestamp": pd.Timestamp("2008-11-09 20:35"), "pid": 1,
                          "level": "INFO", "component": "dfs.DataNode",
                          "content": f"SYNTHETIC line {k} for block {b}", "block_ids": [b]})
            line_id += 1
        sessions.append({"block_id": b, "line_ids": list(range(start, line_id))})
    pd.DataFrame(lines).to_parquet(root / "data" / "processed" / "hdfs_lines.parquet", index=False)
    pd.DataFrame(sessions).to_parquet(root / "data" / "processed" / "hdfs_sessions.parquet", index=False)


def make_demo(root, seed: int = 0) -> Path:
    root = Path(root)
    rng = np.random.default_rng(seed)
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / DEMO_MARKER).write_text("Everything in this folder is synthetic demo data, not a project result.\n")

    items = _items(rng)
    items.to_parquet(root / "data" / "processed" / "atlasv2_items.parquet", index=False)
    attacks = items.loc[items["label"] == 1, "item_id"]
    pd.DataFrame({"item_id": attacks, "clear_attack_step": rng.choice(["yes", "no", "unsure"], len(attacks),
                                                                     p=[0.6, 0.2, 0.2])}).to_csv(
        root / "results" / "atlasv2_attack_label_check.csv", index=False)
    _answers(items, rng).to_parquet(root / "results" / "atlasv2_triage_answers.parquet", index=False)

    frames, thresholds = load_triage(DataDir.at(root))
    res = operating_points(frames["test"], thresholds).rename(columns={"val_cutoff": "threshold"})
    res.drop(columns=["meets_goal", "attacks", "items"]).to_csv(root / "results" / "atlasv2_triage_results.csv",
                                                                 index=False)
    _detection(root, rng)
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="demo_data")
    print("synthetic demo data written to", make_demo(ap.parse_args().out))
