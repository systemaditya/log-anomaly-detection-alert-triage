from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from logtriage.data.hdfs import build_sessions, load_event_traces, load_labels, log_to_parquet, parse_line
from logtriage.splits import chronological_split, mark_duplicates, split_summary

# Lines in the HDFS_v1 format; block IDs shortened for readability.
SAMPLE_LOG = """\
081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-111 src: /10.0.0.1:54106 dest: /10.0.0.1:50010
081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/job/part-0. blk_-111
081109 203519 145 INFO dfs.DataNode$DataXceiver: Receiving block blk_222 src: /10.0.0.2:39421 dest: /10.0.0.2:50010
this line is malformed and should be skipped
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-111 terminating
081109 204005 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.0.0.3:50010 is added to blk_333 size 67108864
081110 101010 19 INFO dfs.FSDataset: Deleting block blk_222 file /mnt/hadoop/dfs/data/current/subdir1/blk_222
081110 101011 19 INFO dfs.FSNamesystem: BLOCK* ask 10.0.0.4:50010 to delete  blk_222 blk_333
"""

SAMPLE_LABELS = "BlockId,Label\nblk_-111,Normal\nblk_222,Anomaly\nblk_333,Normal\n"


def test_parse_line_fields():
    rec = parse_line(SAMPLE_LOG.splitlines()[0])
    assert rec["timestamp"] == datetime(2008, 11, 9, 20, 35, 18)
    assert rec["pid"] == 143
    assert rec["level"] == "INFO"
    assert rec["component"] == "dfs.DataNode$DataXceiver"
    assert rec["block_ids"] == ["blk_-111"]


def test_parse_line_dedupes_block_ids_and_rejects_malformed():
    assert parse_line(SAMPLE_LOG.splitlines()[6])["block_ids"] == ["blk_222"]
    assert parse_line(SAMPLE_LOG.splitlines()[7])["block_ids"] == ["blk_222", "blk_333"]
    assert parse_line("this line is malformed") is None


@pytest.fixture
def parsed(tmp_path):
    log = tmp_path / "HDFS.txt"
    log.write_text(SAMPLE_LOG)
    labels = tmp_path / "anomaly_label.csv"
    labels.write_text(SAMPLE_LABELS)
    out = tmp_path / "lines.parquet"
    n = log_to_parquet(log, out, chunk_size=3)  # small chunks exercise the chunked writer
    return n, pd.read_parquet(out), load_labels(labels)


def test_log_to_parquet_keeps_original_line_numbers(parsed):
    n, lines, _ = parsed
    assert n == 7
    assert lines["line_id"].tolist() == [1, 2, 3, 5, 6, 7, 8]


def test_build_sessions(parsed):
    _, lines, labels = parsed
    s = build_sessions(lines, labels).set_index("block_id")
    assert s.loc["blk_-111", "line_ids"] == [1, 2, 5]
    assert s.loc["blk_222", "line_ids"] == [3, 7, 8]
    assert s.loc["blk_333", "line_ids"] == [6, 8]
    assert s.loc["blk_222", "label"] == 1
    assert s["label"].sum() == 1
    assert s.loc["blk_-111", "n_lines"] == 3


def test_chronological_split_puts_latest_sessions_in_test(parsed):
    _, lines, labels = parsed
    split = chronological_split(build_sessions(lines, labels), train_frac=0.67, val_frac=0)
    assert split["split"].tolist() == ["train", "train", "test"]
    assert split.loc[split["split"] == "test", "block_id"].tolist() == ["blk_333"]
    summary = split_summary(split)
    assert summary.loc["train", "sessions"] == 2
    assert summary.loc["test", "sessions"] == 1


def _sessions(n, seed=0):
    rng = np.random.default_rng(seed)
    times = pd.to_datetime(rng.integers(0, 10**6, n), unit="s")  # many ties
    return pd.DataFrame({"block_id": [f"blk_{i}" for i in range(n)], "start_time": times})


@pytest.mark.parametrize("n", [10, 37, 1000, 575_061])
def test_val_split_keeps_the_80_20_test_set(n):
    old = chronological_split(_sessions(n), train_frac=0.8, val_frac=0)
    new = chronological_split(_sessions(n))  # default 70/10/20
    assert new.loc[new["split"] == "test", "block_id"].tolist() == old.loc[old["split"] == "test", "block_id"].tolist()
    assert (new["split"] == "train").sum() == int(0.7 * n + 1e-9)


def test_val_split_lies_between_train_and_test():
    s = chronological_split(_sessions(1000))
    assert s["split"].tolist() == ["train"] * 700 + ["val"] * 100 + ["test"] * 200
    t = s.groupby("split")["start_time"].agg(["min", "max"])
    assert t.loc["train", "max"] <= t.loc["val", "min"] and t.loc["val", "max"] <= t.loc["test", "min"]


@pytest.mark.parametrize("kwargs", [{"train_frac": 1.0}, {"train_frac": 0.9, "val_frac": 0.1}, {"val_frac": -0.1}])
def test_chronological_split_rejects_bad_fraction(kwargs):
    with pytest.raises(ValueError):
        chronological_split(pd.DataFrame({"start_time": []}), **kwargs)


def test_mark_duplicates_compares_each_split_with_earlier_ones():
    s = pd.DataFrame({
        "split": ["train", "train", "val", "val", "test", "test", "test", "test"],
        "seq": [[1, 2], [3], [1, 2], [4], [3], [4], [5], [5]],
        "label": [0, 1, 0, 0, 1, 0, 1, 1],
    })
    d = mark_duplicates(s, key="seq")
    # val [1, 2] repeats train; test [3] repeats train, test [4] repeats val;
    # [5] twice within test is not a cross-split duplicate.
    assert d["duplicate"].tolist() == [False, False, True, False, True, True, False, False]
    assert "duplicate" not in s  # input left untouched
    summary = split_summary(d.assign(start_time=pd.Timestamp("2008-11-09")))
    assert summary["sessions_dedup"].tolist() == [2, 1, 2]
    assert summary["anomalies_dedup"].tolist() == [1, 0, 2]
    # a split with nothing left after deduplication counts 0, not NaN
    only_dups = mark_duplicates(s[s["seq"].map(len) < 2].head(2).assign(split=["train", "test"], seq=[[1], [1]]), key="seq")
    assert split_summary(only_dups.assign(start_time=pd.Timestamp("2008-11-09")))["sessions_dedup"].tolist() == [1, 0]


def test_load_event_traces(tmp_path):
    path = tmp_path / "Event_traces.csv"
    path.write_text(
        "BlockId,Label,Type,Features,TimeInterval,Latency\n"
        'blk_-111,Success,,"[E5,E22,E11]","[0.0, 1.0]",3802\n'
        'blk_222,Fail,21,"[E5,E3,E3]","[0.0, 0.0]",12\n'
    )
    t = load_event_traces(path)
    assert t["block_id"].tolist() == ["blk_-111", "blk_222"]
    assert t["gt_events"].tolist() == [[5, 22, 11], [5, 3, 3]]
    assert t["gt_label"].tolist() == [0, 1]
    assert pd.isna(t.loc[0, "anomaly_type"]) and t.loc[1, "anomaly_type"] == 21
