from datetime import datetime

import pandas as pd
import pytest

from logtriage.data.bgl import fixed_windows, log_to_parquet, parse_line
from logtriage.splits import chronological_split, mark_duplicates, split_summary

# Lines in the BGL format. The first is the first line of BGL.log; line 4 is out of time
# order on purpose; line 6 is malformed; line 7 has an empty message.
SAMPLE_LOG = """\
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.527847 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt
- 1117838571 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.51.131467 R02-M1-N0-C:J12-U11 RAS KERNEL INFO generating core.2275
APPREAD 1118536400 2005.06.11 R04-M1-N4-I:J18-U11 2005-06-11-17.33.20.432192 R04-M1-N4-I:J18-U11 RAS APP FATAL ciod: failed to read message prefix on control stream
this line is malformed and should be skipped
- 1118536500 2005.06.11 R04-M1-N4-I:J18-U11 2005-06-11-17.35.00.000001 R04-M1-N4-I:J18-U11 RAS KERNEL INFO
- 1118536600 2005.06.11 R04-M1-N4-I:J18-U11 2005-06-11-17.36.40.000000 R04-M1-N4-I:J18-U11 RAS KERNEL INFO instruction cache parity error corrected
"""


def test_parse_line_fields_and_labels():
    normal = parse_line(SAMPLE_LOG.splitlines()[0])
    assert normal["timestamp"] == datetime(2005, 6, 3, 15, 42, 50, 363779)
    assert (normal["node"], normal["component"], normal["level"]) == ("R02-M1-N0-C:J12-U11", "KERNEL", "INFO")
    assert normal["content"] == "instruction cache parity error corrected"
    assert normal["alert"] is None
    alert = parse_line(SAMPLE_LOG.splitlines()[2])
    assert alert["alert"] == "KERNDTLB" and alert["level"] == "FATAL"
    assert alert["content"] == "data TLB error interrupt"


def test_parse_line_handles_empty_messages_and_rejects_malformed():
    assert parse_line(SAMPLE_LOG.splitlines()[6])["content"] == ""
    assert parse_line("this line is malformed") is None


@pytest.fixture
def lines(tmp_path):
    log = tmp_path / "BGL.log"
    log.write_text(SAMPLE_LOG)
    out = tmp_path / "lines.parquet"
    n = log_to_parquet(log, out, chunk_size=3)  # small chunks exercise the chunked writer
    return n, pd.read_parquet(out)


def test_log_to_parquet_keeps_original_line_numbers(lines):
    n, df = lines
    assert n == 7
    assert df["line_id"].tolist() == [1, 2, 3, 4, 5, 7, 8]
    assert df["alert"].isna().tolist() == [True, True, False, True, False, True, True]


def test_fixed_windows_follow_time_order(lines):
    _, df = lines
    w = fixed_windows(df, size=3)
    # time order: 1, 2, 4 (June 3), then 3, 5, 7, 8 (June 11)
    assert w["line_ids"].tolist() == [[1, 2, 4], [3, 5, 7], [8]]
    assert w["n_lines"].tolist() == [3, 3, 1]
    assert w["n_alert_lines"].tolist() == [0, 2, 0]
    assert w["label"].tolist() == [0, 1, 0]
    assert w["window_id"].tolist() == [0, 1, 2]
    assert (w["start_time"] <= w["end_time"]).all() and w["start_time"].is_monotonic_increasing


def test_fixed_windows_split_and_dedup_like_hdfs_sessions(lines):
    _, df = lines
    w = chronological_split(fixed_windows(df, size=1), train_frac=0.5, val_frac=0.25)
    assert w["split"].tolist() == ["train"] * 3 + ["val"] * 2 + ["test"] * 2
    w["seq"] = [[1], [1], [2], [1], [3], [3], [4]]
    d = mark_duplicates(w, key="seq")
    assert d["duplicate"].tolist() == [False, False, False, True, False, True, False]
    assert split_summary(d).loc["test", "sessions_dedup"] == 1


def test_fixed_windows_rejects_bad_size():
    with pytest.raises(ValueError):
        fixed_windows(pd.DataFrame({"line_id": [], "timestamp": [], "alert": []}), size=0)
