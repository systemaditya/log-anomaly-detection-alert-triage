import json
import zipfile

import pandas as pd

from logtriage.data.atlasv2 import (TRAIN_END, VAL_END, build_items, extract_zip, groundtruth_keys,
                                    load_sysmon, sysmon_files, time_split)


def ev(rid, t, pid, image, eid=1, ppid=4, parent=r"C:\Windows\explorer.exe", cmd="x"):
    return (f"<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System>"
            f"<Provider Name='Microsoft-Windows-Sysmon'/><EventID>{eid}</EventID>"
            f"<TimeCreated SystemTime='{t}'/><EventRecordID>{rid}</EventRecordID>"
            f"<Computer>WIN-32-H1</Computer></System><EventData><Data Name='RuleName'>-</Data>"
            f"<Data Name='ProcessId'>{pid}</Data><Data Name='Image'>{image}</Data>"
            f"<Data Name='CommandLine'>{cmd}</Data><Data Name='ParentProcessId'>{ppid}</Data>"
            f"<Data Name='ParentImage'>{parent}</Data><Data Name='User'>WIN\\aalsahee</Data>"
            f"</EventData></Event>")


def write(path, events, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<?xml version='1.0' encoding='utf-8'?>\n<Events>" + "".join(events) + "</Events>",
                    encoding=encoding)


PAYLOAD = r"C:\Users\aalsahee\payload.exe"
SVCHOST = r"C:\Windows\System32\svchost.exe"


def make_dataset(root):
    day1 = [ev(1, "2022-07-15T13:07:23.2Z", 500, SVCHOST)]
    day2 = day1 + [ev(2, "2022-07-16T10:00:00.0Z", 2492, SVCHOST)]       # same pid as payload later
    write(root / "data/benign/h1/sysmon/sysmon-h1-benign-1.xml", day1)
    write(root / "data/benign/h1/sysmon/sysmon-h1-benign-2.xml", day2, encoding="utf-16")  # cumulative
    write(root / "data/attack/h1/sysmon/sysmon-h1-m1.xml", [
        ev(3, "2022-07-19T17:20:00.0Z", 2492, SVCHOST),                    # pid reuse: same pid, other program
        ev(4, "2022-07-19T17:24:00.0Z", 2492, PAYLOAD, cmd="payload.exe &amp; whoami"),
        ev(5, "2022-07-19T17:24:01.0Z", 2492, PAYLOAD, eid=5),             # process end: not an item
        ev(6, "2022-07-19T17:40:00.0Z", 2492, PAYLOAD),                    # outside span + 5 min
        ev(7, "2022-07-19T22:00:00.0Z", 900, r"C:\Windows\System32\cmd.exe"),
    ])
    write(root / "data/attack/h1/sysmon/sysmon-h1-m2.xml", [
        ev(4, "2022-07-19T17:27:00.0Z", 900, r"C:\Windows\System32\cmd.exe", ppid=2492, parent=PAYLOAD),
        ev(1, "2022-07-15T13:07:23.2Z", 500, SVCHOST),                     # snapshot history: a true duplicate
    ])
    write(root / "data/attack/h2/sysmon/sysmon-h2-m1.xml", [
        ev(4, "2022-07-19T17:24:00.0Z", 2492, PAYLOAD)])                   # same record id, other host
    gt = [  # 4663: acting process; 4688: creator 0x4 must not be paired with the child's name
        ("2022-07-19T17:23:01.2363202Z", 4663, {"ProcessId": "0x9bc", "ProcessName": PAYLOAD}),
        ("2022-07-19T17:28:27.2161288Z", 4688, {"ProcessId": "0x9bc", "NewProcessId": "0x384",
                                                 "NewProcessName": r"C:\Windows\System32\cmd.exe"}),
        ("2022-07-19T17:28:00Z", 4624, {}),
    ]
    pd.DataFrame([{"host": "h1", "attack": "m1", "time_utc": t, "event_id": e, "data_json": json.dumps(d)}
                  for t, e, d in gt    ]).to_csv(root / "gt.csv", index=False)


def test_build_items(tmp_path):
    make_dataset(tmp_path)
    items, info = build_items(tmp_path / "data", tmp_path / "gt.csv")
    by_id = items.set_index("item_id")

    rec = lambda host, rid, t: by_id.loc[f"{host}-{rid}-{int(pd.Timestamp(t).value // 1_000_000)}"]
    assert info["duplicates_dropped"] == 2            # record 1: second benign file and snapshot history
    assert info["event_ids"] == {1: 8, 5: 1}
    assert len(items) == 8 and items["item_id"].is_unique   # process ends are not items
    payload = rec("h1", 4, "2022-07-19T17:24:00Z")
    assert payload.label == 1 and payload.attack_run == "m1"
    reused = rec("h1", 4, "2022-07-19T17:27:00Z")     # same record id, other snapshot run: kept
    assert reused.label == 1                          # cmd.exe = the 4688 event's new process
    assert rec("h1", 3, "2022-07-19T17:20:00Z").label == 0   # same pid, different program
    assert rec("h1", 2, "2022-07-16T10:00:00Z").label == 0   # same pid, benign day
    assert rec("h1", 6, "2022-07-19T17:40:00Z").label == 0   # outside the labelled span + 5 min
    assert rec("h2", 4, "2022-07-19T17:24:00Z").label == 0   # labels are per host
    assert payload.CommandLine == "payload.exe & whoami"     # XML escapes undone
    assert rec("h1", 1, "2022-07-15T13:07:23.2Z").split == "train"
    assert payload.split == "val" and rec("h1", 7, "2022-07-19T22:00:00Z").split == "test"
    assert items["time"].is_monotonic_increasing


def test_groundtruth_keys_never_mix_creator_and_child():
    assert groundtruth_keys({"ProcessId": "0x4", "NewProcessId": "0x9bc",
                             "NewProcessName": r"C:\Users\a\payload.exe"}) == [(2492, r"c:\users\a\payload.exe")]
    assert groundtruth_keys({"ProcessId": "0x9bc", "ProcessName": r"C:\X.exe"}) == [(2492, r"c:\x.exe")]
    assert groundtruth_keys({"ProcessID": "2492",
                             "Application": r"\device\harddiskvolume2\users\a\payload.exe"}) == [(2492, r"c:\users\a\payload.exe")]
    assert groundtruth_keys({}) == []


def test_time_split_boundaries():
    t = pd.Series([TRAIN_END - pd.Timedelta("1us"), TRAIN_END, VAL_END - pd.Timedelta("1us"), VAL_END])
    assert time_split(t).tolist() == ["train", "val", "val", "test"]


def test_extract_windows_zip(tmp_path):
    z = tmp_path / "w.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("data\\attack\\h1\\sysmon\\sysmon-h1-m1.xml",
                   "<Events>" + ev(1, "2022-07-19T17:24:00Z", 1, PAYLOAD) + "</Events>")
    out = extract_zip(z, tmp_path / "out")
    files = sysmon_files(out)
    assert [p.name for p in files] == ["sysmon-h1-m1.xml"]
    events, dropped = load_sysmon(files)
    assert len(events) == 1 and dropped == 0
