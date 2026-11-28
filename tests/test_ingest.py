import json

import pandas as pd
import pytest

from logtriage.ingest import (ChatEndpoint, ElasticSource, SplunkSource, detect_flavour, from_event_xml, from_records,
                              live_rankings, rank, read_file, score_live, wazuh_source)

XML = """<Events><Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System>
<Provider Name='Microsoft-Windows-Sysmon'/><EventID>1</EventID>
<TimeCreated SystemTime='2026-11-15T10:00:00.123Z'/><EventRecordID>42</EventRecordID>
<Computer>WS01.lab</Computer></System><EventData>
<Data Name='Image'>C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe</Data>
<Data Name='CommandLine'>powershell.exe -nop -w hidden -enc SQBFAFgA &amp; calc</Data>
<Data Name='ParentImage'>C:\\Program Files\\Microsoft Office\\WINWORD.EXE</Data>
<Data Name='User'>LAB\\alice</Data><Data Name='ProcessId'>4242</Data></EventData></Event>
<Event><System><EventID>5</EventID><Computer>WS01.lab</Computer></System><EventData>
<Data Name='Image'>C:\\x.exe</Data></EventData></Event></Events>"""

ECS = {"@timestamp": "2026-11-15T10:01:00Z", "host": {"name": "ws02"}, "event": {"code": "1"},
       "winlog": {"event_id": 1, "record_id": 7},
       "process": {"executable": "C:\\Windows\\System32\\cmd.exe", "command_line": "cmd.exe /c whoami", "pid": 10,
                   "parent": {"executable": "C:\\Windows\\explorer.exe"}},
       "user": {"name": "bob", "domain": "LAB"}}
WAZUH = {"timestamp": "2026-11-15T10:02:00.000+0000", "agent": {"name": "ws03"},
         "data": {"win": {"system": {"eventID": "1", "eventRecordID": "9",
                                     "providerName": "Microsoft-Windows-Sysmon"},
                          "eventdata": {"image": "C:\\Users\\carol\\AppData\\Local\\Temp\\x.exe",
                                        "commandLine": "x.exe", "parentImage": "C:\\Windows\\explorer.exe",
                                        "user": "LAB\\carol", "processId": "77"}}}}
SPLUNK = {"_time": "2026-11-15T10:03:00.000+00:00", "host": "ws04", "EventCode": "1",
          "Image": "C:\\Windows\\System32\\rundll32.exe", "CommandLine": "rundll32.exe x.dll,Run",
          "ParentImage": "C:\\Windows\\System32\\cmd.exe", "User": "LAB\\dave", "ProcessId": "88"}


def test_event_xml_keeps_process_starts_only():
    rows = from_event_xml(XML)
    assert len(rows) == 1
    r = rows[0]
    assert r["host"] == "WS01.lab" and r["User"] == "LAB\\alice" and r["ProcessId"] == "4242"
    assert r["CommandLine"].endswith("& calc") and r["time"] == pd.Timestamp("2026-11-15T10:00:00.123Z")


def test_flavours():
    assert [detect_flavour(x) for x in (ECS, WAZUH, SPLUNK)] == ["elastic", "wazuh", "flat"]
    e, w, s = (from_records([x])[0] for x in (ECS, WAZUH, SPLUNK))
    assert (e["Image"], e["CommandLine"], e["ParentImage"], e["User"]) == (
        "C:\\Windows\\System32\\cmd.exe", "cmd.exe /c whoami", "C:\\Windows\\explorer.exe", "LAB\\bob")
    assert w["host"] == "ws03" and w["Image"].endswith("x.exe") and w["User"] == "LAB\\carol"
    assert s["Image"].endswith("rundll32.exe") and s["source"] == "flat"


def test_wrappers_and_other_event_ids_skipped():
    hit = {"_source": ECS}
    other = {**SPLUNK, "EventCode": "3"}
    rows = from_records([hit, {"result": SPLUNK}, other, {"message": "no image"}])
    assert [r["host"] for r in rows] == ["ws02", "ws04"]


def test_read_file_formats():
    assert len(read_file("x.xml", XML.encode("utf-16"))) == 1
    nd = "\n".join(json.dumps(x) for x in (ECS, WAZUH, SPLUNK)).encode()
    assert len(read_file("a.ndjson", nd)) == 3
    es = json.dumps({"hits": {"hits": [{"_source": ECS}]}}).encode()
    assert len(read_file("a.json", es)) == 1
    csv = pd.DataFrame([SPLUNK]).to_csv(index=False).encode()
    f = read_file("a.csv", csv)
    assert len(f) == 1 and f.loc[0, "User"] == "LAB\\dave"
    assert len(read_file("a.ndjson", nd + b"\n" + json.dumps(ECS).encode())) == 3   # duplicates dropped


class _Resp:
    def __init__(self, payload=None, text=""):
        self.payload, self.text = payload, text

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class _Session:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def post(self, url, **kw):
        self.calls.append((url, kw))
        return self.resp


def test_elastic_and_wazuh_sources():
    s = _Session(_Resp({"hits": {"hits": [{"_source": ECS}]}}))
    items = ElasticSource("https://es:9200/", api_key="k", session=s).fetch(minutes=15, size=5)
    url, kw = s.calls[0]
    assert url == "https://es:9200/winlogbeat-*,logs-windows.sysmon_operational-*/_search"
    assert kw["headers"]["Authorization"] == "ApiKey k" and kw["json"]["size"] == 5
    assert {"range": {"@timestamp": {"gte": "now-15m"}}} in kw["json"]["query"]["bool"]["filter"]
    assert len(items) == 1
    s = _Session(_Resp({"hits": {"hits": [{"_source": WAZUH}]}}))
    items = wazuh_source("https://wz:9200", auth=("u", "p"), session=s).fetch()
    assert s.calls[0][0].endswith("/wazuh-alerts-*/_search") and s.calls[0][1]["auth"] == ("u", "p")
    assert items.loc[0, "host"] == "ws03"


def test_splunk_source():
    body = "\n".join(json.dumps(x) for x in ({"preview": False, "result": SPLUNK}, {"lastrow": True}))
    s = _Session(_Resp(text=body))
    items = SplunkSource("https://sp:8089", token="t", session=s).fetch(minutes=30, size=50)
    url, kw = s.calls[0]
    assert url == "https://sp:8089/services/search/v2/jobs/export"
    assert kw["data"]["earliest_time"] == "-30m" and kw["data"]["search"].endswith("| head 50")
    assert kw["headers"]["Authorization"] == "Bearer t" and len(items) == 1


def test_score_live_with_llm():
    items = read_file("x.ndjson", "\n".join(json.dumps(x) for x in (ECS, WAZUH, SPLUNK)).encode())
    answers = iter(["not json", json.dumps({"item_id": "?", "severity": 80, "explanation": "e",
                                            "evidence": ["cmd.exe /c whoami"], "technique": "T1033"})]
                   + [json.dumps({"severity": 10, "explanation": "x", "evidence": ["made up"]})] * 2)
    s = score_live(items, chat=lambda messages: next(answers))
    assert live_rankings(s) == ["llm", "severity_rule"]
    assert s["retried"].tolist() == [True, False, False]
    assert s["hallucinated"].tolist() == [True, True, True]   # wrong item id; quotes not in the item
    q = rank(s, "llm")
    assert q.loc[0, "severity"] == 80 and q["position"].tolist() == [1, 2, 3]
    # no LLM, no detector: the rule alone
    assert live_rankings(score_live(items)) == ["severity_rule"]


def test_chat_endpoint_request():
    s = _Session(_Resp({"choices": [{"message": {"content": "{}"}}]}))
    out = ChatEndpoint("http://localhost:8000/v1/", "qwen", api_key="k", session=s)([{"role": "user", "content": "x"}])
    url, kw = s.calls[0]
    assert out == "{}" and url == "http://localhost:8000/v1/chat/completions"
    assert kw["json"]["temperature"] == 0 and kw["headers"]["Authorization"] == "Bearer k"


def test_detector_scores(tmp_path):
    pytest.importorskip("sklearn")
    from logtriage.triage import fit_detector

    train = pd.DataFrame({"Image": ["a.exe", "evil.exe"] * 5, "ParentImage": "p.exe", "CommandLine": "x",
                          "label": [0, 1] * 5})
    items = read_file("x.ndjson", json.dumps(SPLUNK).encode())
    s = score_live(items, detector=fit_detector(train))
    assert live_rankings(s) == ["detector", "severity_rule"] and 0 <= s.loc[0, "detector"] <= 1
