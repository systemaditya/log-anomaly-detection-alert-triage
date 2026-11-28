"""Live Sysmon process starts for the dashboard's live triage page: read them from a file
or pull them from a SIEM, turn each into a triage item (the same fields as an ATLASv2 item),
and score it.

Supported inputs (Sysmon EventID 1, process creation):

- **Event XML**: an Event Viewer export ("Save All Events As" XML), ``wevtutil qe
  Microsoft-Windows-Sysmon/Operational /q:"*[System[EventID=1]]" /f:xml``, or
  ``Get-WinEvent ... | ForEach-Object { $_.ToXml() }``.
- **Elastic** (Winlogbeat or Elastic Agent, ECS fields such as ``process.command_line``),
  as an NDJSON/JSON export or pulled live with :class:`ElasticSource`.
- **Wazuh** alerts (``data.win.eventdata.*``), as ``alerts.json`` lines or pulled from the
  Wazuh indexer, which speaks the Elasticsearch API (:func:`wazuh_source`).
- **Splunk** (Sysmon add-on fields ``Image``, ``CommandLine``, ``ParentImage``, ``User``),
  as a JSON/CSV export or pulled live with :class:`SplunkSource`.
- Any flat JSON or CSV with those Sysmon field names.

Nothing here is part of the evaluated pipeline: live items have no labels, and the ATLASv2
cutoffs and results do not transfer to another network's logs.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from logtriage.triage import (MAX_NEW_TOKENS, conversation, hallucinated, parse_answer, retry_conversation,
                              rule_score)

ITEM_FIELDS = ["item_id", "host", "time", "Image", "CommandLine", "ParentImage", "ParentCommandLine", "User",
               "ProcessId", "source"]

_DATA_RE = re.compile(r"<Data Name=['\"]([^'\"]+)['\"]\s*>(.*?)</Data>", re.S)
_ESC = {"&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'", "&amp;": "&"}


def _unescape(s: str) -> str:
    for k, v in _ESC.items():
        s = s.replace(k, v)
    return s


def _one(pattern: str, text: str) -> str:
    m = re.search(pattern, text, re.S)
    return m.group(1) if m else ""


def _get(record: Mapping, dotted: str):
    """``record["a"]["b"]`` for "a.b", also when the key itself contains dots (flattened JSON)."""
    if dotted in record:
        return record[dotted]
    cur = record
    for part in dotted.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _first(record: Mapping, *paths: str):
    for p in paths:
        v = _get(record, p)
        if v not in (None, "", []):
            return v[0] if isinstance(v, list) and len(v) == 1 else v
    return None


# ------------------------------------------------------------------ formats

def from_event_xml(text: str) -> list[dict]:
    """Process starts (EventID 1) from Windows Event XML."""
    rows = []
    for ev in re.split(r"</Event>", text)[:-1]:
        if _one(r"<EventID[^>]*>(\d+)<", ev) != "1":
            continue
        data = {k: _unescape(v.strip()) for k, v in _DATA_RE.findall(ev)}
        rows.append(_item(host=_one(r"<Computer>([^<]*)<", ev),
                          time=_one(r"SystemTime=['\"]([^'\"]+)['\"]", ev) or data.get("UtcTime"),
                          record=_one(r"<EventRecordID>(\d+)<", ev), data=data, source="event-xml"))
    return rows


# Field paths per SIEM, most specific first. ECS = Elastic Common Schema (Winlogbeat, Elastic
# Agent); winlog.event_data keeps Sysmon's own names when ECS mapping is off.
_PATHS = {
    "elastic": {"event_id": ["winlog.event_id", "event.code"],
                "host": ["host.name", "host.hostname", "winlog.computer_name"],
                "time": ["@timestamp", "winlog.event_data.UtcTime"],
                "record": ["winlog.record_id"],
                "Image": ["process.executable", "winlog.event_data.Image"],
                "CommandLine": ["process.command_line", "winlog.event_data.CommandLine"],
                "ParentImage": ["process.parent.executable", "winlog.event_data.ParentImage"],
                "ParentCommandLine": ["process.parent.command_line", "winlog.event_data.ParentCommandLine"],
                "User": ["winlog.event_data.User", "user.name"],
                "ProcessId": ["process.pid", "winlog.event_data.ProcessId"]},
    "wazuh": {"event_id": ["data.win.system.eventID"],
              "host": ["agent.name", "data.win.system.computer"],
              "time": ["timestamp", "data.win.eventdata.utcTime"],
              "record": ["data.win.system.eventRecordID"],
              "Image": ["data.win.eventdata.image"],
              "CommandLine": ["data.win.eventdata.commandLine"],
              "ParentImage": ["data.win.eventdata.parentImage"],
              "ParentCommandLine": ["data.win.eventdata.parentCommandLine"],
              "User": ["data.win.eventdata.user"],
              "ProcessId": ["data.win.eventdata.processId"]},
    # Splunk Add-on for Sysmon, and any flat record with Sysmon's own field names
    "flat": {"event_id": ["EventCode", "EventID", "event_id", "Id"],
             "host": ["host", "Computer", "ComputerName", "MachineName"],
             "time": ["_time", "UtcTime", "TimeCreated", "time", "@timestamp"],
             "record": ["RecordNumber", "RecordId", "EventRecordID"],
             "Image": ["Image"], "CommandLine": ["CommandLine"],
             "ParentImage": ["ParentImage"], "ParentCommandLine": ["ParentCommandLine"],
             "User": ["User", "user"], "ProcessId": ["ProcessId", "process_id"]},
}


def detect_flavour(record: Mapping) -> str:
    """Which SIEM a JSON record comes from: "wazuh", "elastic" or "flat"."""
    if _get(record, "data.win.eventdata") is not None or _get(record, "data.win.system.eventID") is not None:
        return "wazuh"
    if any(_get(record, p) is not None for p in ("winlog.event_id", "process.executable", "winlog.event_data")):
        return "elastic"
    return "flat"


def from_records(records: Iterable[Mapping], flavour: Optional[str] = None) -> list[dict]:
    """Process starts from JSON-like records (Elastic/Winlogbeat, Wazuh, Splunk or flat).
    Records that are not Sysmon EventID 1 are skipped. Splunk export rows wrapped as
    ``{"result": {...}}`` and Elasticsearch hits (``{"_source": {...}}``) are unwrapped."""
    rows = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        for wrapper in ("_source", "result"):   # an Elasticsearch hit, a Splunk export row
            if isinstance(rec.get(wrapper), Mapping):
                rec = rec[wrapper]
                break
        fl = flavour or detect_flavour(rec)
        paths = _PATHS[fl]
        eid = _first(rec, *paths["event_id"])
        if eid is not None and str(eid).strip() != "1":
            continue
        image = _first(rec, *paths["Image"])
        if image is None:   # not a process creation record
            continue
        data = {k: _first(rec, *paths[k]) for k in ("Image", "CommandLine", "ParentImage", "ParentCommandLine",
                                                    "User", "ProcessId")}
        user = _first(rec, "user.domain")
        if fl == "elastic" and user and data["User"] and "\\" not in str(data["User"]):
            data["User"] = f"{user}\\{data['User']}"
        rows.append(_item(host=_first(rec, *paths["host"]), time=_first(rec, *paths["time"]),
                          record=_first(rec, *paths["record"]), data=data, source=fl))
    return rows


def _item(host, time, record, data: Mapping, source: str) -> dict:
    t = pd.to_datetime(str(time), utc=True, errors="coerce", format="mixed") if time not in (None, "") else pd.NaT
    host = str(host or "unknown")
    stamp = "" if pd.isna(t) else str(int(t.value // 1_000_000))
    pid = data.get("ProcessId")
    return {"item_id": f"{host}-{record or pid or ''}-{stamp}", "host": host, "time": t,
            "Image": str(data.get("Image") or ""), "CommandLine": str(data.get("CommandLine") or ""),
            "ParentImage": str(data.get("ParentImage") or ""),
            "ParentCommandLine": str(data.get("ParentCommandLine") or ""),
            "User": str(data.get("User") or ""), "ProcessId": "" if pid is None else str(pid), "source": source}


def to_frame(rows: Sequence[dict]) -> pd.DataFrame:
    """Items as a frame, de-duplicated on ``item_id``, oldest first."""
    df = pd.DataFrame(list(rows), columns=ITEM_FIELDS)
    df = df.drop_duplicates("item_id", keep="first")
    return df.sort_values("time", kind="mergesort", na_position="last").reset_index(drop=True)


def read_file(name: str, content: bytes) -> pd.DataFrame:
    """Items from an uploaded file: .xml (Event XML), .json / .jsonl / .ndjson (one record,
    a list, NDJSON, or an Elasticsearch response with ``hits.hits``), or .csv (Splunk export)."""
    text = content.decode("utf-16") if content[:2] in (b"\xff\xfe", b"\xfe\xff") else content.decode("utf-8-sig")
    lower = name.lower()
    if lower.endswith(".xml") or text.lstrip().startswith("<"):
        return to_frame(from_event_xml(text))
    if lower.endswith(".csv"):
        return to_frame(from_records(csv.DictReader(io.StringIO(text))))
    return to_frame(from_records(_json_records(text)))


def _json_records(text: str) -> list:
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, Mapping) and isinstance(_get(data, "hits.hits"), list):
        return data["hits"]["hits"]
    return data if isinstance(data, list) else [data]


# ------------------------------------------------------------------ live sources

def _http(session):
    """The given HTTP session, else the ``requests`` module (imported only when needed, so the
    file and parsing code works without it)."""
    if session is not None:
        return session
    import requests

    return requests


@dataclass
class ElasticSource:
    """Pull Sysmon process starts from Elasticsearch or OpenSearch (``_search`` API).

    ``auth`` is ``("user", "password")``; ``api_key`` is an Elasticsearch API key (the
    base64 "encoded" form). ``query`` is the filter that selects Sysmon EventID 1."""
    url: str
    index: str = "winlogbeat-*,logs-windows.sysmon_operational-*"
    api_key: Optional[str] = None
    auth: Optional[tuple] = None
    verify: bool = True
    time_field: str = "@timestamp"
    query: dict = field(default_factory=lambda: {"bool": {"filter": [
        {"term": {"event.provider": "Microsoft-Windows-Sysmon"}}, {"term": {"event.code": "1"}}]}})
    flavour: str = "elastic"
    session: object = None

    def body(self, minutes: int, size: int) -> dict:
        q = json.loads(json.dumps(self.query))
        q.setdefault("bool", {}).setdefault("filter", []).append(
            {"range": {self.time_field: {"gte": f"now-{int(minutes)}m"}}})
        return {"size": int(size), "sort": [{self.time_field: "desc"}], "query": q}

    def fetch(self, minutes: int = 60, size: int = 500) -> pd.DataFrame:
        s = _http(self.session)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"ApiKey {self.api_key}"
        r = s.post(f"{self.url.rstrip('/')}/{self.index}/_search", json=self.body(minutes, size),
                   headers=headers, auth=self.auth, verify=self.verify, timeout=30)
        r.raise_for_status()
        return to_frame(from_records(r.json()["hits"]["hits"], self.flavour))


def wazuh_source(url: str, auth: Optional[tuple] = None, verify: bool = True, **kw) -> ElasticSource:
    """The Wazuh indexer (OpenSearch) holding ``wazuh-alerts-*``: Sysmon EventID 1 alerts.
    Wazuh stores an alert only when a rule fires, so turn on its Sysmon rules for EventID 1
    (or log all events to the archives index, ``wazuh-archives-*``)."""
    query = {"bool": {"filter": [{"term": {"data.win.system.eventID": "1"}},
                                 {"term": {"data.win.system.providerName": "Microsoft-Windows-Sysmon"}}]}}
    return ElasticSource(url=url, index=kw.pop("index", "wazuh-alerts-*"), auth=auth, verify=verify,
                         time_field="timestamp", query=query, flavour="wazuh", **kw)


@dataclass
class SplunkSource:
    """Pull Sysmon process starts from Splunk's REST search export endpoint (port 8089).
    ``token`` is a Splunk authentication token (Settings → Tokens)."""
    url: str
    token: str
    search: str = ('search index=* sourcetype="XmlWinEventLog:Microsoft-Windows-Sysmon/Operational" EventCode=1 '
                   '| fields _time host EventCode Image CommandLine ParentImage ParentCommandLine User ProcessId')
    verify: bool = True
    endpoint: str = "/services/search/v2/jobs/export"
    session: object = None

    def params(self, minutes: int, size: int) -> dict:
        return {"search": f"{self.search} | head {int(size)}", "output_mode": "json",
                "earliest_time": f"-{int(minutes)}m", "latest_time": "now"}

    def fetch(self, minutes: int = 60, size: int = 500) -> pd.DataFrame:
        s = _http(self.session)
        r = s.post(f"{self.url.rstrip('/')}{self.endpoint}", data=self.params(minutes, size),
                   headers={"Authorization": f"Bearer {self.token}"}, verify=self.verify, timeout=60)
        r.raise_for_status()
        rows = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        return to_frame(from_records([x for x in rows if isinstance(x.get("result"), Mapping)], "flat"))


# ------------------------------------------------------------------ scoring

class ChatEndpoint:
    """An OpenAI-compatible chat endpoint (``/v1/chat/completions``): vLLM, Ollama, LM Studio
    or a hosted API. To keep the protocol's model, serve Qwen3-4B-Instruct-2507 yourself, for
    example ``vllm serve Qwen/Qwen3-4B-Instruct-2507`` or ``ollama run qwen3:4b-instruct``.
    Greedy decoding (temperature 0) as in notebook 15."""

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None, session=None, timeout: int = 120):
        self.base_url, self.model, self.api_key, self.session, self.timeout = \
            base_url.rstrip("/"), model, api_key, session, timeout

    def __call__(self, messages: list[dict]) -> str:
        s = _http(self.session)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = s.post(f"{self.base_url}/chat/completions", headers=headers, timeout=self.timeout,
                   json={"model": self.model, "messages": messages, "temperature": 0,
                         "max_tokens": MAX_NEW_TOKENS})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def llm_answers(items: pd.DataFrame, chat: Callable[[list[dict]], str]) -> pd.DataFrame:
    """The triage prompt of notebook 15 for every item, with its one retry for an answer that
    cannot be parsed. Returns severity, explanation, evidence, technique, valid, retried and
    hallucinated, in item order."""
    rows = []
    for rec in items.to_dict("records"):
        text = chat(conversation(rec))
        a, retried = parse_answer(text), False
        if not a.valid:
            retried = True
            a = parse_answer(chat(retry_conversation(rec, text)))
        rows.append({"severity": a.severity, "explanation": a.explanation, "evidence": a.evidence,
                     "technique": a.technique, "valid": a.valid, "retried": retried,
                     "hallucinated": hallucinated(a, rec)})
    return pd.DataFrame(rows, index=items.index)


def score_live(items: pd.DataFrame, detector=None, chat: Optional[Callable] = None) -> pd.DataFrame:
    """Every score the dashboard can give a live item: ``severity_rule`` always; ``detector``
    (P(attack)) when a fitted triage detector is given; the LLM's answer, and ``llm+detector``,
    when a chat endpoint is given."""
    from logtriage.triage import detector_text

    out = items.copy()
    out["severity_rule"] = out.apply(rule_score, axis=1).astype(float) if len(out) else pd.Series(dtype=float)
    if detector is not None and len(out):
        out["detector"] = detector.predict_proba(detector_text(out))[:, 1]
    if chat is not None and len(out):
        out = out.join(llm_answers(out, chat))
        out["llm"] = out["severity"].astype(float)
        if "detector" in out:
            out["llm+detector"] = (out["llm"] / 100 + out["detector"]) / 2
    return out


def live_rankings(scored: pd.DataFrame) -> list[str]:
    return [r for r in ("llm", "llm+detector", "detector", "severity_rule") if r in scored]


def rank(scored: pd.DataFrame, ranking: str) -> pd.DataFrame:
    """Highest score first, ties oldest first."""
    order = np.lexsort((scored["time"].rank(method="first").fillna(len(scored)).to_numpy(),
                        -scored[ranking].to_numpy(dtype=float)))
    out = scored.iloc[order].reset_index(drop=True)
    out.insert(0, "position", np.arange(1, len(out) + 1))
    return out
