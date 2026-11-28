"""Alert triage on ATLASv2 (RQ3), as declared in the evaluation protocol §6.

Every val and test item (one Sysmon process start) is shown to the local LLM
(``logtriage.llm``), which answers in JSON with a severity from 0 to 100, a short
explanation, evidence copied from the item, and an optional ATT&CK technique (recorded,
not scored). The LLM's ranking is compared with fixed baselines under one cutoff rule:
review items from the highest score down until the threshold set on val, which keeps
95% of the val attacks; on test, report recall and the share of items reviewed.

Only the fields in ``SHOWN`` reach the model: never the file name, run name, period or
label.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from logtriage.bootstrap import resample_counts

SHOWN = {"item_id": "item_id", "time": "time", "Image": "process", "CommandLine": "command line",
         "ParentImage": "parent process", "User": "user"}

SYSTEM = (
    "You are a security analyst in a security operations centre. You triage Windows Sysmon "
    "process-creation events: for each event, decide how urgently a human analyst should review it."
)

INSTRUCTION = (
    "Triage the Sysmon process-creation event below. Answer with one JSON object and nothing else, "
    "with these keys:\n"
    '- "item_id": the item_id of the event, copied exactly;\n'
    '- "severity": an integer from 0 (benign, routine activity) to 100 (very likely malicious, '
    "review first);\n"
    '- "explanation": at most three sentences on why, referring only to the fields shown;\n'
    '- "evidence": a list of short strings copied exactly from the fields that support your answer;\n'
    '- "technique": the most likely MITRE ATT&CK technique ID (for example "T1059.001"), or null.\n\n'
    "Event:\n"
)

MAX_NEW_TOKENS = 256


def item_text(item: Mapping) -> str:
    """The item as the model sees it: the ``SHOWN`` fields, one per line."""
    lines = []
    for col, name in SHOWN.items():
        value = item.get(col)
        if isinstance(value, pd.Timestamp):
            value = value.strftime("%Y-%m-%d %H:%M:%S UTC")
        lines.append(f"{name}: {'' if value is None or (isinstance(value, float) and math.isnan(value)) else value}")
    return "\n".join(lines)


def conversation(item: Mapping) -> list[dict]:
    """The zero-shot prompt for one item (protocol §6: no ATLASv2 item is an example)."""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTION + item_text(item)}]


RETRY_REMINDER = (
    "Your answer could not be read. Answer again with one JSON object and nothing else, with the keys "
    '"item_id", "severity" (an integer from 0 to 100), "explanation", "evidence" and "technique".'
)


def retry_conversation(item: Mapping, first_answer: str) -> list[dict]:
    """The one retry for an answer that could not be parsed (protocol §6): the original prompt,
    the model's first answer, and a fixed reminder to answer in JSON. It shows the model nothing
    about the item beyond the original prompt."""
    return conversation(item) + [{"role": "assistant", "content": str(first_answer)},
                                 {"role": "user", "content": RETRY_REMINDER}]


# ------------------------------------------------------------------ answers

@dataclass
class Answer:
    valid: bool
    severity: int = 0
    item_id: Optional[str] = None
    explanation: str = ""
    evidence: list = field(default_factory=list)
    technique: Optional[str] = None


def _first_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


def parse_answer(text: str) -> Answer:
    """Read a model answer. Not valid JSON, or no integer-like ``severity``: a parse failure,
    which gets severity 0 (reviewed last), as the protocol says. Severity is clipped to 0-100."""
    blob = _first_json_object(str(text))
    if blob is None:
        return Answer(valid=False)
    try:
        data = json.loads(blob)
        severity = int(round(float(data["severity"])))
    except (ValueError, KeyError, TypeError):
        return Answer(valid=False)
    evidence = data.get("evidence") or []
    if isinstance(evidence, str):
        evidence = [evidence]
    technique = data.get("technique")
    return Answer(valid=True, severity=min(max(severity, 0), 100),
                  item_id=None if data.get("item_id") is None else str(data["item_id"]),
                  explanation=str(data.get("explanation") or ""),
                  evidence=[str(e) for e in evidence if str(e).strip()],
                  technique=None if technique in (None, "", "null") else str(technique))


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def hallucinated(answer: Answer, item: Mapping) -> bool:
    """True if a valid answer names another item or quotes evidence that is not in the item's
    shown fields (case and spacing ignored). Parse failures are counted separately."""
    if not answer.valid:
        return False
    if answer.item_id is not None and answer.item_id.strip() != str(item["item_id"]):
        return True
    shown = _norm(item_text(item))
    return any(_norm(e) not in shown for e in answer.evidence)


# ------------------------------------------------------------------ baselines

def _base(path) -> str:
    return str(path or "").replace("/", "\\").split("\\")[-1].lower()


SCRIPT_HOSTS = {"powershell.exe", "pwsh.exe", "cmd.exe", "wscript.exe", "cscript.exe", "mshta.exe"}
LOLBINS = SCRIPT_HOSTS | {"regsvr32.exe", "rundll32.exe", "certutil.exe", "bitsadmin.exe", "schtasks.exe",
                          "wmic.exe", "msbuild.exe", "installutil.exe", "regasm.exe", "regsvcs.exe",
                          "msiexec.exe", "forfiles.exe", "cmstp.exe"}
OFFICE = {"winword.exe", "excel.exe", "powerpnt.exe", "outlook.exe", "msaccess.exe", "mspub.exe"}
ENCODED = [" -enc", " -encodedcommand", "frombase64string", " -nop", "-w hidden", "-windowstyle hidden", "bypass"]
DOWNLOAD = ["http://", "https://", "downloadstring", "downloadfile", "invoke-webrequest", "iwr ", "wget ",
            "curl ", "urlcache", "bitstransfer"]
USER_WRITABLE = ["\\appdata\\", "\\temp\\", "\\users\\public\\", "\\programdata\\", "\\downloads\\"]

# (name, points, test on (program, parent, image path, command line), all lower case).
# Written from common Windows attack indicators before any RQ3 run; never fitted to ATLASv2.
RULES = [
    ("living-off-the-land program", 2, lambda p, par, img, cmd: p in LOLBINS),
    ("Office program as parent", 3, lambda p, par, img, cmd: par in OFFICE),
    ("script host as parent", 1, lambda p, par, img, cmd: par in SCRIPT_HOSTS),
    ("encoded or hidden command", 2, lambda p, par, img, cmd: any(s in cmd for s in ENCODED)),
    ("download in command", 2, lambda p, par, img, cmd: any(s in cmd for s in DOWNLOAD)),
    ("program in a user-writable folder", 2, lambda p, par, img, cmd: any(s in img for s in USER_WRITABLE)),
    ("program outside Windows and Program Files", 1,
     lambda p, par, img, cmd: bool(img) and not img.startswith(("c:\\windows\\", "c:\\program files"))),
]


def rule_score(item: Mapping) -> int:
    """Points of the fixed severity rule (``RULES``)."""
    img = str(item.get("Image") or "").lower()
    p, par, cmd = _base(img), _base(item.get("ParentImage")), " " + str(item.get("CommandLine") or "").lower()
    return sum(points for _, points, test in RULES if test(p, par, img, cmd))


def detector_text(items: pd.DataFrame) -> pd.Series:
    """What the detector reads: program, parent program and command line."""
    return (items["Image"].fillna("") + " " + items["ParentImage"].fillna("") + " " +
            items["CommandLine"].fillna("")).str.lower()


def fit_detector(train: pd.DataFrame):
    """Logistic regression on TF-IDF character 3- to 5-grams, trained on the training split
    (protocol §6). Returns a fitted scikit-learn pipeline; ``predict_proba(...)[:, 1]`` is
    P(attack)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5)),
                          LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000))
    return model.fit(detector_text(train), train["label"].to_numpy())


def time_order_score(times: pd.Series) -> np.ndarray:
    """Arrival order as a score: the earliest item scores highest (1), the last lowest."""
    rank = times.rank(method="first").to_numpy()
    return 1 - (rank - 1) / max(len(times), 1)


# ------------------------------------------------------------------ cutoff and workload

def review_order(scores: np.ndarray, times: pd.Series) -> np.ndarray:
    """Indices in review order: highest score first, ties in time order."""
    t = pd.Series(times).rank(method="first").to_numpy()
    return np.lexsort((t, -np.asarray(scores, dtype=float)))


def cutoff(val_scores: np.ndarray, val_labels: np.ndarray, keep: float = 0.95) -> float:
    """The score of the ceil(keep * n)-th highest-scored val attack: reviewing every item at or
    above it keeps at least ``keep`` of the val attacks."""
    attacks = np.sort(np.asarray(val_scores, dtype=float)[np.asarray(val_labels).astype(bool)])[::-1]
    if not len(attacks):
        raise ValueError("no val attacks to set the cutoff on")
    return float(attacks[math.ceil(keep * len(attacks)) - 1])


def workload(scores: np.ndarray, labels: np.ndarray, threshold: float, weights=None) -> dict:
    """Recall and the share of items reviewed when every item scoring >= ``threshold`` is
    reviewed (``weights``: bootstrap counts per item)."""
    y = np.asarray(labels).astype(bool)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    reviewed = np.asarray(scores, dtype=float) >= threshold
    attacks = w[y].sum()
    return {"recall": float(w[y & reviewed].sum() / attacks) if attacks else 0.0,
            "share_reviewed": float(w[reviewed].sum() / w.sum()) if w.sum() else 0.0,
            "reviewed": int(reviewed.sum()), "attacks_found": int((y & reviewed).sum())}


def workload_curve(scores: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Every operating point of a ranking: for each distinct score, reviewing every item scoring
    at least that much gives this ``recall`` and ``share_reviewed``. Highest threshold first."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels).astype(bool)
    if not y.any():
        raise ValueError("need at least one attack")
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    last_of_tie = np.r_[ss[1:] != ss[:-1], True]   # tied items are reviewed together
    return pd.DataFrame({"threshold": ss[last_of_tie],
                         "recall": (np.cumsum(yy) / y.sum())[last_of_tie],
                         "share_reviewed": (np.arange(1, len(s) + 1) / len(s))[last_of_tie]})


def workload_at_recall(scores: np.ndarray, labels: np.ndarray, targets=(0.90, 0.95, 1.0)) -> dict:
    """The smallest share of items reviewed that reaches each target recall, reading the curve
    of :func:`workload_curve`. A secondary, descriptive result on test (protocol §6): it shows
    the whole trade-off, never a cutoff to report as the primary result."""
    curve = workload_curve(scores, labels)
    out = {}
    for t in targets:
        ok = curve["recall"] >= t - 1e-12
        out[f"share_at_recall_{t:.2f}"] = float(curve.loc[ok, "share_reviewed"].min())
    return out


CHECK_VALUES = {"yes", "no", "unsure"}


def checked_labels(items: pd.DataFrame, check: pd.DataFrame) -> np.ndarray:
    """The hand-checked labels of the sensitivity analysis (protocol §6): an item labelled an
    attack stays an attack unless the check says ``no`` for it (``yes`` and ``unsure`` keep it);
    benign items stay benign. ``check`` has ``item_id`` and ``clear_attack_step`` for every
    attack item and nothing else, with values yes, no or unsure (any case, spaces ignored)."""
    c = check.assign(v=check["clear_attack_step"].astype(str).str.strip().str.lower())
    bad = sorted(set(c["v"]) - CHECK_VALUES)
    if bad:
        raise ValueError(f"clear_attack_step must be yes, no or unsure; found {bad}")
    attacks = set(items.loc[items["label"] == 1, "item_id"])
    if set(c["item_id"]) != attacks or c["item_id"].duplicated().any():
        raise ValueError("the check must list every attack item exactly once, and only those")
    rejected = set(c.loc[c["v"] == "no", "item_id"])
    return (items["label"].to_numpy() == 1) & ~items["item_id"].isin(rejected).to_numpy()


def precision_at(scores: np.ndarray, times: pd.Series, labels: np.ndarray, k: int) -> float:
    """Share of attacks among the first ``k`` items in review order."""
    order = review_order(scores, times)[:k]
    return float(np.asarray(labels)[order].mean()) if len(order) else 0.0


def bootstrap_workload(labels: np.ndarray, scores: Mapping[str, np.ndarray], thresholds: Mapping[str, float],
                       n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Recall and share reviewed of every ranking in each stratified resample of the test
    items (the same resamples for every ranking, so differences are paired). Columns are
    ``(ranking, metric)``."""
    rows = []
    for counts in resample_counts(labels, n_boot, seed):
        row = {}
        for name, s in scores.items():
            m = workload(s, labels, thresholds[name], weights=counts)
            row[(name, "recall")], row[(name, "share_reviewed")] = m["recall"], m["share_reviewed"]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ ratings

RATING_CRITERIA = ["grounded", "correct", "actionable"]


def rating_sheet(items: pd.DataFrame, explanations: pd.Series, n_per_class: int = 30, seed: int = 0,
                 raters: Sequence[str] = ("rater_a", "rater_b")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The blind rating sample (protocol §6): ``n_per_class`` attacks and benign items at
    random, shuffled. Returns (the sheet for the raters: rating_id, shown fields, explanation,
    one empty column per rater and criterion; the key, kept apart: rating_id, item_id, label)."""
    rng = np.random.default_rng(seed)
    picked = []
    for lab in (1, 0):
        pool = items.index[items["label"].to_numpy() == lab]
        picked += list(rng.choice(pool, size=min(n_per_class, len(pool)), replace=False))
    picked = list(rng.permutation(picked))
    sample = items.loc[picked]
    sheet = pd.DataFrame({"rating_id": np.arange(1, len(sample) + 1)})
    for col, name in SHOWN.items():
        if col != "item_id":
            sheet[name] = sample[col].astype(str).to_numpy()
    sheet["explanation"] = explanations.loc[picked].to_numpy()
    for r in raters:
        for c in RATING_CRITERIA:
            sheet[f"{r}_{c}"] = pd.NA
    key = pd.DataFrame({"rating_id": sheet["rating_id"], "item_id": sample["item_id"].to_numpy(),
                        "label": sample["label"].to_numpy()})
    return sheet, key


def cohen_kappa(a: Sequence, b: Sequence, weights: Optional[str] = None, categories=range(1, 6)) -> float:
    """Cohen's kappa of two raters' scores on the same items; ``weights="quadratic"`` for the
    weighted version. Categories are the scores 1 to 5."""
    cats = list(categories)
    idx = {c: i for i, c in enumerate(cats)}
    a, b = [idx[int(x)] for x in a], [idx[int(x)] for x in b]
    k = len(cats)
    observed = np.zeros((k, k))
    for i, j in zip(a, b):
        observed[i, j] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(1), observed.sum(0))
    if weights is None:
        w = 1 - np.eye(k)
    elif weights == "quadratic":
        grid = np.arange(k)
        w = (grid[:, None] - grid[None, :]) ** 2 / (k - 1) ** 2
    else:
        raise ValueError("weights must be None or 'quadratic'")
    denom = (w * expected).sum()
    return float(1 - (w * observed).sum() / denom) if denom else 1.0
