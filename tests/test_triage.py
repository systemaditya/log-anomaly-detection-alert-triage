import numpy as np
import pandas as pd
import pytest

from logtriage.triage import (RULES, Answer, bootstrap_workload, cohen_kappa, conversation, cutoff, hallucinated,
                              item_text, parse_answer, precision_at, rating_sheet, review_order, rule_score,
                              time_order_score, workload)

ITEM = {"item_id": "h1-4242-1658249131000", "host": "h1", "time": pd.Timestamp("2022-07-19 22:45:31", tz="UTC"),
        "Image": "C:\\Users\\bob\\AppData\\Local\\Temp\\payload.exe",
        "CommandLine": "powershell.exe -nop -w hidden -enc SQBFAFgA", "ParentImage": "C:\\Program Files\\Microsoft Office\\WINWORD.EXE",
        "User": "DESKTOP\\bob", "label": 1, "attack_run": "m4", "split": "test", "source_file": "sysmon-h1-m4.xml"}


def test_the_prompt_shows_only_the_declared_fields():
    text = item_text(ITEM)
    assert "h1-4242-1658249131000" in text and "2022-07-19 22:45:31 UTC" in text and "WINWORD.EXE" in text
    prompt = " ".join(m["content"] for m in conversation(ITEM))
    for secret in ("m4", "sysmon-h1-m4.xml", "label", "attack_run", "test"):
        assert secret not in prompt.replace("SQBFAFgA", "")  # never the run, file, label or period


def test_parse_answer_reads_json_and_counts_failures():
    a = parse_answer('Sure! {"item_id": "h1-1", "severity": 87.4, "explanation": "Office spawned {cmd}.", '
                     '"evidence": ["WINWORD.EXE", "-enc"], "technique": "T1059.001"} done')
    assert a.valid and a.severity == 87 and a.evidence == ["WINWORD.EXE", "-enc"] and a.technique == "T1059.001"
    assert a.explanation == "Office spawned {cmd}."  # braces inside strings do not end the object
    assert parse_answer('{"severity": 250, "evidence": "x"}').severity == 100
    assert parse_answer('{"severity": -3}').severity == 0
    for bad in ["no json here", '{"explanation": "missing severity"}', '{"severity": "high"}', "{broken"]:
        b = parse_answer(bad)
        assert not b.valid and b.severity == 0


def test_hallucination_check():
    ok = Answer(True, 90, ITEM["item_id"], "x", ["winword.exe", "-W   HIDDEN", "DESKTOP\\bob"])
    assert not hallucinated(ok, ITEM)
    assert hallucinated(Answer(True, 90, "h2-1-2", "x", []), ITEM)            # another item
    assert hallucinated(Answer(True, 90, ITEM["item_id"], "x", ["mimikatz"]), ITEM)  # not in the item
    assert not hallucinated(Answer(False), ITEM)                              # failures counted apart


def test_severity_rule_is_a_fixed_points_sum():
    # payload.exe is no LOLBin; Office parent 3, encoded command 2, user folder 2, outside Windows 1
    assert rule_score(ITEM) == 3 + 2 + 2 + 1
    benign = {"Image": "C:\\Windows\\System32\\svchost.exe", "ParentImage": "C:\\Windows\\System32\\services.exe",
              "CommandLine": "svchost.exe -k netsvcs"}
    assert rule_score(benign) == 0
    lolbin = dict(benign, Image="C:\\Windows\\System32\\certutil.exe",
                  CommandLine="certutil -urlcache -f http://x/y.exe y.exe")
    assert rule_score(lolbin) == 2 + 2
    assert all(points > 0 for _, points, _ in RULES)


def test_cutoff_keeps_95_percent_of_val_attacks():
    scores = np.array([90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 1] * 2, dtype=float)
    labels = np.array([1] * 20 + [0, 0])
    t = cutoff(scores, labels)
    assert t == np.sort(scores[labels == 1])[::-1][18] and (scores[labels == 1] >= t).mean() >= 0.95
    with pytest.raises(ValueError):
        cutoff(scores, np.zeros(len(scores)))


def test_workload_precision_and_review_order():
    scores = np.array([10, 90, 90, 50, 0])
    labels = np.array([0, 1, 0, 1, 0])
    times = pd.Series(pd.to_datetime([5, 4, 3, 2, 1], unit="s"))
    assert review_order(scores, times).tolist() == [2, 1, 3, 0, 4]  # ties go in time order
    assert workload(scores, labels, 50) == {"recall": 1.0, "share_reviewed": 0.6, "reviewed": 3, "attacks_found": 2}
    assert precision_at(scores, times, labels, 1) == 0.0 and precision_at(scores, times, labels, 3) == pytest.approx(2 / 3)
    assert time_order_score(times).tolist() == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])  # earliest first


def test_bootstrap_workload_is_paired_across_rankings():
    rng = np.random.default_rng(0)
    labels = (rng.random(300) < 0.1).astype(int)
    a = labels * 50 + rng.random(300) * 60
    boot = bootstrap_workload(labels, {"a": a, "same": a.copy()}, {"a": 40.0, "same": 40.0}, n_boot=50)
    assert boot.shape == (50, 4)
    assert (boot[("a", "recall")] == boot[("same", "recall")]).all()


def test_rating_sheet_is_blind_and_balanced():
    items = pd.DataFrame([dict(ITEM, item_id=f"h1-{i}-0", label=int(i % 4 == 0)) for i in range(40)])
    expl = pd.Series([f"why {i}" for i in range(40)], index=items.index)
    sheet, key = rating_sheet(items, expl, n_per_class=5, seed=0)
    assert len(sheet) == 10 and key["label"].sum() == 5
    assert not {"label", "item_id", "severity", "attack_run", "split"} & set(sheet.columns)
    assert {"rater_a_grounded", "rater_b_actionable"} <= set(sheet.columns)
    assert sheet["explanation"].tolist() == [f"why {i.split('-')[1]}" for i in key["item_id"]]


def test_cohen_kappa_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.metrics")
    a = [1, 2, 3, 4, 5, 3, 3, 2, 5, 4, 1, 2]
    b = [1, 2, 3, 3, 5, 3, 2, 2, 4, 4, 2, 2]
    assert cohen_kappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b, labels=[1, 2, 3, 4, 5]))
    assert cohen_kappa(a, b, "quadratic") == pytest.approx(
        sk.cohen_kappa_score(a, b, labels=[1, 2, 3, 4, 5], weights="quadratic"))
    assert cohen_kappa(a, a) == 1.0


def test_retry_conversation_repeats_the_prompt_and_adds_a_fixed_reminder():
    from logtriage.triage import RETRY_REMINDER, retry_conversation

    conv = retry_conversation(ITEM, "severity: high")
    assert conv[: len(conversation(ITEM))] == conversation(ITEM)
    assert conv[-2] == {"role": "assistant", "content": "severity: high"}
    assert conv[-1] == {"role": "user", "content": RETRY_REMINDER}
    assert "m4" not in RETRY_REMINDER and "attack" not in RETRY_REMINDER.lower()


def test_workload_curve_and_workload_at_recall():
    from logtriage.triage import workload_at_recall, workload_curve

    scores = np.array([90, 90, 80, 50, 50, 10, 0, 0, 0, 0], dtype=float)
    labels = np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 0])
    curve = workload_curve(scores, labels)
    assert curve["threshold"].tolist() == [90, 80, 50, 10, 0]          # ties reviewed together
    assert curve["recall"].tolist() == [0.25, 0.5, 0.75, 0.75, 1.0]
    assert curve["share_reviewed"].tolist() == [0.2, 0.3, 0.5, 0.6, 1.0]
    # every point agrees with workload() at that threshold
    for _, r in curve.iterrows():
        w = workload(scores, labels, r["threshold"])
        assert np.isclose(w["recall"], r["recall"]) and np.isclose(w["share_reviewed"], r["share_reviewed"])
    assert workload_at_recall(scores, labels, (0.5, 0.75, 1.0)) == {
        "share_at_recall_0.50": 0.3, "share_at_recall_0.75": 0.5, "share_at_recall_1.00": 1.0}


def test_checked_labels_drop_only_the_items_marked_no():
    from logtriage.triage import checked_labels

    items = pd.DataFrame({"item_id": ["a", "b", "c", "d", "e"], "label": [1, 1, 1, 0, 0]})
    check = pd.DataFrame({"item_id": ["a", "b", "c"], "clear_attack_step": ["yes", " No ", "unsure"]})
    assert checked_labels(items, check).tolist() == [True, False, True, False, False]
    with pytest.raises(ValueError):   # a value other than yes/no/unsure
        checked_labels(items, check.assign(clear_attack_step=["yes", "maybe", "no"]))
    with pytest.raises(ValueError):   # an attack item missing from the check
        checked_labels(items, check.iloc[:2])
    with pytest.raises(ValueError):   # a benign item in the check
        checked_labels(items, pd.concat([check, pd.DataFrame({"item_id": ["d"], "clear_attack_step": ["no"]})]))
