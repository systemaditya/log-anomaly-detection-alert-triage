import numpy as np
import pandas as pd
import pytest

from logtriage.bootstrap import bootstrap_metrics, paired_difference, point_estimate
from logtriage.parsing.drain import HDFS_MASKS, parse_messages, parse_with_parser
from logtriage.robustness import (KINDS, RATES, alter_message, alter_test, extend_table, metric_drop, n_altered,
                                  plan_alterations, word_vocabulary)

VOCAB = ["block", "error", "packet", "verify"]


def _units(n_units=40, seed=0):
    rng = np.random.default_rng(seed)
    base = ["Receiving block blk_1 src: /10.0.0.1:50010", "PacketResponder 1 for block blk_1 terminating",
            "Verification succeeded for blk_7", "Deleting block blk_9 file /data/blk_9", "fpr1=0x85345237"]
    return [[base[i] for i in rng.integers(0, len(base), rng.integers(1, 9))] for _ in range(n_units)]


def test_word_vocabulary_takes_the_words_of_templates():
    assert word_vocabulary(["Receiving block <*> src: <*>", "addStoredBlock: <*>"]) == \
        ["add", "block", "receiving", "src", "stored"]


def test_alter_message_kinds():
    msg = "PacketResponder 1 for block blk_1 terminating"
    assert alter_message(msg, "insert", "error", 0.0) == ("error PacketResponder 1 for block blk_1 terminating", "insert")
    assert alter_message(msg, "insert", "error", 0.999) == ("PacketResponder 1 for block blk_1 terminating error", "insert")
    # words are the tokens without a digit: PacketResponder, for, block, terminating
    assert alter_message(msg, "delete", "error", 0.3) == ("PacketResponder 1 block blk_1 terminating", "delete")
    assert alter_message(msg, "replace", "error", 0.99) == ("PacketResponder 1 for block blk_1 error", "replace")


def test_alterations_that_cannot_change_a_line_become_inserts():
    assert alter_message("fpr1=0x85345237", "delete", "error", 0.5) == ("fpr1=0x85345237 error", "insert")
    assert alter_message("fpr1=0x85345237", "replace", "error", 0.0) == ("error fpr1=0x85345237", "insert")
    assert alter_message("terminating", "delete", "error", 0.0) == ("error terminating", "insert")
    assert alter_message("error", "replace", "error", 0.0) == ("error error", "insert")


def test_plan_ranks_every_line_once_and_is_reproducible():
    units = _units()
    lengths = [len(u) for u in units]
    plan = plan_alterations(lengths, VOCAB, seed=0)
    assert len(plan) == sum(lengths)
    assert sorted(plan["rank"]) == list(range(len(plan)))
    assert plan.groupby("unit")["pos"].apply(list).tolist() == [list(range(n)) for n in lengths]
    assert set(plan["kind"]) <= set(KINDS) and set(plan["word"]) <= set(VOCAB)
    pd.testing.assert_frame_equal(plan, plan_alterations(lengths, VOCAB, seed=0))
    assert not plan["rank"].equals(plan_alterations(lengths, VOCAB, seed=1)["rank"])


def test_rates_alter_the_declared_share_and_are_nested():
    units = _units(200)
    plan = plan_alterations([len(u) for u in units], VOCAB)
    altered = {r: alter_test(units, plan, r) for r in RATES}
    n = len(plan)
    for r, a in altered.items():
        assert a.n_altered == n_altered(n, r) and sum(a.kinds.values()) == a.n_altered
        # every altered text line is altered the same way at every higher rate
        for higher in (h for h in RATES if h > r):
            b = altered[higher]
            for k in range(len(units)):
                assert not (a.changed[k] & ~b.changed[k]).any()
                for p in np.flatnonzero(a.changed[k]):
                    assert a.texts[k][p] == b.texts[k][p]
    assert altered[0.05].n_altered < altered[0.10].n_altered < altered[0.20].n_altered


def test_shuffle_swaps_neighbours_and_keeps_the_text():
    units = [["a x", "b y", "c z"], ["only one"]]
    plan = pd.DataFrame({"unit": [0, 0, 0, 1], "pos": [0, 1, 2, 0], "rank": [3, 2, 0, 1],
                         "kind": ["insert", "insert", "shuffle", "shuffle"], "word": "w", "u": 0.0})
    a = alter_test(units, plan, 0.5)  # ranks 0 and 1: the last line of unit 0, the one-line unit
    assert a.order[0].tolist() == [0, 2, 1] and not a.changed[0].any() and a.texts[0] == units[0]
    assert a.texts[1] == ["w only one"] and a.changed[1].tolist() == [True]  # a one-line shuffle inserts
    assert a.kinds == {"shuffle": 1, "insert": 1}
    seqs = a.sequences([[1, 2, 3], [4]], {"w only one": 9})
    assert seqs == [[1, 3, 2], [9]]
    assert a.new_texts() == ["w only one"]


def test_sequences_keep_clean_events_of_unchanged_lines():
    units = _units(30)
    plan = plan_alterations([len(u) for u in units], VOCAB)
    a = alter_test(units, plan, 0.2)
    clean = [list(range(100 * k, 100 * k + len(u))) for k, u in enumerate(units)]
    new = {t: -i - 1 for i, t in enumerate(a.new_texts())}
    seqs = a.sequences(clean, new)
    for k, seq in enumerate(seqs):
        assert sorted(e for e in seq if e >= 0) == sorted(e for p, e in enumerate(clean[k]) if not a.changed[k][p])
        assert sum(e < 0 for e in seq) == a.changed[k].sum()
    with pytest.raises(ValueError):
        a.sequences([s[:-1] for s in clean], new)


def test_parse_with_parser_matches_parse_messages_and_frozen_parse_adds_events():
    lines = [m for u in _units(60) for m in u]
    fit = [i % 3 != 0 for i in range(len(lines))]
    events, drain = parse_with_parser(lines, fit_mask=fit, masks=HDFS_MASKS)
    events2, templates = parse_messages(lines, fit_mask=fit, masks=HDFS_MASKS)
    assert events.tolist() == events2.tolist()
    pd.testing.assert_frame_equal(drain.templates(), templates)
    before = drain.templates()["template"].tolist()
    drain.freeze()
    same = drain.add("PacketResponder 3 for block blk_5 terminating") + 1
    new = drain.add("completely different words here now") + 1
    assert same in set(events) and new == len(before) + 1
    assert drain.templates()["template"].tolist()[: len(before)] == before


def test_extend_table_appends_and_never_overwrites():
    table = np.arange(6, dtype=np.float32).reshape(3, 2)
    out = extend_table(table, {4: np.array([9, 9], dtype=np.float32)})
    assert out.shape == (5, 2) and (out[:3] == table).all() and (out[3] == 0).all() and (out[4] == 9).all()
    assert (extend_table(table, {}) == table).all()
    with pytest.raises(ValueError):
        extend_table(table, {2: np.zeros(2)})


def test_metric_drop_pairs_altered_with_clean_and_drops_can_be_compared():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.2
    scores = np.where(y, rng.uniform(0.4, 1, 300), rng.uniform(0, 0.6, 300))
    clean = ([scores >= 0.5], [scores])
    worse = ([(scores >= 0.5) & (rng.random(300) < 0.7)], [scores * 0.9])
    boot = lambda f, s: bootstrap_metrics(y, f, s, n_boot=50)
    p, b = metric_drop(point_estimate(y, *worse), boot(*worse), point_estimate(y, *clean), boot(*clean))
    assert p["recall"] < 0 and (b["recall"] <= 0).all()
    p0, b0 = metric_drop(point_estimate(y, *clean), boot(*clean), point_estimate(y, *clean), boot(*clean))
    assert (p0 == 0).all() and (b0.to_numpy() == 0).all()
    out = paired_difference("robust", p0, b0, "fragile", p, b).loc["recall"]
    assert out["difference"] > 0 and out["better"] == "robust"
    other = bootstrap_metrics(y[:-1], [f[:-1] for f in clean[0]], [s[:-1] for s in clean[1]], n_boot=50)
    with pytest.raises(ValueError):
        metric_drop(point_estimate(y, *clean), other, point_estimate(y, *clean), boot(*clean))
