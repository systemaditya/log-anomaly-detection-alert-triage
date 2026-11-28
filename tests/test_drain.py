import pandas as pd
import pytest

from logtriage.metrics import average_precision, detection_metrics
from logtriage.parsing.drain import HDFS_MASKS, Drain, grouping_accuracy, parse_messages
from logtriage.sequences import event_sequences

# ---------- Drain ----------

def test_drain_groups_messages_that_differ_only_in_variables():
    msgs = [
        "PacketResponder 1 for block blk_111 terminating",
        "PacketResponder 0 for block blk_-222 terminating",
        "Receiving block blk_333 src: /10.0.0.1:5010 dest: /10.0.0.2:50010",
        "Receiving block blk_444 src: /10.0.0.3:5011 dest: /10.0.0.4:50010",
        "Verification succeeded for blk_555",
    ]
    events, templates = parse_messages(msgs, masks=HDFS_MASKS)
    assert events.tolist() == [1, 1, 2, 2, 3]
    assert templates.loc[0, "template"] == "PacketResponder <*> for block <*> terminating"
    assert templates.loc[1, "template"] == "Receiving block <*> src: /<*> dest: /<*>"
    assert templates["occurrences"].tolist() == [2, 2, 1]

def test_drain_merges_interrupted_into_terminating():
    # Known Drain limitation behind the protocol's §8 note: ground truth has two templates,
    # E8 "PacketResponder [*] for block [*] Interrupted" (an anomaly sign) and E11 "...
    # terminating", but with the notebook 02 settings 4 of 6 tokens match, so Drain joins
    # them and wildcards the last word, as in notebook 02's E3 "PacketResponder <*> for block <*> <*>".
    msgs = [
        "PacketResponder 1 for block blk_111 terminating",
        "PacketResponder 2 for block blk_-222 Interrupted.",
        "PacketResponder 0 for block blk_333 terminating",
    ]
    events, templates = parse_messages(msgs, masks=HDFS_MASKS, depth=4, sim_threshold=0.5)
    assert events.tolist() == [1, 1, 1]
    assert templates["template"].tolist() == ["PacketResponder <*> for block <*> <*>"]

def test_drain_keeps_dissimilar_messages_apart():
    d = Drain()
    a = d.add("Starting thread pool now")
    b = d.add("Closing socket for client")
    assert a != b

def test_grouping_accuracy():
    assert grouping_accuracy([1, 1, 2], ["a", "a", "b"]) == 1.0
    # Group 1 merges two true groups, so all three messages in it are wrong.
    assert grouping_accuracy([1, 1, 1, 2], ["a", "a", "b", "c"]) == 0.25

# ---------- sequences ----------

def test_event_sequences_follow_line_order():
    sessions = pd.DataFrame({"line_ids": [[1, 3], [2, 3, 4]]}, index=[10, 11])
    line_events = pd.DataFrame({"line_id": [1, 2, 3, 4], "event": [5, 6, 7, 8]})
    seqs = event_sequences(sessions, line_events)
    assert seqs.loc[10] == [5, 7]
    assert seqs.loc[11] == [6, 7, 8]

# ---------- metrics ----------

def test_detection_metrics():
    m = detection_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["precision"], m["recall"], m["f1"]) == (0.5, 0.5, 0.5)
    assert m["false_alarms_per_1k"] == 500.0

def test_average_precision_matches_known_value():
    # sklearn.metrics.average_precision_score gives 0.8333 for this example.
    assert average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(0.8333, abs=1e-4)
    assert average_precision([1, 0], [0.5, 0.5]) == pytest.approx(0.5)


# ---------- Drain fitted on training lines only ----------

def test_frozen_templates_are_not_changed_by_later_messages():
    msgs = [
        "Deleting block <*> file /data/a",   # train
        "Deleting block <*> file /data/b",   # test: same event, but must not widen it
        "Starting thread pool now",          # test: unseen, gets a new event
    ]
    events, templates = parse_messages(msgs, fit_mask=[True, False, False])
    assert events.tolist() == [1, 1, 2]
    assert templates.loc[0, "template"] == "Deleting block <*> file /data/a"
    assert templates["in_fit"].tolist() == [True, False]
    assert templates["occurrences"].tolist() == [2, 1]


def test_fit_mask_learns_from_masked_messages_first():
    # The test message comes first in the log, but must not become event 1 or
    # shape the training template.
    msgs = ["Got exception x", "Got exception y", "Got exception z"]
    events, templates = parse_messages(msgs, fit_mask=[False, True, True])
    assert events.tolist() == [1, 1, 1]
    assert templates.loc[0, "template"] == "Got exception <*>"
    without_mask, _ = parse_messages(msgs)
    assert without_mask.tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        parse_messages(msgs, fit_mask=[True])


def test_normalise_template_marks_variables_alike():
    from logtriage.parsing.drain import normalise_template

    assert normalise_template("PacketResponder <*> for block blk_<*> terminating") == \
        normalise_template("PacketResponder <*> for block <*> terminating")
    assert normalise_template("from <*> <*>, to <*>") == "from <*> to <*>"
    assert normalise_template("Receiving  block") == "Receiving block"


def test_parsing_accuracy_needs_the_exact_template():
    from logtriage.parsing.drain import parsing_accuracy

    truth = ["Deleting block blk_<*> file <*>", "Deleting block blk_<*> file <*>", "Served block <*> to <*>"]
    # Same grouping, but the third template keeps a variable as a constant
    pred = ["Deleting block <*> file <*>", "Deleting block <*> file <*>", "Served block <*> to 10.0.0.1"]
    assert parsing_accuracy(pred, truth) == pytest.approx(2 / 3)
    assert parsing_accuracy(pred, truth, normalise=False) == 0.0
    with pytest.raises(ValueError):
        parsing_accuracy(pred[:2], truth)
