import re

import pytest

from logtriage.llm import ChatModel
from logtriage.parsing.drain import grouping_accuracy, parsing_accuracy
from logtriage.parsing.llm import (EXAMPLES, INSTRUCTION, PARSER_VERSION, clean_answer, conversation, mask_digits,
                                   parse_messages, template_key)

HDFS = [
    "PacketResponder 1 for block blk_111 terminating",
    "PacketResponder 2 for block blk_-222 Interrupted.",
    "Receiving block blk_333 src: /10.0.0.1:5010 dest: /10.0.0.2:50010",
    "PacketResponder 0 for block blk_444 terminating",
    "Receiving block blk_555 src: /10.0.0.3:5011 dest: /10.0.0.4:50010",
    "Verification succeeded for blk_666",
]


def _oracle(conversations, max_new_tokens):
    """A stand-in model that answers like a good parser: digit tokens become <*>."""
    out = []
    for c in conversations:
        msg = c[-1]["content"]
        out.append(" ".join("<*>" if re.search(r"\d", t) else t for t in msg.split()))
    return out


def _model(answer=_oracle, batch_size=16):
    asked = []

    def gen(convs, n):
        asked.extend(c[-1]["content"] for c in convs)
        return answer(convs, n)

    m = ChatModel(gen, "fake", "r0", batch_size=batch_size)
    m.asked = asked
    return m


def test_preprocessing_and_answer_cleaning():
    assert mask_digits("PacketResponder 1 for block blk_-222 terminating") == "PacketResponder <*> for block <*> terminating"
    assert mask_digits("a 1 2 3 b") == "a <*> b"
    assert template_key("Receiving block blk_<*> src: /<*>:<*> dest: /<*>") == "Receiving block <*> src: <*> dest: <*>"
    assert clean_answer('Template: "Got <NUM> from {host}"\nextra line') == "Got <*> from <*>"
    assert clean_answer("`Deleting block [*] file <*>`") == "Deleting block <*> file <*>"
    assert clean_answer("") == ""


def test_prompt_has_the_fixed_examples_and_the_message_last():
    conv = conversation(HDFS[0])
    assert conv[0] == {"role": "system", "content": INSTRUCTION}
    assert len(conv) == 2 + 2 * len(EXAMPLES) and conv[-1] == {"role": "user", "content": HDFS[0]}
    # The examples come from other systems: none is an HDFS or BGL message
    assert not any("blk_" in m or "RAS" in m or "PacketResponder" in m for m, _ in EXAMPLES)


def test_cache_asks_once_per_template_and_keeps_interrupted_apart():
    model = _model()
    events, templates, parser = parse_messages(HDFS, model)
    assert events.tolist() == [1, 2, 3, 1, 3, 4]  # unlike Drain, "Interrupted." is its own event
    assert templates["template"].tolist() == [
        "PacketResponder <*> for block <*> terminating", "PacketResponder <*> for block <*> Interrupted.",
        "Receiving block <*> src: <*> dest: <*>", "Verification succeeded for <*>"]
    assert templates["occurrences"].tolist() == [2, 1, 2, 1]
    assert model.calls == 4 and parser.asked == 4 and parser.fallbacks == 0  # lines 4 and 5 matched the cache
    _, _, again = parse_messages(HDFS, model)  # answers now cached: the model is not called ...
    assert model.calls == 4 and again.asked == 4  # ... but the calls the parser needs are the same
    # the model sees raw messages (a batch is sent longest first, D8; templates keep input order)
    assert sorted(model.asked) == sorted([HDFS[0], HDFS[1], HDFS[2], HDFS[5]])


def test_unusable_answers_fall_back_to_the_preprocessed_message():
    def bad(convs, n):
        return ["<*>" if "Verification" in c[-1]["content"] else "something else entirely" for c in convs]

    events, templates, parser = parse_messages(HDFS[:1] + HDFS[5:], _model(bad))
    assert parser.fallbacks == 2
    assert templates["template"].tolist() == ["PacketResponder <*> for block <*> terminating",
                                              "Verification succeeded for <*>"]
    assert templates["source"].tolist() == ["fallback", "fallback"]


def test_the_most_specific_template_wins():
    def answers(convs, n):  # first a generic template, then a specific one
        return ["<*> for block <*> <*>" if "terminating" in c[-1]["content"] else _oracle([c], n)[0] for c in convs]

    model = _model(answers, batch_size=1)
    events, templates, _ = parse_messages([HDFS[0], "PacketResponder 5 for block blk_9 Interrupted."], model)
    # "<*> for block <*> <*>" (3 constants) would match the second message, but the model is
    # asked again only if nothing matches, so the generic template is used here ...
    assert events.tolist() == [1, 1]
    # ... and once a more specific template exists, it is preferred over the generic one
    model2 = _model(batch_size=1)
    e2, t2, _ = parse_messages(["PacketResponder 5 for block blk_9 Interrupted.", "x for block blk_1 y",
                                "PacketResponder 6 for block blk_8 Interrupted."], model2)
    assert e2.tolist()[0] == e2.tolist()[2]


def test_fit_mask_parses_training_lines_first_and_never_changes_them():
    msgs = [HDFS[2], HDFS[0], HDFS[1], HDFS[3]]  # line 2 (Interrupted) is a test line
    fit = [False, True, False, True]
    model = _model(batch_size=1)
    events, templates, _ = parse_messages(msgs, model, fit_mask=fit)
    assert model.asked[0] == HDFS[0]  # training messages reach the model first
    assert templates["in_fit"].tolist() == [True, False, False]
    # training "terminating" is event 1; then val/test lines in their order: Receiving 2, Interrupted 3
    assert events.tolist() == [2, 1, 3, 1]  # returned in input order
    alone, _, _ = parse_messages([m for m, f in zip(msgs, fit) if f], _model(batch_size=1))
    assert alone.tolist() == [events[i] for i, f in enumerate(fit) if f]  # training events unchanged
    with pytest.raises(ValueError):
        parse_messages(msgs, _model(), fit_mask=[True])


def test_scores_with_the_benchmark_metrics():
    truth = ["E11", "E8", "E5", "E11", "E5", "E2"]
    true_templates = ["PacketResponder <*> for block <*> terminating", "PacketResponder <*> for block <*> Interrupted.",
                      "Receiving block <*> src: <*> dest: <*>", "PacketResponder <*> for block <*> terminating",
                      "Receiving block <*> src: <*> dest: <*>", "Verification succeeded for <*>"]
    events, templates, _ = parse_messages(HDFS, _model())
    assert grouping_accuracy(events, truth) == 1.0
    predicted = events.map(templates.set_index("event")["template"])
    assert parsing_accuracy(predicted, true_templates) == 1.0


def test_mask_only_arm_never_calls_a_model_and_shares_the_matching():
    msgs = HDFS + ["PacketResponder 9 for block blk_7 terminating"]
    events, templates, parser = parse_messages(msgs, None)
    assert parser.asked == 0 and parser.fallbacks == 0
    assert set(templates["source"]) == {"mask"}
    # every template is a pre-processed message, and messages of one shape share an event
    assert templates["template"].tolist() == [mask_digits(m) for m in (HDFS[0], HDFS[1], HDFS[2], HDFS[5])]
    assert events.tolist() == [1, 2, 3, 1, 3, 4, 1]
    # with fit_mask, training lines come first and keep their events, as for the LLM parser
    fit = [False, True, False, True, False, True, False]
    e2, t2, _ = parse_messages(msgs, None, fit_mask=fit)
    alone, _, _ = parse_messages([m for m, f in zip(msgs, fit) if f], None)
    assert alone.tolist() == [e2[i] for i, f in enumerate(fit) if f]
    assert t2["in_fit"].tolist()[: int(alone.max())] == [True] * int(alone.max())


def test_mask_only_and_llm_differ_only_where_the_model_changes_a_template():
    # A message whose variable has no digit: the mask keeps it, a model can mark it <*>
    msgs = ["Deleting file /tmp/alpha", "Deleting file /tmp/beta"]

    def wild_path(convs, n):
        return ["Deleting file <*>" for _ in convs]

    mask_events, _, _ = parse_messages(msgs, None)
    llm_events, _, _ = parse_messages(msgs, _model(wild_path))
    assert mask_events.tolist() == [1, 2] and llm_events.tolist() == [1, 1]


def test_a_template_without_constant_words_is_not_a_catch_all():
    # BGL has messages whose every token has a digit; masked, they become "<*>". As a pattern
    # "<*>" matches anything, so before D9 every later new message fell into it.
    msgs = ["lr:00004ed0 cr:28244842 xer:20000002 ctr:00086000",
            "iar 00106570 dear 0245a4c8",
            "instruction cache parity error corrected",
            "lr:00001111 cr:2 xer:3 ctr:4"]
    events, templates, _ = parse_messages(msgs, None)
    assert templates["template"].tolist() == ["<*>", "iar <*> dear <*>", "instruction cache parity error corrected"]
    assert events.tolist() == [1, 2, 3, 1]  # only all-variable messages share the "<*>" event
    assert (templates["parser_version"] == PARSER_VERSION).all()
    # the LLM arm too: a fallback "<*>" template does not swallow later messages
    events, templates, parser = parse_messages(msgs, _model())
    assert events.tolist() == [1, 2, 3, 1] and parser.fallbacks == 1
