"""LLM-assisted log parsing (RQ2), as declared in the evaluation protocol §6.

The local LLM (``logtriage.llm``) is asked for a message's template only when no template
found so far matches it, as in LILAC (Jiang et al., FSE 2024):

1. every message is pre-processed by one fixed rule, the same for every parser input:
   each token containing a digit becomes ``<*>`` (``mask_digits``);
2. the pre-processed message is matched against the templates already found
   (``<*>`` stands for one or more tokens); the most specific match wins. A template with
   no constant word (``<*>``, from a message whose every token has a digit, such as BGL's
   ``lr:00004ed0 cr:28244842 xer:20000002 ctr:00086000``) only matches messages that have
   no constant word either: as a pattern it would match every message (D9);
3. a message that matches none is sent to the model, together with a fixed instruction
   and three hand-written examples from systems other than HDFS and BGL, so no line of
   the logs it is scored on can reach the prompt. The answer becomes a new template. If
   the answer does not match its own message, or has no constant word, the pre-processed
   message itself becomes the template (a counted fallback).

**Mask-only arm** (``model=None``): steps 1 and 2 only. A message that matches no template
becomes a template itself, in its pre-processed form, and the model is never called. It is
the control for RQ2: mask-only minus Drain is what the digit mask buys, and the LLM parser
minus mask-only is what the LLM itself adds (protocol §6).

``parse_messages`` returns the same ``(events, templates)`` as Drain's, so every detector
reads LLM events the way it reads Drain events. With ``fit_mask``, the masked (training)
messages are parsed first; the others are parsed after them and can only add templates,
so they never change the event of a training message (the LLM counterpart of Drain's
freeze).
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from logtriage.llm import ChatModel
from logtriage.parsing.drain import WILDCARD, normalise_template

INSTRUCTION = (
    "You are a log parser. Rewrite the log message as its template: keep every constant word "
    "and punctuation exactly as it is, and replace every variable part (numbers, IDs, IP addresses, "
    "ports, paths, file names, user names, host names, sizes, durations) with <*>. "
    "Answer with the template only, on one line, without quotes or explanation."
)

# Hand-written, from systems other than HDFS and BGL (protocol §6): an SSH server, a web
# server and a job scheduler.
EXAMPLES = [
    ("Accepted password for alice from 10.2.3.4 port 51234 ssh2",
     "Accepted password for <*> from <*> port <*> ssh2"),
    ("GET /static/img/logo.png returned 404 in 12 ms",
     "GET <*> returned <*> in <*> ms"),
    ("Job report_daily (id 8812) finished with state COMPLETED after 00:04:31",
     "Job <*> (id <*>) finished with state <*> after <*>"),
]

MAX_NEW_TOKENS = 96
# Bumped when a fix changes which event a message gets, so notebook 13 knows a saved parse is
# out of date. 2: a template with no constant word no longer matches every message (D9).
PARSER_VERSION = 2
_PLACEHOLDER = re.compile(r"<[^<>\s]*>|\{[^{}\s]*\}|\[\*\]")
_PREFIX = re.compile(r"^\s*(?:log\s+)?template\s*:\s*", re.I)


def mask_digits(message: str) -> str:
    """The pre-processing every message gets: tokens containing a digit become ``<*>``, runs
    of ``<*>`` count as one, single spaces."""
    tokens = [WILDCARD if any(ch.isdigit() for ch in t) else t for t in str(message).split()]
    return normalise_template(" ".join(tokens))


def template_key(template: str) -> str:
    """A template in the pre-processed form messages are matched in: every token containing
    ``<*>`` or a digit becomes ``<*>``, runs of ``<*>`` count as one."""
    return mask_digits(normalise_template(template))


def clean_answer(answer: str) -> str:
    """The template in a model answer: its first non-empty line, without a "Template:"
    prefix, quotes or backticks, and with other variable notations (``<NUM>``, ``{var}``,
    ``[*]``) written ``<*>``."""
    line = next((l for l in str(answer).splitlines() if l.strip()), "")
    line = _PREFIX.sub("", line).strip().strip("`").strip()
    if len(line) >= 2 and line[0] == line[-1] and line[0] in "\"'":
        line = line[1:-1]
    return " ".join(_PLACEHOLDER.sub(WILDCARD, line).split())


def conversation(message: str) -> list[dict]:
    """The prompt for one message: the instruction, the three examples, then the message."""
    conv = [{"role": "system", "content": INSTRUCTION}]
    for msg, tmpl in EXAMPLES:
        conv += [{"role": "user", "content": msg}, {"role": "assistant", "content": tmpl}]
    return conv + [{"role": "user", "content": str(message)}]


def _regex(key: str) -> re.Pattern:
    parts = [".+?" if t == WILDCARD else re.escape(t) for t in key.split()]
    return re.compile(" ".join(parts))


class LLMParser:
    """An LLM parser with a template cache. ``parse`` takes messages, ``templates()`` gives
    the table. ``asked`` counts messages sent to the model (whether or not its answer was
    already in the answer cache, so a rerun reports the same LLM calls); ``fallbacks``
    counts answers that could not be used."""

    def __init__(self, model: Optional[ChatModel]):
        self.model = model  # None: the mask-only arm, which never calls a model
        self.templates_: list[str] = []
        self.sources: list[str] = []
        self.in_fit: list[bool] = []
        self.occurrences = np.zeros(0, dtype=np.int64)
        self._regexes: list[re.Pattern] = []
        self._constants: list[int] = []
        self._by_first: dict[str, list[int]] = {}
        self._wild_first: list[int] = []
        self._by_key: dict[str, int] = {}
        self._resolved: dict[str, int] = {}
        self.fallbacks = 0
        self.asked = 0

    # ------------------------------------------------------------------ matching
    def _match(self, key: str) -> Optional[int]:
        own = self._by_key.get(key)
        if own is not None and self._constants[own] == 0:  # a template with no constant word (D9)
            return own
        first = key.split(" ", 1)[0]
        best, best_constants = None, -1
        for i in self._by_first.get(first, []) + self._wild_first:
            if self._constants[i] > best_constants and self._regexes[i].fullmatch(key):
                best, best_constants = i, self._constants[i]
        return best

    def _add(self, template: str, key: str, source: str, fitting: bool) -> int:
        if key in self._by_key:
            return self._by_key[key]
        i = len(self.templates_)
        self.templates_.append(template)
        self.sources.append(source)
        self.in_fit.append(fitting)
        self._regexes.append(_regex(key))
        constants = sum(t != WILDCARD for t in key.split())
        self._constants.append(constants)
        self._by_key[key] = i
        if constants == 0:
            # Matched only by its own key (above), never as a pattern: ".+?" would match every
            # message and swallow every later template (D9).
            return i
        first = key.split(" ", 1)[0]
        (self._wild_first if first == WILDCARD else self._by_first.setdefault(first, [])).append(i)
        return i

    def _resolve(self, keys: list[str], examples: list[str], fitting: bool) -> None:
        """Give every key in ``keys`` (pre-processed messages, distinct) a template index,
        asking the model in batches for the ones no template matches."""
        pending = []
        for key, msg in zip(keys, examples):
            if key in self._resolved:
                continue
            i = self._match(key)
            if i is None:
                pending.append((key, msg))
            else:
                self._resolved[key] = i
        if self.model is None:  # mask-only arm: an unmatched message is its own template
            for key, _msg in pending:
                i = self._match(key)  # a template added earlier in this loop may cover it
                self._resolved[key] = i if i is not None else self._add(key, key, "mask", fitting)
            return
        step = self.model.batch_size
        while pending:
            batch, pending = pending[:step], pending[step:]
            # Templates found by the previous batch may already cover some of this one
            ask = []
            for key, msg in batch:
                i = self._match(key)
                if i is None:
                    ask.append((key, msg))
                else:
                    self._resolved[key] = i
            self.asked += len(ask)
            answers = self.model.chat([conversation(m) for _, m in ask], MAX_NEW_TOKENS)
            for (key, msg), answer in zip(ask, answers):
                template = clean_answer(answer)
                tkey = template_key(template)
                usable = any(t != WILDCARD for t in tkey.split()) and _regex(tkey).fullmatch(key)
                if not usable:
                    self.fallbacks += 1
                    template, tkey, source = key, key, "fallback"
                else:
                    source = "llm"
                self._resolved[key] = self._add(template, tkey, source, fitting)

    def parse(self, messages: Sequence[str], fitting: bool = True) -> np.ndarray:
        """Template index (from 0) of each message. Distinct pre-processed messages are
        resolved in order of first appearance; the first message of each is the one the
        model sees."""
        s = pd.Series(list(messages), dtype=object).fillna("").astype(str)
        keys = s.map(mask_digits)
        codes, uniques = pd.factorize(keys, sort=False)
        first = pd.Series(np.arange(len(s))).groupby(codes).first().to_numpy()
        self._resolve(list(uniques), list(s.iloc[first]), fitting)
        idx = np.array([self._resolved[k] for k in uniques], dtype=np.int64)[codes] if len(s) else \
            np.zeros(0, dtype=np.int64)
        counts = np.bincount(idx, minlength=len(self.templates_))
        self.occurrences = np.r_[self.occurrences, np.zeros(len(self.templates_) - len(self.occurrences), np.int64)] + counts
        return idx

    def templates(self) -> pd.DataFrame:
        """One row per event, like Drain's table: ``event`` (1, 2, ...), ``event_id`` (L1, L2,
        ...), ``template``, ``occurrences``, ``in_fit``, ``source`` (llm, fallback, or mask
        for the mask-only arm) and ``parser_version`` (``PARSER_VERSION``)."""
        n = len(self.templates_)
        return pd.DataFrame({
            "event": np.arange(1, n + 1), "event_id": [f"L{i + 1}" for i in range(n)],
            "template": self.templates_, "occurrences": self.occurrences[:n],
            "in_fit": self.in_fit, "source": self.sources, "parser_version": PARSER_VERSION,
        })


def parse_messages(messages: Sequence[str], model: Optional[ChatModel],
                   fit_mask: Optional[Sequence[bool]] = None) -> tuple[pd.Series, pd.DataFrame, LLMParser]:
    """Parse messages with the LLM parser, or with the mask-only arm when ``model`` is None.

    Returns (event number per message, from 1, as an int32 Series in input order; the
    templates table; the parser, for its ``fallbacks`` and its model's ``calls``). With
    ``fit_mask``, the masked messages are parsed first and fill the cache; the rest can
    only add templates.
    """
    messages = list(messages)
    parser = LLMParser(model)
    if fit_mask is None:
        events = parser.parse(messages)
    else:
        mask = np.asarray([bool(f) for f in fit_mask])
        if len(mask) != len(messages):
            raise ValueError("fit_mask needs one value per message")
        events = np.zeros(len(messages), dtype=np.int64)
        fit_idx, rest_idx = np.flatnonzero(mask), np.flatnonzero(~mask)
        events[fit_idx] = parser.parse([messages[i] for i in fit_idx], fitting=True)
        events[rest_idx] = parser.parse([messages[i] for i in rest_idx], fitting=False)
    return pd.Series(events + 1, name="event", dtype="int32"), parser.templates(), parser
