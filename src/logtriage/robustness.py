"""Altered test logs for the robustness test (RQ1 and RQ2), as declared in protocol §6.

LogRobust (Zhang et al., ESEC/FSE 2019) showed that log statements change as software
evolves, and that a detector trained on the old statements can fail on the new ones. The
protocol tests this on our splits: a fixed share of the **test** lines (5%, 10% and 20%)
is altered, the trained models are scored again with the decision settings they chose on
the clean validation split, and the F1 drop from the clean test set is reported. Train
and val are never altered, and nothing is retrained or re-tuned.

Each altered line gets one of four alterations, drawn with equal probability:

- ``insert``: a word is inserted at a random position of the message;
- ``delete``: a random word is removed;
- ``replace``: a random word is replaced by another word;
- ``shuffle``: the line swaps places with the next line of its session or window (the
  last line swaps with the one before it); its text is unchanged.

A *word* is a whitespace token with no digit, so identifiers, numbers and addresses are
never the token that is deleted or replaced. Inserted and replacing words come from the
dataset's vocabulary: the words of the templates Drain learned from training lines
(``word_vocabulary``). An alteration that cannot change its line (a delete on a line with
fewer than two tokens or no word, a replace on a line with no word or onto the same word,
a shuffle in a one-line session) becomes an ``insert``, so exactly the declared share of
lines is altered.

``plan_alterations`` draws everything once, from one seed, for every line of the scored
test units, and ranks the lines in a random order; rate *r* alters the first
``round(r * n)`` lines of that order. The 5% lines are therefore among the 10% lines, and
those among the 20%, each with the same alteration, so the three rates differ only in how
many lines are altered. Every parser and detector reads the same altered logs, so their
drops are paired.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from logtriage.bootstrap import METRICS
from logtriage.semantic import template_words

RATES = (0.05, 0.10, 0.20)
KINDS = ("insert", "delete", "replace", "shuffle")
ALTER_SEED = 0


def _is_word(token: str) -> bool:
    return not any(ch.isdigit() for ch in token)


def word_vocabulary(templates: Iterable[str]) -> list[str]:
    """The words inserted or swapped in: every word (``semantic.template_words``) of the
    given templates, sorted. Pass the templates Drain learned from training lines."""
    return sorted({w for t in templates for w in template_words(str(t))})


def plan_alterations(lengths: Sequence[int], vocab: Sequence[str], seed: int = ALTER_SEED) -> pd.DataFrame:
    """One row per line of the scored test units (``lengths`` holds each unit's number of
    lines): ``unit`` and ``pos`` locate it, ``rank`` is its place in the random order of
    alteration, and ``kind``, ``word`` and ``u`` (a number in [0, 1) that picks the position
    or token) say how it is altered once its rank is reached."""
    if not len(vocab):
        raise ValueError("the vocabulary is empty")
    lengths = np.asarray(lengths, dtype=np.int64)
    n = int(lengths.sum())
    rng = np.random.default_rng(seed)
    rank = np.empty(n, dtype=np.int64)
    rank[rng.permutation(n)] = np.arange(n)
    kind = rng.integers(0, len(KINDS), n)
    word = rng.integers(0, len(vocab), n)
    u = rng.random(n)
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return pd.DataFrame({
        "unit": np.repeat(np.arange(len(lengths)), lengths),
        "pos": np.arange(n) - starts,
        "rank": rank,
        "kind": np.asarray(KINDS, dtype=object)[kind],
        "word": np.asarray(list(vocab), dtype=object)[word],
        "u": u,
    })


def n_altered(n_lines: int, rate: float) -> int:
    """How many of ``n_lines`` lines rate ``rate`` alters."""
    return int(round(rate * n_lines))


def alter_message(message: str, kind: str, word: str, u: float) -> tuple[str, str]:
    """The altered message and the alteration actually made (``kind``, or ``insert`` where
    ``kind`` cannot change this line). ``shuffle`` is handled by ``alter_test``, which
    moves the line instead; passed here it inserts, as for a one-line unit."""
    tokens = str(message).split()
    words = [i for i, t in enumerate(tokens) if _is_word(t)]
    if kind == "delete" and words and len(tokens) > 1:
        del tokens[words[int(u * len(words))]]
        return " ".join(tokens), "delete"
    if kind == "replace" and words:
        i = words[int(u * len(words))]
        if tokens[i] != word:
            tokens[i] = word
            return " ".join(tokens), "replace"
    tokens.insert(int(u * (len(tokens) + 1)), word)
    return " ".join(tokens), "insert"


@dataclass
class AlteredTest:
    """The scored test units after one rate's alterations.

    ``texts[k][p]`` is the (possibly altered) message of line ``p`` of unit ``k``, in its
    original position; ``changed[k][p]`` says whether that text was altered; ``order[k]``
    lists the original positions in the order the unit now reads them (shuffles)."""

    texts: list[list[str]]
    changed: list[np.ndarray]
    order: list[np.ndarray]
    rate: float
    n_lines: int
    n_altered: int
    kinds: Counter = field(default_factory=Counter)

    def new_texts(self) -> list[str]:
        """The distinct altered texts, in order of first appearance: what a parser or the
        message encoder has to read beyond the clean log."""
        seen = {}
        for texts, changed in zip(self.texts, self.changed):
            for p in np.flatnonzero(changed):
                seen.setdefault(texts[p], None)
        return list(seen)

    def sequences(self, clean: Sequence[Sequence[int]], event_of: Mapping[str, int]) -> list[list[int]]:
        """Event sequences of the altered units: an unchanged line keeps its clean event,
        an altered one gets ``event_of[text]``, and the lines follow ``order``."""
        out = []
        for seq, texts, changed, order in zip(clean, self.texts, self.changed, self.order):
            if len(seq) != len(texts):
                raise ValueError("the clean sequences do not match the altered units")
            events = [event_of[texts[p]] if changed[p] else int(seq[p]) for p in range(len(seq))]
            out.append([events[p] for p in order])
        return out

    def summary(self) -> dict:
        return {"rate": self.rate, "lines": self.n_lines, "altered": self.n_altered,
                **{k: self.kinds.get(k, 0) for k in KINDS},
                "units_altered": int(sum(c.any() or (o != np.arange(len(o))).any()
                                         for c, o in zip(self.changed, self.order)))}


def alter_test(messages: Sequence[Sequence[str]], plan: pd.DataFrame, rate: float) -> AlteredTest:
    """Apply the first ``n_altered`` rows of ``plan`` (by ``rank``) to ``messages``, one list
    of messages per scored test unit, in the units' and lines' order of ``plan``."""
    lengths = [len(m) for m in messages]
    if len(plan) != sum(lengths):
        raise ValueError("the plan does not match the messages")
    k = n_altered(len(plan), rate)
    texts = [list(map(str, m)) for m in messages]
    changed = [np.zeros(n, dtype=bool) for n in lengths]
    order = [np.arange(n) for n in lengths]
    kinds: Counter = Counter()
    chosen = plan[plan["rank"] < k].sort_values(["unit", "pos"])
    for unit, pos, kind, word, u in chosen[["unit", "pos", "kind", "word", "u"]].itertuples(index=False):
        n = lengths[unit]
        if kind == "shuffle" and n > 1:
            o = order[unit]
            i = int(np.flatnonzero(o == pos)[0])
            j = i + 1 if i + 1 < n else i - 1
            o[i], o[j] = o[j], o[i]
            kinds["shuffle"] += 1
            continue
        texts[unit][pos], made = alter_message(texts[unit][pos], kind, word, u)
        changed[unit][pos] = True
        kinds[made] += 1
    return AlteredTest(texts, changed, order, rate, len(plan), k, kinds)


def extend_table(table: np.ndarray, rows: Mapping[int, np.ndarray]) -> np.ndarray:
    """A vector table (row = event number) grown to hold ``rows``, new events numbered past
    the end of ``table``. Existing rows are never changed."""
    if any(e < len(table) for e in rows):
        raise ValueError("new rows must not overwrite events the model was trained or scored with")
    top = max(rows, default=len(table) - 1)
    out = np.zeros((max(len(table), top + 1), table.shape[1]), dtype=np.float32)
    out[: len(table)] = table
    for e, v in rows.items():
        out[e] = v
    return out


def metric_drop(point_altered: pd.Series, boot_altered: pd.DataFrame,
                point_clean: pd.Series, boot_clean: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Altered minus clean, as a point estimate and per bootstrap resample. Both must come
    from the same resamples (the same test units and labels); the result keeps their
    ``resample_key``, so drops of two models can go to ``paired_difference`` in turn."""
    key = boot_altered.attrs.get("resample_key")
    if key is None or key != boot_clean.attrs.get("resample_key"):
        raise ValueError("the altered and clean scores were not bootstrapped on the same resamples")
    boot = boot_altered[list(METRICS)] - boot_clean[list(METRICS)]
    boot.attrs["resample_key"] = key
    return (point_altered - point_clean)[list(METRICS)], boot
