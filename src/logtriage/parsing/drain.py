"""Drain log parser (He et al., ICWS 2017), self-contained so it runs anywhere.

Drain turns raw messages into event templates, e.g.

    "PacketResponder 1 for block blk_388 terminating"  ->  "PacketResponder <*> for block <*> terminating"

It walks a fixed-depth tree (message length, then the first few tokens) to a small
list of candidate clusters, and joins the most similar one if enough tokens match;
otherwise it starts a new cluster. Each cluster is one event type.

This follows the reference implementation in LogPAI's logparser, with the settings
the Loghub benchmark uses for HDFS (depth 4, similarity threshold 0.5).

To avoid leakage, learn the templates from training lines only and then
:meth:`Drain.freeze` them: later messages are matched to the frozen templates
without changing them, and a message that matches none starts a new event, as it
would in deployment (see ``fit_mask`` in :func:`parse_messages`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import pandas as pd

WILDCARD = "<*>"

# Regexes masked before parsing (Loghub benchmark settings).
HDFS_MASKS = [r"blk_-?\d+", r"(\d+\.){3}\d+(:\d+)?"]
BGL_MASKS = [r"core\.\d+"]


@dataclass
class _Cluster:
    template: list[str]
    cluster_id: int
    size: int = 0


@dataclass
class _Node:
    children: dict = field(default_factory=dict)
    clusters: list = field(default_factory=list)


def _has_digit(token: str) -> bool:
    return any(c.isdigit() for c in token)


class Drain:
    """Online Drain parser. Call :meth:`add` per message, or :meth:`parse` for a batch."""

    def __init__(
        self,
        masks: Sequence[str] = (),
        depth: int = 4,
        sim_threshold: float = 0.5,
        max_children: int = 100,
    ):
        if depth < 3:
            raise ValueError("depth must be at least 3")
        self.masks = [re.compile(m) for m in masks]
        self.tree_depth = depth - 2  # token levels below the length level
        self.sim_threshold = sim_threshold
        self.max_children = max_children
        self.root = _Node()
        self.clusters: list[_Cluster] = []
        self._cache: dict[str, int] = {}
        self.n_frozen = 0  # clusters below this index keep their template unchanged

    def preprocess(self, message: str) -> list[str]:
        for m in self.masks:
            message = m.sub(WILDCARD, message)
        return message.strip().split()

    def add(self, message: str) -> int:
        """Parse one message and return its cluster (event) index."""
        tokens = self.preprocess(message)
        key = " ".join(tokens)
        cid = self._cache.get(key)
        if cid is not None:
            # Identical masked text always lands in the same cluster.
            self.clusters[cid].size += 1
            return cid
        leaf = self._leaf(tokens)
        cluster = self._best_match(leaf.clusters, tokens)
        if cluster is None:
            cluster = _Cluster(template=list(tokens), cluster_id=len(self.clusters))
            self.clusters.append(cluster)
            leaf.clusters.append(cluster)
        elif cluster.cluster_id >= self.n_frozen:
            cluster.template = [
                t if t == tok else WILDCARD for t, tok in zip(cluster.template, tokens)
            ]
        cluster.size += 1
        self._cache[key] = cluster.cluster_id
        return cluster.cluster_id

    def freeze(self) -> "Drain":
        """Fix the templates learned so far. Later messages can still join these
        events but no longer turn their tokens into wildcards, so data parsed after
        this point cannot change how earlier (training) data was represented."""
        self.n_frozen = len(self.clusters)
        return self

    def _leaf(self, tokens: list[str]) -> _Node:
        node = self.root.children.setdefault(len(tokens), _Node())
        for token in tokens[: self.tree_depth]:
            k = WILDCARD if _has_digit(token) else token
            if k not in node.children:
                if len(node.children) >= self.max_children - 1 and k != WILDCARD:
                    k = WILDCARD  # tree is full at this level: share the wildcard branch
                node.children.setdefault(k, _Node())
            node = node.children[k]
        return node

    def _best_match(self, clusters: Iterable[_Cluster], tokens: list[str]) -> Optional[_Cluster]:
        best, best_sim, best_params = None, -1.0, -1
        n = len(tokens)
        for c in clusters:
            same = params = 0
            for t, tok in zip(c.template, tokens):
                if t == WILDCARD:
                    params += 1
                elif t == tok:
                    same += 1
            sim = same / n if n else 1.0
            if sim > best_sim or (sim == best_sim and params > best_params):
                best, best_sim, best_params = c, sim, params
        return best if best is not None and best_sim >= self.sim_threshold else None

    def parse(self, messages: Iterable[str]) -> list[int]:
        return [self.add(m) for m in messages]

    def templates(self) -> pd.DataFrame:
        """One row per event: ``event`` (1, 2, ... in order of first appearance),
        ``event_id`` (E1, E2, ...), ``template``, ``occurrences`` and ``in_fit``
        (True if the event was learned before :meth:`freeze`, or if never frozen)."""
        n_fit = self.n_frozen or len(self.clusters)
        return pd.DataFrame(
            {
                "event": [c.cluster_id + 1 for c in self.clusters],
                "event_id": [f"E{c.cluster_id + 1}" for c in self.clusters],
                "template": [" ".join(c.template) for c in self.clusters],
                "occurrences": [c.size for c in self.clusters],
                "in_fit": [c.cluster_id < n_fit for c in self.clusters],
            }
        )


def parse_messages(
    messages: Iterable[str], fit_mask: Optional[Sequence[bool]] = None, **drain_kwargs
) -> tuple[pd.Series, pd.DataFrame]:
    """Parse messages with Drain.

    With ``fit_mask`` (one bool per message), Drain first learns templates from the
    messages where it is True (e.g. the training period), freezes them, and only
    then parses the rest, so those messages cannot shape the learned templates.

    Returns (event number per message as an int32 Series, in the input order,
    templates table). Event numbers start at 1 so that 0 can mean "padding" in
    sequence models.
    """
    events, drain = parse_with_parser(messages, fit_mask, **drain_kwargs)
    return events, drain.templates()


def parse_with_parser(
    messages: Iterable[str], fit_mask: Optional[Sequence[bool]] = None, **drain_kwargs
) -> tuple[pd.Series, Drain]:
    """:func:`parse_messages`, returning the Drain parser itself instead of its templates
    table, so more messages can be parsed against the same state later (the robustness
    test, notebook 18)."""
    drain = Drain(**drain_kwargs)
    if fit_mask is None:
        events = drain.parse(messages)
    else:
        messages = list(messages)
        fit_mask = [bool(f) for f in fit_mask]
        if len(fit_mask) != len(messages):
            raise ValueError("fit_mask needs one value per message")
        events = [0] * len(messages)
        for i in (i for i, f in enumerate(fit_mask) if f):
            events[i] = drain.add(messages[i])
        drain.freeze()
        for i in (i for i, f in enumerate(fit_mask) if not f):
            events[i] = drain.add(messages[i])
    return pd.Series(events, name="event", dtype="int32") + 1, drain


def grouping_accuracy(predicted: Sequence, truth: Sequence) -> float:
    """Grouping Accuracy as defined in the Loghub benchmark (Zhu et al., ICSE-SEIP 2019).

    A message counts as correct only if its predicted group contains exactly the same
    messages as its ground-truth group.
    """
    df = pd.DataFrame({"pred": list(predicted), "truth": list(truth)})
    truth_sizes = df["truth"].value_counts()
    correct = 0
    for _, group in df.groupby("pred"):
        labels = group["truth"].unique()
        if len(labels) == 1 and truth_sizes[labels[0]] == len(group):
            correct += len(group)
    return correct / len(df) if len(df) else 0.0


def normalise_template(template: str) -> str:
    """Put a template in a form where parsers that mark variables differently compare
    equal: every token containing ``<*>`` (e.g. ``blk_<*>``, ``<*>,``) becomes ``<*>``,
    and runs of ``<*>`` collapse into one.

    Loghub's ground truth writes ``blk_<*>`` where Drain, after masking, writes ``<*>``;
    without this, parsing accuracy would count such lines wrong although both mark the
    same variable.
    """
    out: list[str] = []
    for token in template.split():
        token = WILDCARD if WILDCARD in token else token
        if not (token == WILDCARD and out and out[-1] == WILDCARD):
            out.append(token)
    return " ".join(out)


def parsing_accuracy(predicted: Sequence[str], truth: Sequence[str], normalise: bool = True) -> float:
    """Parsing Accuracy (Dai et al., TSE 2020; Loghub-2.0): the share of messages whose
    predicted template is exactly the ground-truth template.

    Stricter than grouping accuracy: a message is right only if its variables and
    constants are identified correctly, not just its group. With ``normalise``, both
    sides go through :func:`normalise_template` first.
    """
    if len(predicted) != len(truth):
        raise ValueError("need one predicted and one true template per message")
    f = normalise_template if normalise else (lambda t: " ".join(t.split()))
    correct = sum(f(p) == f(t) for p, t in zip(predicted, truth))
    return correct / len(truth) if len(truth) else 0.0
