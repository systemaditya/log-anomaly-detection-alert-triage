"""Semantic vectors for log templates, as in LogRobust (Zhang et al., ESEC/FSE 2019).

Each template becomes one fixed-length vector in three steps:

1. split it into lowercase English words: variables (<*>) and punctuation are
   dropped, and joined names are split, e.g. "writeBlock" -> "write", "block" and
   "IOException" -> "io", "exception";
2. look up a pre-trained word vector (FastText) for every word;
3. average the word vectors, weighting each word by TF-IDF across the templates, so
   words shared by many templates ("block", "to") count less than distinctive ones
   ("exception", "timeout").

Templates with similar wording get similar vectors even when the parser gives them
different event numbers. That is what lets LogRobust cope with log statements that
change between software versions.

Differences from the paper, kept small on purpose: no stop-word list (TF-IDF already
down-weights common words, and a stop-word list would drop "not"), and vectors are
scaled to length 1.
"""

from __future__ import annotations

import io
import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Optional

import numpy as np

FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M-subword.vec.zip"

# Pieces of a joined name: "IOException" -> IO, Exception; "addStoredBlock" -> add, Stored, Block
_NAME_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")


def template_words(template: str) -> list[str]:
    """Lowercase English words in a template, in order. Single letters are dropped."""
    words = []
    for chunk in re.split(r"[^A-Za-z]+", template.replace("<*>", " ")):
        words += [w.lower() for w in _NAME_PART.findall(chunk) if len(w) > 1]
    return words


def load_word_vectors(path: str | Path, words: Optional[Iterable[str]] = None) -> dict[str, np.ndarray]:
    """Read a FastText ``.vec`` file (or the ``.vec.zip`` it is downloaded as).

    Only the vectors for ``words`` are kept, which keeps memory small; pass None to
    keep everything (several GB for the 1M-word file).
    """
    wanted = None if words is None else set(words)
    path = Path(path)
    if path.suffix == ".zip":
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.endswith(".vec"))
        handle = io.TextIOWrapper(zf.open(name), encoding="utf-8", errors="replace")
    else:
        handle = open(path, encoding="utf-8", errors="replace")
    vectors: dict[str, np.ndarray] = {}
    with handle as f:
        first = f.readline().split()
        if len(first) != 2:  # no "count dim" header line: rewind to treat it as data
            f.seek(0)
        for line in f:
            word, _, rest = line.rstrip().partition(" ")
            if wanted is None or word in wanted:
                vectors[word] = np.array(rest.split(), dtype=np.float32)
                if wanted is not None and len(vectors) == len(wanted):
                    break  # found them all
    return vectors


class TemplateEmbedder:
    """Turns templates into TF-IDF weighted averages of their word vectors.

    ``fit`` learns how common each word is across a set of templates (the IDF part);
    ``transform`` embeds any template, including ones not seen during ``fit``.
    """

    def __init__(self, word_vectors: Mapping[str, np.ndarray]):
        self.word_vectors = word_vectors
        self.dim = len(next(iter(word_vectors.values())))
        self.idf: dict[str, float] = {}
        self.n_templates = 0

    def fit(self, templates: Iterable[str]) -> "TemplateEmbedder":
        docs = [template_words(t) for t in templates]
        self.n_templates = len(docs)
        df = Counter(w for d in docs for w in set(d))
        # Smoothed IDF (as in scikit-learn): never zero, so no word is ignored entirely.
        self.idf = {w: math.log((1 + self.n_templates) / (1 + c)) + 1 for w, c in df.items()}
        return self

    def _idf(self, word: str) -> float:
        # A word not seen in fit() is treated as appearing in no template: maximum weight.
        return self.idf.get(word, math.log(1 + self.n_templates) + 1)

    def embed(self, template: str) -> np.ndarray:
        words = template_words(template)
        vec = np.zeros(self.dim, dtype=np.float32)
        for word, count in Counter(words).items():
            wv = self.word_vectors.get(word)
            if wv is not None:
                vec += (count / len(words)) * self._idf(word) * wv
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def transform(self, templates: Iterable[str]) -> np.ndarray:
        """One row per template, shape (n_templates, dim)."""
        return np.stack([self.embed(t) for t in templates])

    def missing_words(self, templates: Iterable[str]) -> list[str]:
        """Words in ``templates`` that have no word vector (they are ignored)."""
        return sorted({w for t in templates for w in template_words(t)} - set(self.word_vectors))
