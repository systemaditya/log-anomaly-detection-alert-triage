"""Raw log messages as vectors, for the parser-free transformer (evaluation protocol §6).

DeepLog and LogRobust read Drain events. The transformer instead reads each line's raw
message, as in NeuralLog (Le & Zhang, ASE 2021), in two steps:

1. ``message_text``: one fixed rule, the same for every dataset and split. Every token
   that contains a digit (block IDs, IP addresses, sizes, hex addresses, node names such
   as ``core.123``) is dropped, and the rest is lowercased. Nothing is learned, so unlike
   a parser this cannot be fitted to any split; words a parser would treat as variables
   (file names, user names) are kept.
2. ``MessageEncoder``: a pre-trained BERT reads each distinct message once and its last
   hidden states are averaged over the tokens (mean pooling). BERT stays frozen: it is
   never trained on our logs, so a message first seen in the test period still gets a
   vector, close to the vectors of messages with similar words.

``message_ids`` numbers the distinct messages from 1 (0 is padding), so a session
becomes a sequence of message numbers, exactly like the event numbers of a parser, and
``sequences.event_sequences`` and the LogRobust-style vector table apply unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_ENCODER = "bert-base-uncased"

_HAS_DIGIT = r"\S*\d\S*"


def message_text(content: pd.Series) -> pd.Series:
    """The text the transformer reads for each raw message: tokens with a digit dropped,
    the rest lowercased, single spaces. A message made only of such tokens (e.g. a
    register dump) becomes the empty string."""
    text = content.fillna("").astype(str).str.replace(_HAS_DIGIT, " ", regex=True)
    return text.str.split().str.join(" ").str.lower()


def message_ids(content: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """Number the distinct texts of ``content`` (after ``message_text``) from 1, in order
    of first appearance.

    Returns (one number per line, aligned with ``content``) and the texts as a Series
    indexed by number (index 1 is message 1), like a parser's template table.
    """
    codes, uniques = pd.factorize(message_text(content), sort=False)
    texts = pd.Series(np.asarray(uniques, dtype=object), index=np.arange(1, len(uniques) + 1), name="text")
    return (codes + 1).astype(np.int32), texts


def revision_from_cache_path(path) -> str:
    """The commit in a Hugging Face cache path (``.../snapshots/<commit>/config.json``),
    or "" if ``path`` is not such a path (e.g. a local folder or a cache miss)."""
    if not isinstance(path, (str, Path)):
        return ""
    parts = Path(path).parts
    return parts[-2] if len(parts) >= 3 and parts[-3] == "snapshots" else ""


def hub_revision(name: str) -> str:
    """The hub commit of the weights ``from_pretrained(name)`` just loaded, read from the
    local cache. transformers 5 no longer keeps it in ``model.config._commit_hash``,
    which is why notebooks 10 and 11 first logged ``revision unknown`` (protocol §9, D2)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        return revision_from_cache_path(try_to_load_from_cache(name, "config.json"))
    except Exception:
        return ""


class MessageEncoder:
    """Frozen BERT that turns texts into mean-pooled vectors.

    ``MessageEncoder.from_pretrained(name)`` downloads a model from the Hugging Face hub
    (needs ``pip install transformers``, preinstalled on Colab); passing a tokenizer and
    model directly is what the tests do.
    """

    def __init__(self, tokenizer, model, max_tokens: int = 64, device: Optional[str] = None,
                 name: str = "", revision: str = ""):
        import torch

        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.max_tokens = max_tokens
        self.name = name
        self.revision = revision  # the hub commit the weights came from, for the results' params

    @classmethod
    def from_pretrained(cls, name: str = DEFAULT_ENCODER, max_tokens: int = 64,
                        device: Optional[str] = None) -> "MessageEncoder":
        from transformers import AutoModel, AutoTokenizer

        model = AutoModel.from_pretrained(name)
        revision = getattr(model.config, "_commit_hash", None) or hub_revision(name)
        return cls(AutoTokenizer.from_pretrained(name), model, max_tokens, device, name, revision)

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        """One row per text, shape (len(texts), dim). Texts longer than ``max_tokens``
        word pieces are cut at the end."""
        import torch

        texts = [str(t) for t in texts]
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together
        with torch.no_grad():
            for start in range(0, len(order), batch_size):
                b = order[start : start + batch_size]
                enc = self.tokenizer([texts[i] for i in b], padding=True, truncation=True,
                                     max_length=self.max_tokens, return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                out[b] = pooled.float().cpu().numpy()
        return out

    def vector_table(self, texts: pd.Series, batch_size: int = 256) -> np.ndarray:
        """The model's input table: row ``i`` is the vector of message ``i`` (``texts`` as
        returned by :func:`message_ids`), row 0 is zeros (padding)."""
        table = np.zeros((int(texts.index.max()) + 1, self.dim), dtype=np.float32)
        table[texts.index.to_numpy()] = self.encode(texts.tolist(), batch_size)
        return table
