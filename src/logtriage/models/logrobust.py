"""LogRobust (Zhang et al., ESEC/FSE 2019) in PyTorch.

Each session is a sequence of event numbers. Every event is replaced by the semantic
vector of its template (see ``logtriage.semantic``), a bidirectional LSTM reads the
sequence forwards and backwards, an attention layer weighs every position, and a
linear layer gives P(anomaly) for the whole session.

Unlike DeepLog, LogRobust is supervised: it trains on normal *and* anomalous sessions.
Its robustness comes from the vectors: a new or reworded template gets a vector close
to similar known templates, so the model reacts to what an event says rather than to
its ID. To evaluate on altered logs, pass a new vector table to :meth:`detect`.

Speed trick (as in our DeepLog): training runs on unique (sequence, label) pairs,
sampled in proportion to how often each occurs, which matches training on every
session at a fraction of the cost.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class AttentionBiLSTM(nn.Module):
    """Bi-LSTM over a sequence of vectors, attention pooling, then 2-class output."""

    def __init__(self, input_dim: int, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(2 * hidden, 2 * hidden), nn.Tanh(), nn.Linear(2 * hidden, 1, bias=False)
        )
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, time, dim) padded vectors; lengths: (batch,) real lengths.

        Returns (logits of shape (batch, 2), attention weights of shape (batch, time)).
        """
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        scores = self.attention(h).squeeze(-1)
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths.to(x.device)[:, None]
        alpha = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
        context = (alpha.unsqueeze(-1) * h).sum(dim=1)
        return self.out(context), alpha


@dataclass
class LogRobustConfig:
    hidden: int = 128
    layers: int = 2
    epochs: int = 10
    steps_per_epoch: int = 300
    batch_size: int = 256
    lr: float = 1e-3
    anomaly_weight: float = 1.0  # >1 makes missing an anomaly cost more than a false alarm
    threshold: float = 0.5       # flag a session if P(anomaly) >= threshold
    max_len: Optional[int] = None  # keep only the last max_len events (None = all)
    grad_clip: Optional[float] = None  # clip the gradient norm to this before each step (None = off)
    seed: int = 0


class LogRobust:
    """``vectors``: array of shape (n_events + 1, dim). Row ``e`` is the vector of event
    number ``e``; row 0 is padding and should be zeros (event numbers start at 1)."""

    config_class = LogRobustConfig

    def __init__(self, vectors: np.ndarray, config: Optional[LogRobustConfig] = None,
                 device: Optional[str] = None):
        self.config = config or self.config_class()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vectors = torch.as_tensor(np.asarray(vectors, dtype=np.float32), device=self.device)
        self.model: Optional[AttentionBiLSTM] = None

    # ------------------------------------------------------------------ helpers
    def _network(self) -> nn.Module:
        """The network trained by :meth:`fit`; subclasses swap it (see ``models.transformer``)."""
        c = self.config
        return AttentionBiLSTM(self.vectors.shape[1], c.hidden, c.layers)

    def _clip(self, seq: Sequence[int]) -> np.ndarray:
        seq = np.asarray(seq, dtype=np.int64)
        m = self.config.max_len
        return seq[-m:] if m else seq

    def _batch(self, seqs: list[np.ndarray], vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = torch.tensor([len(s) for s in seqs])
        idx = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
        for i, s in enumerate(seqs):
            idx[i, : len(s)] = torch.from_numpy(s)
        return vectors[idx.to(self.device)], lengths

    def _check(self, seqs: list[np.ndarray], vectors: torch.Tensor) -> None:
        top = max(int(s.max()) for s in seqs if len(s))
        if top >= len(vectors):
            raise ValueError(f"event {top} has no vector: the vector table has rows 0..{len(vectors) - 1}")
        if any(len(s) == 0 for s in seqs):
            raise ValueError("empty sequences are not allowed")

    # ------------------------------------------------------------------ training
    def fit(self, sequences: Sequence[Sequence[int]], labels: Sequence[int], verbose: bool = True) -> "LogRobust":
        c = self.config
        torch.manual_seed(c.seed)
        np.random.seed(c.seed)
        pairs = Counter((tuple(self._clip(s).tolist()), int(y)) for s, y in zip(sequences, labels))
        seqs = [np.asarray(k[0], dtype=np.int64) for k in pairs]
        ys = torch.tensor([k[1] for k in pairs])
        freq = torch.tensor(list(pairs.values()), dtype=torch.float64)
        self._check(seqs, self.vectors)
        if verbose:
            n_anom = int(freq[ys == 1].sum())
            print(f"{int(freq.sum()):,} training sessions ({n_anom:,} anomalous), "
                  f"{len(seqs):,} unique sequences, vectors {tuple(self.vectors.shape)}")

        self.model = self._network().to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=c.lr)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, c.anomaly_weight], device=self.device))
        gen = torch.Generator().manual_seed(c.seed)
        self.model.train()
        for epoch in range(c.epochs):
            idx = torch.multinomial(freq, c.steps_per_epoch * c.batch_size, replacement=True, generator=gen)
            total, clipped = 0.0, 0
            for step in range(c.steps_per_epoch):
                b = idx[step * c.batch_size : (step + 1) * c.batch_size].tolist()
                x, lengths = self._batch([seqs[i] for i in b], self.vectors)
                logits, _ = self.model(x, lengths)
                loss = loss_fn(logits, ys[b].to(self.device))
                opt.zero_grad()
                loss.backward()
                if c.grad_clip:
                    norm = float(nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip))
                    clipped += norm > c.grad_clip
                opt.step()
                total += loss.item()
            if verbose:
                note = f"  ({clipped} of {c.steps_per_epoch} steps clipped)" if c.grad_clip else ""
                print(f"epoch {epoch + 1}/{c.epochs}  loss {total / c.steps_per_epoch:.4f}{note}")
        return self

    # ------------------------------------------------------------------ prediction
    @torch.no_grad()
    def detect(self, sequences: Sequence[Sequence[int]], vectors: Optional[np.ndarray] = None,
               batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Return (anomaly flag, P(anomaly)) per session.

        ``vectors`` replaces the vector table for this call only, e.g. one that also
        covers new or altered templates in a robustness test.
        """
        if self.model is None:
            raise RuntimeError("call fit() first")
        table = self.vectors if vectors is None else torch.as_tensor(
            np.asarray(vectors, dtype=np.float32), device=self.device)
        clipped = [tuple(self._clip(s).tolist()) for s in sequences]
        uniq = list(dict.fromkeys(clipped))
        pos = {s: i for i, s in enumerate(uniq)}
        arrays = [np.asarray(s, dtype=np.int64) for s in uniq]
        self._check(arrays, table)
        order = sorted(range(len(arrays)), key=lambda i: len(arrays[i]))  # similar lengths together
        probs = np.zeros(len(arrays), dtype=np.float32)
        self.model.eval()
        for start in range(0, len(order), batch_size):
            b = order[start : start + batch_size]
            x, lengths = self._batch([arrays[i] for i in b], table)
            logits, _ = self.model(x, lengths)
            probs[b] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        scores = probs[[pos[s] for s in clipped]]
        return scores >= self.config.threshold, scores

    @torch.no_grad()
    def explain(self, sequence: Sequence[int]) -> tuple[float, np.ndarray]:
        """P(anomaly) for one session and the attention weight of each of its events,
        i.e. how much each position counted towards the decision."""
        self.model.eval()
        seq = self._clip(sequence)
        x, lengths = self._batch([seq], self.vectors)
        logits, alpha = self.model(x, lengths)
        return float(torch.softmax(logits, dim=1)[0, 1]), alpha[0, : len(seq)].cpu().numpy()

    # ------------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        torch.save({"config": asdict(self.config), "vectors": self.vectors.cpu().numpy(),
                    "state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "LogRobust":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(ckpt["vectors"], cls.config_class(**ckpt["config"]), device)
        obj.model = obj._network().to(obj.device)
        obj.model.load_state_dict(ckpt["state"])
        return obj
