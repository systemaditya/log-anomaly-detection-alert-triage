"""DeepLog (Du et al., CCS 2017) in PyTorch: the execution-path model.

An LSTM learns which event usually comes next after the previous ``h`` events, using
normal sessions only. At test time a session is flagged as anomalous if any of its
events is not among the model's top ``g`` predictions for that position (h=10, g=9
in the paper). Events never seen in training are always anomalies.

Differences from the paper, kept small on purpose: events enter through a learned
embedding instead of one-hot vectors, and each session is left-padded so its first
events are checked too.

Speed trick: real logs repeat the same windows millions of times, so training and
prediction run on unique windows. Training draws batches from them in proportion to
how often each occurs, which matches training on every window at a fraction of the cost.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
from torch import nn

from logtriage.metrics import detection_metrics

PAD = 0


class Vocab:
    """Maps event numbers to model indices: 0 = padding, 1..K = events seen in
    training, K+1 = any event not seen in training."""

    def __init__(self, train_sequences: Iterable[Sequence[int]]):
        # int(): numpy event numbers (e.g. from Parquet) would make the saved vocab unloadable
        # with torch.load(weights_only=True)
        seen = sorted({int(e) for seq in train_sequences for e in seq})
        self.index = {e: i + 1 for i, e in enumerate(seen)}
        self.unknown = len(seen) + 1

    @property
    def size(self) -> int:
        return self.unknown + 1

    def encode(self, seq: Sequence[int]) -> np.ndarray:
        return np.fromiter((self.index.get(e, self.unknown) for e in seq), dtype=np.int32, count=len(seq))


def windows(encoded: Sequence[np.ndarray], h: int) -> tuple[np.ndarray, np.ndarray]:
    """All (previous ``h`` events, next event) pairs, one row per event.

    Returns an array of shape (n, h + 1), the last column being the event to predict,
    and the index of the session each row came from.
    """
    rows, owners = [], []
    for i, seq in enumerate(encoded):
        if len(seq) == 0:
            continue
        padded = np.concatenate([np.full(h, PAD, dtype=np.int32), seq])
        rows.append(np.lib.stride_tricks.sliding_window_view(padded, h + 1))
        owners.append(np.full(len(seq), i, dtype=np.int32))
    if not rows:
        return np.empty((0, h + 1), dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(rows), np.concatenate(owners)


class DeepLogLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.embed(x))
        return self.out(h[:, -1])


@dataclass
class DeepLogConfig:
    h: int = 10
    g: int = 9
    embed_dim: int = 32
    hidden: int = 64
    layers: int = 2
    epochs: int = 10
    steps_per_epoch: int = 500
    batch_size: int = 512
    lr: float = 1e-3
    seed: int = 0


def choose_g(ranks: np.ndarray, labels: np.ndarray, vocab_size: int, min_g: int = 1) -> tuple[int, dict[int, float]]:
    """Choose top-``g`` on validation by Rule D (evaluation protocol §3).

    ``ranks`` are worst ranks from ``DeepLog.score`` on the validation sessions. Returns
    the ``g >= min_g`` with the best F1 (ties go to the larger, stricter ``g``) and the
    validation F1 for every ``g`` from 1 to ``vocab_size``. With ``min_g=1`` this is the
    unconstrained choice logged as the sensitivity analysis.
    """
    f1_by_g = {g: detection_metrics(labels, ranks >= g)["f1"] for g in range(1, vocab_size + 1)}
    g = max(reversed(range(min_g, vocab_size + 1)), key=f1_by_g.get)
    return g, f1_by_g


class DeepLog:
    def __init__(self, config: Optional[DeepLogConfig] = None, device: Optional[str] = None):
        self.config = config or DeepLogConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab: Optional[Vocab] = None
        self.model: Optional[DeepLogLSTM] = None

    def fit(self, normal_sequences: Sequence[Sequence[int]], verbose: bool = True) -> "DeepLog":
        """Train on sessions believed to be normal."""
        c = self.config
        torch.manual_seed(c.seed)
        np.random.seed(c.seed)
        self.vocab = Vocab(normal_sequences)
        rows, _ = windows([self.vocab.encode(s) for s in normal_sequences], c.h)
        uniq, counts = np.unique(rows, axis=0, return_counts=True)
        if verbose:
            print(f"{len(rows):,} training windows, {len(uniq):,} unique, {self.vocab.size - 2} event types")
        x = torch.as_tensor(uniq[:, :-1]).long()
        y = torch.as_tensor(uniq[:, -1]).long()
        freq = torch.as_tensor(counts, dtype=torch.float64)

        self.model = DeepLogLSTM(self.vocab.size, c.embed_dim, c.hidden, c.layers).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=c.lr)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(c.seed)
        self.model.train()
        for epoch in range(c.epochs):
            idx = torch.multinomial(freq, c.steps_per_epoch * c.batch_size, replacement=True, generator=gen)
            total = 0.0
            for step in range(c.steps_per_epoch):
                b = idx[step * c.batch_size : (step + 1) * c.batch_size]
                loss = loss_fn(self.model(x[b].to(self.device)), y[b].to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
            if verbose:
                print(f"epoch {epoch + 1}/{c.epochs}  loss {total / c.steps_per_epoch:.4f}")
        return self

    def detect(self, sequences: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
        """Return (anomaly flag, anomaly score) per session.

        A session is flagged if any event falls outside the top ``g`` predictions. The
        score is the largest "surprise" in the session, 1 - P(actual next event), so it
        can be thresholded or used for precision-recall curves.
        """
        ranks, scores = self.score(sequences)
        return ranks >= self.config.g, scores

    @torch.no_grad()
    def score(self, sequences: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
        """Return (worst rank, surprise score) per session.

        The rank of an event is how many events the model found more likely than the
        one that actually came next (0 = its top guess). A session is flagged with
        top-``g`` checking exactly when its worst rank is ``>= g``, so ``g`` can be
        chosen on the validation split from one call to this method, with no retraining.
        Events never seen in training get the largest rank, so every ``g`` flags them.
        """
        if self.model is None:
            raise RuntimeError("call fit() first")
        self.model.eval()
        rows, owners = windows([self.vocab.encode(s) for s in sequences], self.config.h)
        uniq, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        rank = np.zeros(len(uniq), dtype=np.int64)
        surprise = np.zeros(len(uniq), dtype=np.float32)
        for start in range(0, len(uniq), 8192):
            batch = torch.as_tensor(uniq[start : start + 8192], device=self.device).long()
            probs = torch.softmax(self.model(batch[:, :-1]), dim=1)
            target = batch[:, -1]
            p_target = probs.gather(1, target[:, None])
            r = (probs > p_target).sum(dim=1)
            r[target == self.vocab.unknown] = self.vocab.size
            rank[start : start + len(batch)] = r.cpu().numpy()
            surprise[start : start + len(batch)] = (1 - p_target.squeeze(1)).cpu().numpy()

        ranks = np.zeros(len(sequences), dtype=np.int64)
        scores = np.zeros(len(sequences), dtype=np.float32)
        np.maximum.at(ranks, owners, rank[inverse])
        np.maximum.at(scores, owners, surprise[inverse])
        return ranks, scores

    def save(self, path: str) -> None:
        torch.save(
            {"config": asdict(self.config), "vocab": self.vocab.index, "state": self.model.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "DeepLog":
        # weights_only=False: models saved before Vocab stored plain ints (notebook 06's
        # first BGL run) hold numpy event numbers in their vocab
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(DeepLogConfig(**ckpt["config"]), device)
        obj.vocab = Vocab([])
        obj.vocab.index = ckpt["vocab"]
        obj.vocab.unknown = len(obj.vocab.index) + 1
        c = obj.config
        obj.model = DeepLogLSTM(obj.vocab.size, c.embed_dim, c.hidden, c.layers).to(obj.device)
        obj.model.load_state_dict(ckpt["state"])
        return obj
