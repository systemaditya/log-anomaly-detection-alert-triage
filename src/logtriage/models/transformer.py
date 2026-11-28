"""A compact transformer over BERT message vectors, the parser-free detector (RQ1).

The design follows NeuralLog (Le & Zhang, ASE 2021): every log line's raw message is
turned into a vector by a frozen, pre-trained BERT (see ``logtriage.messages``), and a
small transformer encoder reads a session's vectors and gives P(anomaly). No parser is
involved, so the model is not hurt by parsing errors such as Drain's merged templates
or BGL's over-split register dumps (protocol §8).

The network: a linear layer maps each 768-number BERT vector to ``d_model`` numbers,
sinusoidal position encodings mark the order of the lines, ``layers`` pre-norm
transformer encoder layers let every line attend to every other line, and attention
pooling (as in LogRobust) weighs the positions into one session vector for the 2-class
output. It is supervised, like LogRobust.

Training, prediction and saving are LogRobust's (``models.logrobust``): only the network
differs. Inputs are sequences of message numbers plus the vector table, so
:meth:`LogTransformer.detect` also takes a new table, e.g. for altered messages in the
robustness test, and :meth:`LogTransformer.explain` gives the pooling weight of each line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .logrobust import LogRobust


def sinusoidal_positions(length: int, dim: int, device=None) -> torch.Tensor:
    """The position encodings of Vaswani et al. (2017), shape (length, dim); they need no
    training and cover any length."""
    pos = torch.arange(length, dtype=torch.float32, device=device)[:, None]
    freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)[:, : dim // 2]
    return pe


class TransformerClassifier(nn.Module):
    """Projection, position encoding, transformer encoder, attention pooling, 2-class output."""

    def __init__(self, input_dim: int, d_model: int = 128, heads: int = 4, layers: int = 2,
                 ff_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.project = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.attention = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Linear(d_model, 1, bias=False))
        self.out = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, time, dim) padded vectors; lengths: (batch,) real lengths.

        Returns (logits of shape (batch, 2), pooling weights of shape (batch, time)).
        """
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths.to(x.device)[:, None]
        h = self.project(x) + sinusoidal_positions(x.size(1), self.d_model, x.device)
        h = self.norm(self.encoder(h, src_key_padding_mask=~mask))
        scores = self.attention(h).squeeze(-1)
        alpha = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
        context = (alpha.unsqueeze(-1) * h).sum(dim=1)
        return self.out(context), alpha


@dataclass
class TransformerConfig:
    d_model: int = 128
    heads: int = 4
    layers: int = 2
    ff_dim: int = 256
    dropout: float = 0.1
    epochs: int = 10
    steps_per_epoch: int = 300
    batch_size: int = 256
    lr: float = 5e-4
    anomaly_weight: float = 1.0  # >1 makes missing an anomaly cost more than a false alarm
    threshold: float = 0.5       # flag a session if P(anomaly) >= threshold
    max_len: Optional[int] = None  # keep only the last max_len lines (None = all)
    grad_clip: Optional[float] = None  # clip the gradient norm to this before each step (None = off)
    seed: int = 0


class LogTransformer(LogRobust):
    """``vectors``: array of shape (n_messages + 1, dim). Row ``m`` is the BERT vector of
    message number ``m`` (``messages.MessageEncoder.vector_table``); row 0 is padding."""

    config_class = TransformerConfig

    def _network(self) -> nn.Module:
        c = self.config
        return TransformerClassifier(self.vectors.shape[1], c.d_model, c.heads, c.layers, c.ff_dim, c.dropout)
