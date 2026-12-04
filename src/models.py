"""Model definitions.

Model 1 - TextCNN (Kim, 2014): trainable embeddings (random init), parallel 1-D convolutions with
          widths 3/4/5, max-over-time pooling, dropout and a 2-way linear classifier (cross-entropy).
Model 2 - MLP over TF-IDF: 2-3 fully-connected hidden layers with BatchNorm, ReLU and dropout,
          followed by a single sigmoid output unit (binary cross-entropy).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import PAD


class TextCNN(nn.Module):
    """Kim (2014)-style TextCNN: random embeddings, parallel 1-D convolutions (widths 3/4/5),
    max pooling over time, dropout and a 2-class linear output."""
    def __init__(self, vocab_size: int, embed_dim: int = 128, num_filters: int = 100,
                 kernel_sizes=(3, 4, 5), dropout: float = 0.5, num_classes: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a (batch, length) tensor of token ids to (batch, 2) class logits."""
        e = self.embedding(x).transpose(1, 2)                       # (B, E, L)
        pooled = [F.relu(conv(e)).amax(dim=2) for conv in self.convs]  # each (B, F)
        h = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(h)                                            # (B, 2) logits


class TfidfMLP(nn.Module):
    """MLP on TF-IDF vectors: hidden layers of Linear, BatchNorm, ReLU and dropout, then one logit."""
    def __init__(self, input_dim: int, hidden_dims=(512, 128), dropout: float = 0.5):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.hidden = nn.Sequential(*layers)
        self.out = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a (batch, features) TF-IDF tensor to one logit per review."""
        return self.out(self.hidden(x)).squeeze(-1)  # (B,) logit; sigmoid applied in loss / predict


def count_params(model: nn.Module) -> int:
    """Return the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
