"""Deterministic reference models / datasets for the trainlib verification suite.

Everything here is designed to be:

* fully deterministic given a seed (data tensors are precomputed with a
  dedicated ``torch.Generator``; model constructors re-seed the global RNG so
  every fresh process builds bit-identical weights);
* small enough that the whole matrix runs in minutes on CPU;
* representative of the shapes the promises care about (plain fixed-shape
  classification and variable-length padded sequences with a mask).

The acceptance team can swap in their own model/dataset through the same
``trainlib.run(model, dataset, optimizer, config, loss_fn=..., collate_fn=...)``
API; these are only the library's own proof workloads.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from trainlib.data import collate_variable_length_tokens

# ---------------------------------------------------------------------------
# Fixed-length synthetic classification
# ---------------------------------------------------------------------------


class SynthClsDataset(Dataset):
    """``(x[dim], y)`` classification data, precomputed from a seeded generator."""

    def __init__(
        self,
        n: int = 1024,
        dim: int = 16,
        classes: int = 4,
        seed: int = 2024,
        poison: Optional[Tuple[int, float]] = None,
    ):
        g = torch.Generator().manual_seed(seed)
        self.X = torch.randn(n, dim, generator=g)
        w_true = torch.randn(dim, classes, generator=g) * 0.8
        self.y = (self.X @ w_true).argmax(dim=1)
        if poison is not None:
            idx, scale = poison
            self.X[int(idx)] = self.X[int(idx)] * float(scale)
        self.n = n
        self.dim = dim
        self.classes = classes

    def __len__(self) -> int:
        return int(self.y.numel())

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        return self.X[i], int(self.y[i])


class SmallMLP(nn.Module):
    """Two hidden layers; deterministic init from the global RNG after seeding."""

    def __init__(self, dim: int = 16, hidden: int = 64, classes: int = 4, seed: int = 1234):
        super().__init__()
        torch.manual_seed(int(seed))
        self.f1 = nn.Linear(dim, hidden)
        self.f2 = nn.Linear(hidden, hidden)
        self.f3 = nn.Linear(hidden, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.f1(x))
        h = F.relu(self.f2(h))
        return self.f3(h)


# ---------------------------------------------------------------------------
# Variable-length token sequences with padding + masked pooling
# ---------------------------------------------------------------------------

VAR_MAX_LEN = 12
VAR_VOCAB = 32


class VarLenDataset(Dataset):
    """Variable-length token sequences; labels are a deterministic function."""

    def __init__(self, n: int = 1024, vocab: int = VAR_VOCAB, max_len: int = VAR_MAX_LEN, seed: int = 2025):
        g = torch.Generator().manual_seed(seed)
        self.lengths = torch.randint(2, max_len + 1, (n,), generator=g)
        self.tokens = [
            torch.randint(0, vocab, (int(self.lengths[i]),), generator=g) for i in range(n)
        ]
        # Learnable deterministic label: sum of token ids mod classes.
        self.y = torch.tensor([int(t.sum().item()) % 4 for t in self.tokens], dtype=torch.long)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {
            "tokens": self.tokens[i],
            "length": int(self.lengths[i]),
            "label": int(self.y[i]),
        }


def varlen_collate(items):
    """Pad to the dataset-wide fixed length and return ``(model_input, target)``."""
    b = collate_variable_length_tokens(
        items, pad_value=0, fixed_length=VAR_MAX_LEN,
        token_key="tokens", length_key="length", label_key="label",
    )
    model_input = {"tokens": b["tokens"], "lengths": b["length"]}
    return model_input, b["label"]


class VarLenClassifier(nn.Module):
    def __init__(self, vocab: int = VAR_VOCAB, embed_dim: int = 16, classes: int = 4, seed: int = 1234):
        super().__init__()
        torch.manual_seed(int(seed))
        self.emb = nn.Embedding(vocab, embed_dim, padding_idx=0)
        self.fc = nn.Linear(embed_dim, classes)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = batch["tokens"]
        lengths = batch["lengths"]
        emb = self.emb(tokens)  # [B, L, D]
        mask = torch.arange(tokens.size(1), device=tokens.device)[None, :] < lengths[:, None]
        pooled = (emb * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1).float().clamp_min(1.0)
        return self.fc(pooled)


# ---------------------------------------------------------------------------
# Compute-heavy model for throughput / memory / checkpoint timing
# ---------------------------------------------------------------------------


class BigMLP(nn.Module):
    """Wider/deeper MLP so CPU GEMM compute dominates loop overhead."""

    def __init__(self, dim: int = 256, hidden: int = 1024, layers: int = 3, classes: int = 10, seed: int = 1234):
        super().__init__()
        torch.manual_seed(int(seed))
        mods = [nn.Linear(dim, hidden), nn.ReLU()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.ReLU()]
        mods += [nn.Linear(hidden, classes)]
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BigSynthDataset(Dataset):
    def __init__(self, n: int = 4096, dim: int = 256, classes: int = 10, seed: int = 3030):
        g = torch.Generator().manual_seed(seed)
        self.X = torch.randn(n, dim, generator=g)
        w = torch.randn(dim, classes, generator=g) * 0.5
        self.y = (self.X @ w).argmax(dim=1)

    def __len__(self):
        return int(self.y.numel())

    def __getitem__(self, i):
        return self.X[i], int(self.y[i])


def build_optimizer(model: nn.Module, kind: str = "sgd-mom", lr: float = 0.05) -> torch.optim.Optimizer:
    if kind == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr)
    if kind == "sgd-mom":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    if kind == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    raise ValueError(f"unknown optimizer kind {kind}")
