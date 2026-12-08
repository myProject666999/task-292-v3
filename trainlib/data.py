"""Deterministic data ordering and micro-batch planning.

The whole equivalence guarantee rests on one rule: for a given ``seed`` and
global batch geometry, optimizer step ``s`` always consumes the same
*canonical* sample positions, in the same order, on every rank and in every
configuration.  Configuration only changes how that fixed global list is
chopped into micro-batches and split across ranks.

Canonical positions are mapped to dataset indices through a seeded permutation
of each epoch.  The cursor is a single integer -- the number of canonical
samples consumed by *committed* optimizer steps -- and is stored in every
checkpoint, so resume never repeats or skips a committed sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

import torch
from torch.utils.data import Dataset, default_collate

from .config import TrainConfig


class CanonicalOrder:
    """Map a canonical global sample position to a ``dataset`` index.

    Epoch ``e`` uses permutation ``randperm(N)`` from a generator seeded with
    ``seed + e * EPOCH_STRIDE``.  The mapping is a pure function of
    ``(seed, N, position)`` and therefore identical across processes and
    configurations with the same seed.
    """

    EPOCH_STRIDE = 1_000_003

    def __init__(self, dataset: Any, seed: int):
        self.dataset = dataset
        self.seed = int(seed)
        self.n = len(dataset)  # type: ignore[arg-type]
        if self.n <= 0:
            raise ValueError("dataset must have at least one sample")
        self._perm_cache: dict[int, torch.Tensor] = {}

    def permutation(self, epoch: int) -> torch.Tensor:
        perm = self._perm_cache.get(epoch)
        if perm is None:
            g = torch.Generator()
            g.manual_seed((self.seed + epoch * self.EPOCH_STRIDE) & 0x7FFFFFFF)
            perm = torch.randperm(self.n, generator=g)
            self._perm_cache[epoch] = perm
        return perm

    def dataset_index(self, global_position: int) -> int:
        epoch = global_position // self.n
        within = global_position % self.n
        return int(self.permutation(epoch)[within])


@dataclass
class MicroBatch:
    """One micro-batch: the canonical global positions and fetched items."""

    global_positions: List[int]
    dataset_indices: List[int]
    items: List[Any]
    batch: Any


class DataPlanner:
    """Plan the micro-batches of one committed optimizer step for one rank."""

    def __init__(
        self,
        dataset: Any,
        config: TrainConfig,
        collate_fn: Optional[Callable[[List[Any]], Any]] = None,
    ):
        self.dataset = dataset
        self.cfg = config
        self.order = CanonicalOrder(dataset, config.seed)
        self.collate_fn = collate_fn or default_collate
        self.m = int(config.micro_batch_size)
        self.a = int(config.accumulation_steps)
        self.w = int(config.world_size)
        self.rank = int(config.rank)
        self.chunk_samples = self.m * self.a
        self.global_samples_per_step = self.w * self.chunk_samples

    def global_range(self, committed_step: int) -> tuple[int, int]:
        start = committed_step * self.global_samples_per_step
        return start, start + self.global_samples_per_step

    def microbatch_global_ranges(self, committed_step: int, rank: Optional[int] = None):
        """Yield ``(global_start, global_end)`` for this rank's micro-batches."""
        r = self.rank if rank is None else rank
        step_start, _ = self.global_range(committed_step)
        rank_start = step_start + r * self.chunk_samples
        for a in range(self.a):
            gs = rank_start + a * self.m
            yield gs, gs + self.m

    def build_microbatch(self, global_start: int, global_end: int) -> MicroBatch:
        positions = list(range(global_start, global_end))
        indices = [self.order.dataset_index(p) for p in positions]
        items = [self.dataset[i] for i in indices]  # type: ignore[index]
        batch = self.collate_fn(items)
        return MicroBatch(
            global_positions=positions,
            dataset_indices=indices,
            items=items,
            batch=batch,
        )

    def rank_microbatches(self, committed_step: int) -> List[MicroBatch]:
        return [
            self.build_microbatch(gs, ge)
            for gs, ge in self.microbatch_global_ranges(committed_step)
        ]


# ---------------------------------------------------------------------------
# Padding helpers for variable-length samples
# ---------------------------------------------------------------------------


def pad_1d_sequences(
    sequences: Sequence[torch.Tensor],
    pad_value: float = 0,
    fixed_length: Optional[int] = None,
) -> torch.Tensor:
    """Pad a list of 1-D integer/float tensors to ``[B, L]``.

    ``fixed_length`` pads (and truncates) to an explicit length so that every
    micro-batch has identical tensor shape regardless of which samples it
    contains -- this is what makes variable-length equivalence tight.  Without
    it, padding uses the longest sequence in the batch.
    """
    if len(sequences) == 0:
        raise ValueError("cannot pad an empty sequence list")
    max_len = fixed_length if fixed_length is not None else max(int(s.numel()) for s in sequences)
    out = torch.full((len(sequences), max_len), pad_value, dtype=sequences[0].dtype)
    for i, s in enumerate(sequences):
        L = min(int(s.numel()), max_len)
        out[i, :L] = s[:L]
    return out


def collate_variable_length_tokens(
    items: List[dict],
    pad_value: int = 0,
    fixed_length: Optional[int] = None,
    token_key: str = "tokens",
    length_key: str = "length",
    label_key: str = "label",
) -> dict:
    """Collate ``{"tokens": 1D LongTensor, "length": int, "label": int}`` items.

    Returns a dict with ``tokens`` ``[B, L]`` padded, ``lengths`` ``[B]`` and
    ``labels`` ``[B]``.  Missing keys are skipped.
    """
    tokens = [it[token_key] for it in items]
    batch: dict[str, Any] = {
        token_key: pad_1d_sequences(tokens, pad_value=pad_value, fixed_length=fixed_length),
    }
    if any(length_key in it for it in items):
        batch[length_key] = torch.tensor(
            [int(it[length_key]) for it in items], dtype=torch.long
        )
    if any(label_key in it for it in items):
        labels = [it[label_key] for it in items]
        batch[label_key] = torch.as_tensor(labels)
    # Carry through any extra keys that are already batched tensors.
    known = {token_key, length_key, label_key}
    extra_keys = set().union(*(set(it.keys()) for it in items)) - known
    for k in extra_keys:
        vals = [it[k] for it in items]
        if all(torch.is_tensor(v) for v in vals):
            try:
                batch[k] = default_collate(vals)
            except Exception:
                batch[k] = vals
        else:
            batch[k] = vals
    return batch
