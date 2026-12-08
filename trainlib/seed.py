"""Deterministic seed management.

The library seeds every RNG it can reach at worker start so that every rank
builds an identically initialized model and the data order is a pure function
of the seed.  RNG states are also persisted in checkpoints and restored on
resume (including Python's ``random`` and, when importable, NumPy).
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional

import torch


def seed_everything(seed: int, deterministic: bool = True, threads: Optional[int] = None) -> None:
    """Seed Python, Torch and (if present) NumPy; configure determinism/threads."""
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    # CPU-only build: no CUDA seeds needed, but set them defensively.
    if torch.cuda.is_available():  # pragma: no cover - this task is CPU-only
        torch.cuda.manual_seed_all(int(seed))
    try:
        import numpy as np  # type: ignore

        np.random.seed(int(seed) % (2**32))
    except Exception:
        pass

    if threads is not None:
        torch.set_num_threads(max(1, int(threads)))
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # Older torch builds / unusual backends may reject the flag; the
            # reference workloads only use deterministic CPU ops regardless.
            pass


def capture_rng_state() -> Dict[str, Any]:
    """Snapshot all supported RNG states (checkpoint payload)."""
    state: Dict[str, Any] = {
        "torch": torch.random.get_rng_state(),
        "python": random.getstate(),
    }
    try:
        import numpy as np  # type: ignore

        state["numpy"] = np.random.get_state()
    except Exception:
        state["numpy"] = None
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """Restore a state produced by :func:`capture_rng_state`."""
    if not state:
        return
    t = state.get("torch")
    if t is not None:
        torch.random.set_rng_state(t)
    py = state.get("python")
    if py is not None:
        random.setstate(py)
    np_state = state.get("numpy")
    if np_state is not None:
        try:
            import numpy as np  # type: ignore

            np.random.set_state(np_state)
        except Exception:
            pass
