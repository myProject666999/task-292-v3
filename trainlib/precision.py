"""Half-precision (fp16) support for CPU.

The library uses the standard mixed-precision recipe that the overflow
requirement is phrased around:

* model parameters and optimizer state stay in **float32** (the caller's
  model/optimizer are used as-is);
* the forward pass runs under ``torch.autocast('cpu', dtype=torch.float16)``
  when ``precision='fp16'``, so matmuls/conv-like ops execute in half;
* the loss is multiplied by a dynamic *loss scale* before backward to keep
  small gradients from underflowing fp16;
* after the (possibly cross-rank reduced) gradients are ready we test
  finiteness.  If any loss/gradient is non-finite the whole optimizer step is
  skipped -- parameters and optimizer state are untouched -- the scale is
  halved, and training continues.  The overflow decision is collective so all
  ranks skip or apply the same step and stay in lockstep.

The scaler state (scale, growth counter, overflow count) is part of the
checkpoint so an fp16 run resumes with the same scale trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch


@dataclass
class LossScaler:
    """Dynamic loss scale with overflow back-off and growth."""

    init_scale: float = 65536.0
    min_scale: float = 1.0
    max_scale: float = 16_777_216.0
    growth_interval: int = 2000
    scale: float = 65536.0
    growth_tracker: int = 0
    overflow_count: int = 0

    def __post_init__(self) -> None:
        if self.scale == 65536.0 and self.init_scale != 65536.0:
            self.scale = float(self.init_scale)
        self.scale = min(float(self.scale), float(self.max_scale))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "scale": float(self.scale),
            "growth_tracker": int(self.growth_tracker),
            "overflow_count": int(self.overflow_count),
            "init_scale": float(self.init_scale),
            "min_scale": float(self.min_scale),
            "max_scale": float(self.max_scale),
            "growth_interval": int(self.growth_interval),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        self.scale = float(state.get("scale", self.init_scale))
        self.growth_tracker = int(state.get("growth_tracker", 0))
        self.overflow_count = int(state.get("overflow_count", 0))
        self.init_scale = float(state.get("init_scale", self.init_scale))
        self.min_scale = float(state.get("min_scale", self.min_scale))
        self.max_scale = float(state.get("max_scale", self.max_scale))
        self.growth_interval = int(state.get("growth_interval", self.growth_interval))

    def note_overflow(self) -> float:
        """Call after a globally-detected overflow; returns the new scale."""
        self.overflow_count += 1
        self.growth_tracker = 0
        self.scale = max(float(self.min_scale), self.scale * 0.5)
        return self.scale

    def note_success(self) -> float:
        """Call after a clean step; grow the scale periodically."""
        self.growth_tracker += 1
        if self.growth_tracker >= self.growth_interval:
            self.growth_tracker = 0
            self.scale = min(float(self.max_scale), self.scale * 2.0)
        return self.scale


def autocast_fp16(enabled: bool):
    """Context manager enabling CPU fp16 autocast when requested."""
    if not enabled:
        return _nullcontext()
    return torch.autocast(device_type="cpu", dtype=torch.float16)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def grads_are_finite(model: torch.nn.Module) -> bool:
    for p in model.parameters():
        g = p.grad
        if g is not None and not torch.isfinite(g).all():
            return False
    return True


def unscale_gradients(model: torch.nn.Module, scale: float) -> None:
    """Divide every gradient by the loss scale in place."""
    if scale == 1.0:
        return
    inv = 1.0 / float(scale)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(inv)


def clip_gradients_norm(model: torch.nn.Module, max_norm: float) -> float:
    """Clip total gradient norm; returns the pre-clip global norm."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    norms = [torch.linalg.vector_norm(p.grad.detach(), ord=2) for p in params]
    total = torch.linalg.vector_norm(torch.stack(norms), ord=2)
    total_f = float(total.item())
    if max_norm is not None and max_norm > 0 and total_f > max_norm:
        coef = float(max_norm) / (total_f + 1e-12)
        for p in params:
            p.grad.mul_(coef)
    return total_f
