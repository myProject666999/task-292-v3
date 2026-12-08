"""Configuration for a trainlib run.

Every field that changes the *numerical experiment* is part of the config and
is persisted inside checkpoints so a restart can refuse (or at least loudly
flag) a mismatched configuration.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


def _default_threads() -> int:
    n = os.cpu_count() or 1
    return max(1, n)


@dataclass
class TrainConfig:
    """All knobs for :func:`trainlib.run`.

    The canonical amount of data consumed by one optimizer step is

        global_samples_per_step = world_size * accumulation_steps * micro_batch_size

    and the *same* canonical sequence of sample indices is used for every
    configuration with the same ``seed`` and the same value of that product.
    """

    # ---- experiment identity -------------------------------------------------
    seed: int = 1234
    #: Number of successfully applied optimizer steps.  Overflow-skipped
    #: half-precision attempts do not count and replay the same batch.
    steps: int = 500

    # ---- batch geometry ------------------------------------------------------
    #: Samples per micro-batch (the tensor shape the model actually sees).
    micro_batch_size: int = 1
    #: Micro-batches accumulated per rank per optimizer step.
    accumulation_steps: int = 8
    #: Number of gloo ranks (processes).  1 means in-process execution.
    world_size: int = 1

    # ---- precision -----------------------------------------------------------
    #: ``"fp32"`` (default, full precision) or ``"fp16"`` (CPU half precision
    #: with fp32 master parameters, dynamic loss scaling and overflow skip).
    precision: str = "fp32"
    loss_scale_init: float = 65536.0
    loss_scale_min: float = 1.0
    #: Upper bound for dynamic loss-scale growth (keeps the scale well inside
    #: float range on multi-day runs).
    loss_scale_max: float = 16_777_216.0  # 2**24
    #: Double the loss scale after this many consecutive non-overflow steps.
    loss_scale_growth_interval: int = 2000

    # ---- determinism / performance ------------------------------------------
    #: Pin torch/oneDNN threads per rank.  ``None`` -> ``cpu_count//world_size``
    #: (at least 1), which avoids 4 ranks x 8 threads oversubscription.
    threads_per_rank: Optional[int] = None
    #: Force deterministic PyTorch algorithms.  Reference models only use
    #: deterministic ops; caller models using non-deterministic ops may raise.
    deterministic: bool = True

    # ---- checkpointing --------------------------------------------------------
    checkpoint_dir: str = "checkpoints"
    #: Write a checkpoint every N successful optimizer steps.  ``0`` means
    #: only write at the end of the run.
    checkpoint_every_steps: int = 100
    #: Keep only the newest N complete checkpoints.
    keep_last_checkpoints: int = 3
    #: Automatically resume from the newest complete checkpoint in
    #: ``checkpoint_dir`` when starting.
    resume: bool = True

    # ---- failure detection (multi-rank) --------------------------------------
    gloo_timeout_sec: float = 20.0
    heartbeat_interval_sec: float = 1.0
    #: A rank whose heartbeat file is older than this is presumed killed.
    heartbeat_stale_sec: float = 8.0
    #: Root supervisor gives survivors this long to exit on their own.
    supervisor_grace_sec: float = 25.0

    # ---- observability -------------------------------------------------------
    #: Directory for progress/metrics/heartbeat/pid files.  Defaults to
    #: ``checkpoint_dir/_run``.
    run_dir: Optional[str] = None
    #: Optional JSONL metrics path (step timings, RSS, loss, ...).
    metrics_path: Optional[str] = None
    #: Human-readable run name used in log lines / pid files.
    run_name: str = "train"

    #: Optional gradient clipping by global norm (``None`` disables).
    grad_clip_norm: Optional[float] = None

    # -- internal / launcher-only fields (not part of the experiment hash) -----
    rank: int = field(default=0, metadata={"internal": True})
    master_port: int = field(default=0, metadata={"internal": True})
    worker_mode: bool = field(default=False, metadata={"internal": True})

    def resolved_threads(self) -> int:
        if self.threads_per_rank is not None:
            return max(1, int(self.threads_per_rank))
        return max(1, (_default_threads() + self.world_size - 1) // max(1, self.world_size))

    def global_batch_size(self) -> int:
        return (
            int(self.world_size)
            * int(self.accumulation_steps)
            * int(self.micro_batch_size)
        )

    def run_directory(self) -> str:
        return self.run_dir or os.path.join(self.checkpoint_dir, "_run")

    def validate(self) -> None:
        if self.steps < 1:
            raise ConfigurationError("steps must be >= 1")
        if self.micro_batch_size < 1:
            raise ConfigurationError("micro_batch_size must be >= 1")
        if self.accumulation_steps < 1:
            raise ConfigurationError("accumulation_steps must be >= 1")
        if self.world_size < 1:
            raise ConfigurationError("world_size must be >= 1")
        if self.precision not in ("fp32", "fp16"):
            raise ConfigurationError(f"precision must be 'fp32' or 'fp16', got {self.precision!r}")
        if self.keep_last_checkpoints < 1:
            raise ConfigurationError("keep_last_checkpoints must be >= 1")
        if self.checkpoint_every_steps < 0:
            raise ConfigurationError("checkpoint_every_steps must be >= 0")
        if self.heartbeat_stale_sec <= self.heartbeat_interval_sec:
            raise ConfigurationError(
                "heartbeat_stale_sec must be strictly greater than heartbeat_interval_sec"
            )
        if self.loss_scale_init < 1.0:
            raise ConfigurationError("loss_scale_init must be >= 1")

    def experiment_dict(self) -> Dict[str, Any]:
        """JSON-safe dict of the fields that define the numerical experiment."""
        out: Dict[str, Any] = {}
        for f in dataclasses.fields(self):
            if f.metadata.get("internal"):
                continue
            out[f.name] = getattr(self, f.name)
        return out

    def critical_identity(self) -> Dict[str, Any]:
        """Fields a restart must agree on for bit-exact replay."""
        keys = (
            "seed",
            "micro_batch_size",
            "accumulation_steps",
            "world_size",
            "precision",
            "threads_per_rank",
            "deterministic",
            "grad_clip_norm",
        )
        return {k: getattr(self, k) for k in keys}
