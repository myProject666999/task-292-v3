"""The training loop engine.

One *committed step* consumes exactly
``world_size * accumulation_steps * micro_batch_size`` canonical samples.
Each rank consumes its contiguous chunk of ``accumulation_steps``
micro-batches; micro-batch gradients are accumulated in ``param.grad`` in
order (no extra accumulation buffer -- peak memory equals a single
micro-batch's).  After the micro-batch loop the per-rank gradients are combined
by :func:`deterministic_allreduce_sum_`; in fp16 mode an all-rank overflow
vote decides whether to apply or skip the step.

Checkpoints are taken only after a step is fully applied and contain the next
committed step index and the canonical sample cursor, so resume replays from
an exact boundary.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

from .checkpoint import CheckpointManager
from .config import TrainConfig
from .data import DataPlanner, MicroBatch
from .distributed import (
    HeartbeatWatchdog,
    allreduce_max_scalar_,
    barrier,
    deterministic_allreduce_grads_,
    fail_fast_on_peer_loss,
    is_distributed,
    is_peer_failure_error,
    init_process_group,
)
from .errors import ConfigurationError, TrainLibError
from .precision import (
    LossScaler,
    autocast_fp16,
    clip_gradients_norm,
    grads_are_finite,
    unscale_gradients,
)
from .seed import capture_rng_state, restore_rng_state, seed_everything


class Callback:
    """Base class for training callbacks; override only what you need."""

    def on_run_start(self, engine: "TrainingEngine") -> None: ...

    def on_resume(self, engine: "TrainingEngine", step: int) -> None: ...

    def on_step_begin(self, engine: "TrainingEngine", attempt: int) -> None: ...

    def on_microbatch(
        self, engine: "TrainingEngine", micro: MicroBatch, index: int, total: int
    ) -> None: ...

    def on_overflow(self, engine: "TrainingEngine", attempt: int, scale: float) -> None: ...

    def on_step_end(self, engine: "TrainingEngine", step: int, info: Dict[str, Any]) -> None: ...

    def on_checkpoint_begin(self, engine: "TrainingEngine", step: int) -> None: ...

    def on_checkpoint_end(
        self, engine: "TrainingEngine", step: int, path: Path, write_sec: float
    ) -> None: ...

    def on_run_end(self, engine: "TrainingEngine", result: Dict[str, Any]) -> None: ...


def default_loss_fn(outputs: torch.Tensor, targets: Any) -> torch.Tensor:
    if targets is None:
        raise ConfigurationError(
            "No loss_fn supplied and the collate batch has no target element; "
            "pass loss_fn(outputs, targets)."
        )
    return F.cross_entropy(outputs, targets)


def rss_kb() -> Optional[int]:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except Exception:
        return None
    return None


class TrainingEngine:
    """Runs the shared loop for one rank/process."""

    def __init__(
        self,
        cfg: TrainConfig,
        model: torch.nn.Module,
        dataset: Any,
        optimizer: torch.optim.Optimizer,
        loss_fn: Optional[Callable[[torch.Tensor, Any], torch.Tensor]] = None,
        collate_fn: Optional[Callable[[List[Any]], Any]] = None,
        callbacks: Optional[List[Callback]] = None,
        watchdog: Optional[HeartbeatWatchdog] = None,
    ):
        cfg.validate()
        self.cfg = cfg
        self.model = model
        self.dataset = dataset
        self.optimizer = optimizer
        self.loss_fn = loss_fn or default_loss_fn
        self.callbacks: List[Callback] = list(callbacks or [])
        self.watchdog = watchdog

        # Determinism + thread placement before any heavy compute.
        seed_everything(cfg.seed, cfg.deterministic, cfg.resolved_threads())
        if cfg.world_size > 1 and not is_distributed():
            init_process_group(cfg)

        self.run_dir = Path(cfg.run_directory())
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.run_dir / "progress.jsonl"
        self.metrics_path = Path(cfg.metrics_path) if cfg.metrics_path else self.run_dir / "metrics.jsonl"
        self._progress_f = open(self.progress_path, "a", encoding="utf-8", buffering=1)
        self._metrics_f = open(self.metrics_path, "a", encoding="utf-8", buffering=1)

        self.planner = DataPlanner(dataset, cfg, collate_fn)
        self.ckpts = CheckpointManager(cfg)
        self.scaler: Optional[LossScaler] = (
            LossScaler(
                init_scale=cfg.loss_scale_init,
                min_scale=cfg.loss_scale_min,
                max_scale=cfg.loss_scale_max,
                growth_interval=cfg.loss_scale_growth_interval,
            )
            if cfg.precision == "fp16"
            else None
        )

        # ``step`` is the number of canonical batch iterations already
        # consumed (== the cursor / checkpoint step).  ``committed`` is the
        # number of applied optimizer updates; they differ only when fp16
        # overflow steps were skipped (the batch is consumed but no update).
        self.step = 0
        self.committed = 0
        self.overflow_steps = 0
        self.total_attempts = 0
        self._resumed_from: Optional[int] = None
        self._closed = False

    # -- event logging --------------------------------------------------------
    def _emit(self, record: Dict[str, Any], progress: bool = True, metric: bool = False) -> None:
        # Only rank 0 records the shared JSONL files: this avoids interleaved
        # concurrent appends from four processes and gives the verification
        # driver one canonical event stream.  Per-rank detail lives in the
        # launcher's logs/rank<r>.log files.
        if self.cfg.rank != 0:
            return
        record.setdefault("wall", time.time())
        if progress:
            try:
                self._progress_f.write(json.dumps(record, sort_keys=True) + "\n")
                self._progress_f.flush()
                os.fsync(self._progress_f.fileno())
            except Exception:
                pass
        if metric:
            try:
                self._metrics_f.write(json.dumps(record, sort_keys=True) + "\n")
                self._metrics_f.flush()
            except Exception:
                pass

    def _fire(self, name: str, *args: Any, **kwargs: Any) -> None:
        # Call sites pass the engine as their first positional argument, so
        # just forward *args to the (bound) callback method.
        for cb in self.callbacks:
            fn = getattr(cb, name, None)
            if fn is None:
                continue
            try:
                fn(*args, **kwargs)
            except Exception as exc:  # a bad callback must not silently kill training
                print(f"[trainlib] callback {name} raised: {exc!r}", flush=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for f in (self._progress_f, self._metrics_f):
            try:
                f.close()
            except Exception:
                pass

    # -- checkpoint / resume --------------------------------------------------
    def _resume_if_any(self) -> None:
        payload = self.ckpts.load_latest()
        if payload is None:
            self._emit({"event": "start", "rank": self.cfg.rank, "world": self.cfg.world_size,
                        "precision": self.cfg.precision, "seed": self.cfg.seed,
                        "global_batch": self.cfg.global_batch_size(),
                        "threads": self.cfg.resolved_threads()})
            self._fire("on_run_start", self)
            return
        step = int(payload["step"])
        self.model.load_state_dict(payload["model_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        restore_rng_state(payload.get("rng"))
        if self.scaler is not None and payload.get("scaler") is not None:
            self.scaler.load_state_dict(payload["scaler"])
        self.step = step
        self.committed = int(payload.get("committed", step))
        self._resumed_from = step
        expected_cursor = step * self.cfg.global_batch_size()
        saved_cursor = int(payload.get("samples_consumed", expected_cursor))
        if saved_cursor != expected_cursor:
            raise TrainLibError(
                f"checkpoint cursor {saved_cursor} inconsistent with step {step} "
                f"(expected {expected_cursor})"
            )
        self.overflow_steps = int(payload.get("overflow_steps", 0))
        self._emit({"event": "resume", "rank": self.cfg.rank, "step": step,
                    "committed": self.committed,
                    "samples_consumed": saved_cursor, "precision": self.cfg.precision})
        self._fire("on_resume", self, step)
        print(f"[trainlib] rank {self.cfg.rank}: resumed from checkpoint step {step} "
              f"(committed updates {self.committed}, cursor {saved_cursor})", flush=True)

    def _checkpoint_due(self, done_step: int) -> bool:
        every = int(self.cfg.checkpoint_every_steps)
        if done_step >= self.cfg.steps:
            return True
        return every > 0 and done_step % every == 0

    def _write_checkpoint(self, done_step: int, committed: int) -> None:
        # All ranks agree on the iteration boundary; only rank 0 writes, and
        # the barriers make the write a synchronous, crash-safe boundary.
        barrier()
        self._fire("on_checkpoint_begin", self, done_step)
        self._emit({"event": "ckpt_start", "step": done_step, "committed": committed}, progress=True)
        write_sec = 0.0
        path: Optional[Path] = None
        if self.cfg.rank == 0:
            extra = {
                "scaler": self.scaler.state_dict() if self.scaler is not None else None,
                "overflow_steps": self.overflow_steps,
                "committed": int(committed),
            }
            rng_state = capture_rng_state()
            path, write_sec = self.ckpts.save(
                done_step,
                self.model,
                self.optimizer,
                rng_state,
                extra=extra,
                metrics={"rss_kb": rss_kb(), "committed": committed},
            )
        barrier()
        if self.cfg.rank == 0:
            self._emit({"event": "ckpt_end", "step": done_step, "committed": committed,
                        "sec": round(write_sec, 6),
                        "path": path.name if path else None, "rss_kb": rss_kb()},
                       progress=True, metric=True)
            self._fire("on_checkpoint_end", self, done_step, path, write_sec)
        barrier()

    # -- one iteration --------------------------------------------------------
    def _run_attempt(self, iter_index: int, attempt: int) -> Dict[str, Any]:
        cfg = self.cfg
        self._fire("on_step_begin", self, attempt)
        self._emit({"event": "step_start", "attempt": attempt, "iter": iter_index,
                    "committed": self.committed,
                    "global_start": iter_index * cfg.global_batch_size()}, progress=True)

        self.optimizer.zero_grad(set_to_none=True)
        micro_losses: List[float] = []
        local_nonfinite_loss = False
        step_t0 = time.perf_counter()

        # Canonical weighting: each micro's mean loss contributes
        # 1/(W*A), so the accumulated gradient is the global-batch mean.
        weight = 1.0 / float(cfg.world_size * cfg.accumulation_steps)
        scale = self.scaler.scale if self.scaler is not None else 1.0

        with autocast_fp16(cfg.precision == "fp16"):
            micros = self.planner.rank_microbatches(iter_index)
            for mi, micro in enumerate(micros):
                self._fire("on_microbatch", self, micro, mi, len(micros))
                inputs, targets = self._split_batch(micro.batch)
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                loss_f = float(loss.detach().float().item()) if torch.is_tensor(loss) else float(loss)
                micro_losses.append(loss_f)
                if not _finite_scalar(loss):
                    local_nonfinite_loss = True
                scaled = loss * weight
                if self.scaler is not None:
                    scaled = scaled * self.scaler.scale
                scaled.backward()

        # Cross-rank deterministic reduction of the accumulated gradients
        # (one flattened collective + fixed rank-order fold).
        deterministic_allreduce_grads_(self.model)

        grad_finite = grads_are_finite(self.model)
        local_overflow = (not grad_finite) or local_nonfinite_loss

        # Collective overflow vote: every rank must make the same decision.
        global_overflow = allreduce_max_scalar_(1.0 if local_overflow else 0.0) > 0.5

        info: Dict[str, Any] = {
            "attempt": attempt,
            "iter": iter_index,
            "committed_before": self.committed,
            "loss": sum(micro_losses) / max(1, len(micro_losses)),
            "micro_losses": micro_losses,
            "overflow": bool(global_overflow),
            "scale": scale,
            "rss_kb": rss_kb(),
        }

        if global_overflow:
            self.overflow_steps += 1
            new_scale = self.scaler.note_overflow() if self.scaler is not None else 1.0
            self.optimizer.zero_grad(set_to_none=True)
            info["scale_after"] = new_scale
            info["step_time_sec"] = time.perf_counter() - step_t0
            self._emit({"event": "overflow", **{k: v for k, v in info.items() if k != "micro_losses"},
                        "scale_after": new_scale}, progress=True, metric=True)
            self._fire("on_overflow", self, attempt, new_scale)
            print(f"[trainlib] rank {cfg.rank}: overflow at iteration {iter_index} "
                  f"(attempt {attempt}); parameters unchanged, scale -> {new_scale}",
                  flush=True)
            return info

        # Apply the update.  In fp16 mode gradients are still scaled at this
        # point (we scaled the loss); unscale before clipping/optimizing.
        if self.scaler is not None:
            unscale_gradients(self.model, self.scaler.scale)
        grad_norm = 0.0
        if cfg.grad_clip_norm is not None:
            grad_norm = clip_gradients_norm(self.model, cfg.grad_clip_norm)
        else:
            grad_norm = _global_grad_norm(self.model)
        self.optimizer.step()
        if self.scaler is not None:
            self.scaler.note_success()

        self.committed += 1
        info["committed"] = self.committed
        info["grad_norm"] = grad_norm
        info["step_time_sec"] = time.perf_counter() - step_t0
        self._emit(
            {"event": "step_end", "iter": iter_index, "step": self.committed, "rank": cfg.rank,
             "loss": info["loss"], "grad_norm": grad_norm,
             "step_time_sec": round(info["step_time_sec"], 6),
             "scale": self.scaler.scale if self.scaler else 1.0,
             "rss_kb": info["rss_kb"]},
            progress=True, metric=True,
        )
        self._fire("on_step_end", self, self.committed, info)
        return info

    @staticmethod
    def _split_batch(batch: Any) -> tuple[Any, Any]:
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            return batch[0], batch[1]
        return batch, None

    # -- main loop ------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        try:
            self._resume_if_any()
            result = {"steps_target": self.cfg.steps, "resumed_from": self._resumed_from}
            while self.step < self.cfg.steps:
                self.total_attempts += 1
                iter_index = self.step
                info = self._run_attempt(iter_index, self.total_attempts)
                # The canonical batch is consumed by the attempt regardless of
                # overflow; the cursor advances at the iteration boundary.
                self.step = iter_index + 1
                if not info["overflow"] and self._checkpoint_due(self.step):
                    self._write_checkpoint(self.step, self.committed)
            self._emit({"event": "done", "step": self.step, "committed": self.committed,
                        "overflow_steps": self.overflow_steps,
                        "attempts": self.total_attempts})
            self._fire("on_run_end", self, {"steps": self.step, "committed": self.committed,
                                            "overflow_steps": self.overflow_steps})
            result.update({"steps": self.step, "committed": self.committed,
                           "overflow_steps": self.overflow_steps,
                           "attempts": self.total_attempts})
            return result
        finally:
            self.close()


def _finite_scalar(loss: Any) -> bool:
    try:
        if torch.is_tensor(loss):
            return bool(torch.isfinite(loss.detach()).all().item())
        return isinstance(loss, (int, float)) and torch.isfinite(torch.tensor(float(loss))).item()
    except Exception:
        return False


def _global_grad_norm(model: torch.nn.Module) -> float:
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    try:
        norms = [torch.linalg.vector_norm(p.grad.detach(), ord=2) for p in params]
        return float(torch.linalg.vector_norm(torch.stack(norms), ord=2).item())
    except Exception:
        return float("nan")


def run_worker(
    cfg: TrainConfig,
    model: torch.nn.Module,
    dataset: Any,
    optimizer: torch.optim.Optimizer,
    loss_fn: Optional[Callable[..., torch.Tensor]] = None,
    collate_fn: Optional[Callable[[List[Any]], Any]] = None,
    callbacks: Optional[List[Callback]] = None,
) -> Dict[str, Any]:
    """Entry point for one rank process (also used directly for world_size=1)."""
    cfg.rank = int(os.environ.get("TRAINLIB_RANK", str(cfg.rank)))
    cfg.world_size = int(os.environ.get("TRAINLIB_WORLD_SIZE", str(cfg.world_size)))
    if os.environ.get("TRAINLIB_MASTER_PORT"):
        cfg.master_port = int(os.environ["TRAINLIB_MASTER_PORT"])
    cfg.worker_mode = True

    watchdog: Optional[HeartbeatWatchdog] = None
    if cfg.world_size > 1:
        init_process_group(cfg)
        watchdog = HeartbeatWatchdog(cfg).start()
    engine = TrainingEngine(
        cfg, model, dataset, optimizer,
        loss_fn=loss_fn, collate_fn=collate_fn, callbacks=callbacks, watchdog=watchdog,
    )
    try:
        return engine.run()
    except Exception as exc:
        # A collective/network error in a multi-rank job almost always means a
        # peer was killed or the group is broken: emit the contract-level
        # clear error + marker and exit 3 promptly (this call does not return).
        if cfg.world_size > 1 and is_peer_failure_error(exc):
            fail_fast_on_peer_loss(exc, cfg)
        raise
    finally:
        if watchdog is not None:
            watchdog.stop()
        if is_distributed():
            try:
                dist_destroy()
            except Exception:
                pass


def dist_destroy() -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()
