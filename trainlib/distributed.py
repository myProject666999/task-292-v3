"""gloo process-group setup, deterministic reduction and peer-failure watch.

Two failure-detection layers are provided:

1. A *file heartbeat* written by a daemon thread once per second.  A watchdog
   thread scans every rank's heartbeat file; if a peer's heartbeat goes stale
   (its process was SIGKILLed / hung), this rank prints a clear fatal error
   and exits with :data:`EXIT_RANK_FAILED` immediately -- even if the main
   thread is blocked inside a gloo call.
2. A gloo collective timeout as a backstop so a rank blocked in a collective
   raises instead of hanging forever.

The gradient reduction is deliberately **not** a plain ``all_reduce(SUM)``:
we ``all_gather`` the per-rank accumulated gradients and fold the rank slices
in fixed rank order with ordinary float arithmetic on every rank.  The result
is identical on all ranks and its rounding order is an explicit,
configuration-independent function of the rank partition (which keeps the
1-vs-4-process numerical difference far below the 1e-6 tolerance).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

from .config import TrainConfig
from .errors import EXIT_RANK_FAILED, RankFailedError


# ---------------------------------------------------------------------------
# Process group
# ---------------------------------------------------------------------------

def init_process_group(cfg: TrainConfig) -> None:
    """Initialize the gloo process group for a worker process."""
    if cfg.world_size <= 1:
        return
    addr = os.environ.get("TRAINLIB_MASTER_ADDR", "127.0.0.1")
    port = os.environ.get("TRAINLIB_MASTER_PORT", str(cfg.master_port))
    rank = int(os.environ.get("TRAINLIB_RANK", str(cfg.rank)))
    world = int(os.environ.get("TRAINLIB_WORLD_SIZE", str(cfg.world_size)))
    os.environ["MASTER_ADDR"] = addr
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    # Thread caps are set by the launcher in the child environment; enforce
    # the config value in-process as well (torch reads this at runtime too).
    torch.set_num_threads(cfg.resolved_threads())
    timeout = __import__("datetime").timedelta(seconds=float(cfg.gloo_timeout_sec))
    dist.init_process_group(backend="gloo", rank=rank, world_size=world, timeout=timeout)


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def barrier() -> None:
    if is_distributed():
        dist.barrier()


# ---------------------------------------------------------------------------
# Deterministic ordered sum reduction
# ---------------------------------------------------------------------------

def deterministic_allreduce_sum_(tensor: torch.Tensor) -> torch.Tensor:
    """In-place deterministic sum across ranks for ONE tensor.

    Gathers ``tensor`` from every rank and computes
    ``acc = ((g0 + g1) + g2) + ...`` in rank order on every rank, then copies
    the result back into ``tensor``.  All ranks end with bit-identical values.
    """
    if not is_distributed():
        return tensor
    world = dist.get_world_size()
    flat = tensor.detach().contiguous().reshape(-1)
    n = flat.numel()
    gathered = torch.empty((world * n,), dtype=flat.dtype, device=flat.device)
    dist.all_gather_into_tensor(gathered, flat)
    total = gathered[:n].clone()
    for r in range(1, world):
        total.add_(gathered[r * n : (r + 1) * n])
    tensor.copy_(total.reshape(tensor.shape))
    return tensor


def deterministic_allreduce_grads_(model: torch.nn.Module) -> None:
    """Reduce every parameter gradient with ONE collective per step.

    All gradient tensors are flattened and concatenated in
    ``model.parameters()`` order (identical on every rank); a single
    ``all_gather_into_tensor`` exchanges the whole gradient vector and each
    rank folds the rank slices in fixed rank order with ordinary elementwise
    adds.  The reduced vector is scattered back into the ``.grad`` tensors.
    This keeps the numerical guarantee of :func:`deterministic_allreduce_sum_`
    while turning dozens of small collectives into one, which matters on a
    contended CPU box where collective latency dominates.

    If parameters use mixed dtypes (not the library's fp32-master contract),
    fall back to per-tensor reduction.
    """
    if not is_distributed():
        return
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return
    dtypes = {g.dtype for g in grads}
    if len(dtypes) > 1:
        for g in grads:
            deterministic_allreduce_sum_(g)
        return

    world = dist.get_world_size()
    shapes = [tuple(g.shape) for g in grads]
    sizes = [int(g.numel()) for g in grads]
    flat = torch.cat([g.detach().contiguous().reshape(-1) for g in grads])
    n = int(flat.numel())
    gathered = torch.empty((world * n,), dtype=flat.dtype, device=flat.device)
    dist.all_gather_into_tensor(gathered, flat)
    total = gathered[:n].clone()
    for r in range(1, world):
        total.add_(gathered[r * n : (r + 1) * n])
    offset = 0
    for g, shape, size in zip(grads, shapes, sizes):
        g.copy_(total[offset : offset + size].reshape(shape))
        offset += size


def allreduce_max_scalar_(value: float, device: Optional[torch.device] = None) -> float:
    """All-reduce a Python float with MAX; returns the global max."""
    if not is_distributed():
        return float(value)
    t = torch.tensor([float(value)], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


# ---------------------------------------------------------------------------
# Peer-failure reporting (shared by the heartbeat watchdog and the collective
# exception path)
# ---------------------------------------------------------------------------

_PEER_FAILURE_KEYWORDS = (
    "gloo", "connection reset", "connection refused", "broken pipe",
    "read error", "write error", "collective", "all_gather", "all_reduce",
    "allgather", "allreduce", "distributed", "timed out", "timeout",
    "peer", "tcp", "connection closed",
)


def is_peer_failure_error(exc: BaseException) -> bool:
    """Heuristic: does an exception from a collective indicate a dead peer?"""
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = f"{type(cur).__name__} {cur}".lower()
        if any(k in text for k in _PEER_FAILURE_KEYWORDS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def write_failure_marker(
    run_dir: str | os.PathLike[str],
    dead_rank: Optional[int],
    detected_by_rank: int,
    age_sec: Optional[float],
    reason: str,
    run_id: Optional[str] = None,
) -> Path:
    marker = Path(run_dir) / "FAILURE.json"
    payload = {
        "run_id": run_id or os.environ.get("TRAINLIB_RUN_ID"),
        "dead_rank": dead_rank,
        "detected_by_rank": detected_by_rank,
        "detected_by_pid": os.getpid(),
        "age_sec": round(age_sec, 3) if age_sec is not None else None,
        "wall_time": time.time(),
        "reason": reason,
    }
    try:
        tmp = marker.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, marker)
    except OSError:
        pass
    return marker


def scan_stale_peer(cfg: TrainConfig) -> tuple[Optional[int], Optional[float]]:
    """Find a peer whose heartbeat is stale/missing for this run id.

    Returns ``(rank, age_seconds)`` for the first stale peer, or
    ``(None, None)`` if all peers look alive (or there is no watchdog dir).
    """
    hb_dir = Path(cfg.run_directory()) / "hb"
    run_id = os.environ.get("TRAINLIB_RUN_ID")
    stale_after = float(cfg.heartbeat_stale_sec)
    for r in range(int(cfg.world_size)):
        if r == int(cfg.rank):
            continue
        p = hb_dir / f"rank{r}.hb"
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
            if len(lines) < 2:
                continue
            if run_id and lines[0].strip() != run_id:
                continue  # heartbeat from a previous launch
            age = time.time() - float(lines[1])
            if age > stale_after:
                return r, age
        except FileNotFoundError:
            continue
        except Exception:
            continue
    return None, None


def fail_fast_on_peer_loss(exc: BaseException, cfg: TrainConfig) -> None:
    """Print a clear fatal error, write the marker and exit with code 3.

    Called when a collective raises an error consistent with a dead peer.
    Does not return (``os._exit``); the original exception is included in the
    message so the underlying gloo diagnostic remains visible in the rank log.
    """
    dead, age = scan_stale_peer(cfg)
    reason = f"collective failure: {type(exc).__name__}: {exc}"
    msg = (
        f"\n[trainlib] FATAL: a peer rank failed during distributed communication "
        f"(suspected dead rank={dead}, heartbeat age={age if age is None else round(age, 1)}s; "
        f"threshold {cfg.heartbeat_stale_sec:.0f}s). Rank {cfg.rank} (pid {os.getpid()}) "
        f"aborts with exit code {EXIT_RANK_FAILED} instead of hanging.\n"
        f"[trainlib] underlying error: {reason}\n"
    )
    print(msg, file=sys.stderr, flush=True)
    sys.stderr.flush()
    write_failure_marker(
        cfg.run_directory(), dead, int(cfg.rank), age, reason,
        run_id=os.environ.get("TRAINLIB_RUN_ID"),
    )
    os._exit(EXIT_RANK_FAILED)


# ---------------------------------------------------------------------------
# File heartbeat + watchdog
# ---------------------------------------------------------------------------

class HeartbeatWatchdog:
    """Writes this rank's heartbeat and watches peers' heartbeats.

    Each launch gets a unique ``run_id`` (environment variable
    ``TRAINLIB_RUN_ID``).  Heartbeat files from a previous launch in the same
    directory carry an older run id and are ignored, so restarting into a
    reused run directory cannot cause a false "peer lost".
    """

    def __init__(self, cfg: TrainConfig, run_id: Optional[str] = None):
        self.cfg = cfg
        self.rank = int(cfg.rank)
        self.world = int(cfg.world_size)
        self.run_id = run_id or os.environ.get("TRAINLIB_RUN_ID") or f"run-{os.getpid()}-{time.time_ns()}"
        os.environ["TRAINLIB_RUN_ID"] = self.run_id
        self.hb_dir = Path(cfg.run_directory()) / "hb"
        self.pid_dir = Path(cfg.run_directory()) / "pids"
        self.failure_marker = Path(cfg.run_directory()) / "FAILURE.json"
        self.hb_dir.mkdir(parents=True, exist_ok=True)
        self.pid_dir.mkdir(parents=True, exist_ok=True)
        self.hb_path = self.hb_dir / f"rank{self.rank}.hb"
        self.pid_path = self.pid_dir / f"rank{self.rank}.pid"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._watch_thread: Optional[threading.Thread] = None
        self.started_at = time.monotonic()
        self._write_pid_file()

    def _write_pid_file(self) -> None:
        tmp = self.pid_path.with_suffix(".pid.tmp")
        tmp.write_text(str(os.getpid()), encoding="utf-8")
        os.replace(tmp, self.pid_path)

    def _beat(self) -> None:
        tmp = self.hb_path.with_suffix(".hb.tmp")
        tmp.write_text(f"{self.run_id}\n{time.time():.6f}\n{os.getpid()}\n", encoding="utf-8")
        os.replace(tmp, self.hb_path)

    def _heartbeat_loop(self) -> None:
        interval = max(0.2, float(self.cfg.heartbeat_interval_sec))
        while not self._stop.is_set():
            try:
                self._beat()
            except Exception as exc:  # pragma: no cover - filesystem failure
                print(f"[trainlib] rank {self.rank}: heartbeat write failed: {exc}", file=sys.stderr, flush=True)
            self._stop.wait(interval)

    def _peer_age(self, r: int) -> tuple[str, Optional[float]]:
        """Return ``(status, age_seconds)`` for peer r.

        status is ``"ok"``, ``"missing"`` (no usable beat yet),
        ``"stale_epoch"`` (file from another launch) or ``"unread"``.
        """
        p = self.hb_dir / f"rank{r}.hb"
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
            if len(lines) < 2:
                return "unread", None
            if lines[0].strip() != self.run_id:
                return "stale_epoch", None
            ts = float(lines[1])
            return "ok", time.time() - ts
        except FileNotFoundError:
            return "missing", None
        except Exception:
            return "unread", None

    def _write_failure_marker(self, dead_rank: int, age: float) -> None:
        try:
            payload = {
                "run_id": self.run_id,
                "dead_rank": dead_rank,
                "detected_by_rank": self.rank,
                "detected_by_pid": os.getpid(),
                "age_sec": round(age, 3),
                "wall_time": time.time(),
                "reason": "heartbeat stale (rank process likely killed or hung)",
            }
            tmp = self.failure_marker.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.failure_marker)
        except Exception:
            pass

    def _fatal_peer_lost(self, dead_rank: int, age: float) -> None:
        msg = (
            f"\n[trainlib] FATAL: rank {dead_rank} heartbeat is stale for {age:.1f}s "
            f"(threshold {self.cfg.heartbeat_stale_sec:.0f}s, run {self.run_id}); "
            f"that process was killed or is hung. Rank {self.rank} (pid {os.getpid()}) "
            f"is aborting with exit code {EXIT_RANK_FAILED} instead of waiting forever.\n"
        )
        print(msg, file=sys.stderr, flush=True)
        sys.stderr.flush()
        self._write_failure_marker(dead_rank, age)
        # The main thread may be blocked in a native gloo call; exit hard and
        # promptly.  Checkpoint files are atomic, so no corruption can result.
        os._exit(EXIT_RANK_FAILED)

    def _watch_loop(self) -> None:
        check_every = 0.5
        startup_grace = float(self.cfg.heartbeat_stale_sec) + 8.0
        while not self._stop.is_set():
            for r in range(self.world):
                if r == self.rank:
                    continue
                status, age = self._peer_age(r)
                if status == "ok" and age is not None and age > float(self.cfg.heartbeat_stale_sec):
                    self._fatal_peer_lost(r, age)
                elif status == "missing":
                    # Give slow-starting peers a grace window before treating
                    # a never-written beat file as a dead rank.
                    if time.monotonic() - self.started_at > startup_grace:
                        self._fatal_peer_lost(r, startup_grace)
                # stale_epoch / unread: ignore (old launch or transient read).
            self._stop.wait(check_every)

    def start(self) -> "HeartbeatWatchdog":
        self._beat()
        self._thread = threading.Thread(target=self._heartbeat_loop, name="trainlib-hb", daemon=True)
        self._watch_thread = threading.Thread(target=self._watch_loop, name="trainlib-watch", daemon=True)
        self._thread.start()
        if self.world > 1:
            self._watch_thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=2.0)
        except Exception:
            pass
        # Remove our pid/heartbeat so a later run with the same dir does not
        # mistake a clean exit for a dead peer (run dirs are normally fresh).
        try:
            self.hb_path.unlink(missing_ok=True)
            self.pid_path.unlink(missing_ok=True)
        except Exception:
            pass

    def __enter__(self) -> "HeartbeatWatchdog":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
