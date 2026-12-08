"""Multi-process launcher and the public ``run()`` entry point.

Usage pattern in a caller's script::

    cfg = TrainConfig(world_size=4, ...)
    model = MyModel()          # built in every process from the same seed
    dataset = MyDataset()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    trainlib.run(model, dataset, optimizer, cfg)

When ``world_size == 1`` the loop runs in the current process.  When
``world_size > 1`` and the current process is the *root* (no
``TRAINLIB_WORKER`` marker), :func:`launch_root` re-executes the caller's own
script once per rank with worker environment variables and per-rank log files,
then supervises them.  Because each worker is a fresh re-execution of the
caller script, the caller's ``main()`` builds the model/dataset/optimizer
independently in every rank -- no pickling of user objects is required.

The root supervisor exits non-zero if any rank fails; surviving ranks also
self-terminate via the heartbeat watchdog within ~10 seconds of a peer kill.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, List, Optional

from .config import TrainConfig
from .engine import run_worker
from .errors import EXIT_LAUNCHER_ERROR, EXIT_RANK_FAILED, EXIT_TRAIN_ERROR, TrainLibError


def free_tcp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def _worker_env(cfg: TrainConfig, rank: int, port: int, run_id: str) -> dict[str, str]:
    env = os.environ.copy()
    threads = str(cfg.resolved_threads())
    env.update(
        {
            "TRAINLIB_WORKER": "1",
            "TRAINLIB_RANK": str(rank),
            "TRAINLIB_WORLD_SIZE": str(cfg.world_size),
            "TRAINLIB_MASTER_ADDR": "127.0.0.1",
            "TRAINLIB_MASTER_PORT": str(port),
            "TRAINLIB_RUN_ID": run_id,
            # Pin CPU runtime thread pools so 4 ranks do not oversubscribe
            # and so kernel reduction order is stable across runs.
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "TORCH_NUM_THREADS": threads,
            # Avoid oneDNN / MKL verbose noise and nondeterministic ISA issues.
            "ONEDNN_VERBOSE": "0",
        }
    )
    return env


def launch_root(cfg: TrainConfig) -> int:
    """Re-exec the current script as ``world_size`` worker processes.

    Returns the process exit code (this function does not call ``sys.exit``
    itself; :func:`run` turns it into ``SystemExit``).
    """
    cfg.validate()
    run_dir = Path(cfg.run_directory())
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pid_dir = run_dir / "pids"
    pid_dir.mkdir(parents=True, exist_ok=True)

    port = cfg.master_port or free_tcp_port()
    run_id = f"launch-{uuid.uuid4().hex[:12]}-{int(time.time())}"
    root_pid_file = pid_dir / "root.pid"
    root_pid_file.write_text(str(os.getpid()), encoding="utf-8")

    script = os.path.abspath(sys.argv[0])
    base_args = sys.argv[1:]
    print(
        f"[trainlib-launcher] root pid={os.getpid()} run_id={run_id} "
        f"world_size={cfg.world_size} port={port} script={script}",
        flush=True,
    )

    procs: List[subprocess.Popen] = []
    log_files = []
    try:
        for r in range(cfg.world_size):
            log_path = log_dir / f"rank{r}.log"
            lf = open(log_path, "ab", buffering=0)
            log_files.append(lf)
            env = _worker_env(cfg, r, port, run_id)
            cmd = [sys.executable, script, *base_args]
            p = subprocess.Popen(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                cwd=os.getcwd(),
            )
            procs.append(p)
            print(f"[trainlib-launcher] spawned rank {r} pid={p.pid} log={log_path}", flush=True)
            # Stagger spawns slightly so torch import / rendezvous is gentle.
            time.sleep(0.15)

        _install_root_signal_handlers(procs)

        # Supervision loop.
        first_death_at: Optional[float] = None
        first_death_rc: Optional[int] = None
        while True:
            alive = 0
            for r, p in enumerate(procs):
                rc = p.poll()
                if rc is None:
                    alive += 1
                elif first_death_at is None:
                    first_death_at = time.monotonic()
                    first_death_rc = rc
                    print(
                        f"[trainlib-launcher] rank {r} (pid {p.pid}) exited with code {rc}; "
                        f"waiting for remaining ranks (watchdog grace {cfg.supervisor_grace_sec:.0f}s)",
                        flush=True,
                    )
            if alive == 0:
                break
            if first_death_at is not None:
                waited = time.monotonic() - first_death_at
                if waited > cfg.supervisor_grace_sec:
                    print(
                        f"[trainlib-launcher] survivors did not exit within "
                        f"{cfg.supervisor_grace_sec:.0f}s after first failure; "
                        f"terminating them",
                        flush=True,
                    )
                    for p in procs:
                        if p.poll() is None:
                            p.terminate()
                    deadline = time.monotonic() + 5.0
                    for p in procs:
                        remain = max(0.0, deadline - time.monotonic())
                        try:
                            p.wait(timeout=remain)
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait()
                    return EXIT_LAUNCHER_ERROR
            time.sleep(0.2)

        rcs = [p.returncode for p in procs]
        print(f"[trainlib-launcher] all workers exited; codes={rcs}", flush=True)
        if all(rc == 0 for rc in rcs):
            return 0
        if any(rc == EXIT_RANK_FAILED for rc in rcs):
            return EXIT_RANK_FAILED
        if any(rc not in (0, None) for rc in rcs):
            return EXIT_TRAIN_ERROR
        return EXIT_LAUNCHER_ERROR
    finally:
        for lf in log_files:
            try:
                lf.close()
            except Exception:
                pass


def _install_root_signal_handlers(procs: List[subprocess.Popen]) -> None:
    def _handler(signum, frame):  # pragma: no cover - signal path
        for p in procs:
            if p.poll() is None:
                p.terminate()
        raise SystemExit(EXIT_LAUNCHER_ERROR)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass


def worker_main(
    cfg: TrainConfig,
    model: Any,
    dataset: Any,
    optimizer: Any,
    loss_fn: Optional[Callable[..., Any]] = None,
    collate_fn: Optional[Callable[[List[Any]], Any]] = None,
    callbacks: Optional[List[Any]] = None,
) -> int:
    """Run one worker rank.  Returns a process exit code."""
    try:
        run_worker(
            cfg, model, dataset, optimizer,
            loss_fn=loss_fn, collate_fn=collate_fn, callbacks=callbacks,
        )
        return 0
    except SystemExit as exc:
        code = exc.code
        if isinstance(code, int):
            return code
        return EXIT_TRAIN_ERROR
    except Exception as exc:
        import traceback

        print(f"[trainlib] worker rank {cfg.rank} failed: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        traceback.print_exc()
        return EXIT_TRAIN_ERROR


def run(
    model: Any,
    dataset: Any,
    optimizer: Any,
    config: Optional[TrainConfig] = None,
    loss_fn: Optional[Callable[..., Any]] = None,
    collate_fn: Optional[Callable[[List[Any]], Any]] = None,
    callbacks: Optional[List[Any]] = None,
) -> Any:
    """Run the shared training loop.

    With ``config.world_size == 1`` this runs in-process and returns the result
    dict.  With ``world_size > 1`` the root process launches ``world_size``
    re-executed worker processes and then terminates this process with the
    supervisor exit code (``0`` on success).  Inside a worker (marker
    ``TRAINLIB_WORKER=1``) it runs the rank loop and returns the result dict.
    """
    cfg = config or TrainConfig()
    cfg.validate()

    if os.environ.get("TRAINLIB_WORKER") == "1":
        return run_worker(
            cfg, model, dataset, optimizer,
            loss_fn=loss_fn, collate_fn=collate_fn, callbacks=callbacks,
        )

    if cfg.world_size <= 1:
        return run_worker(
            cfg, model, dataset, optimizer,
            loss_fn=loss_fn, collate_fn=collate_fn, callbacks=callbacks,
        )

    rc = launch_root(cfg)
    # The root process has no model loop of its own; propagate the supervisor
    # result as the process exit code so shells/CI see failure.
    raise SystemExit(rc)
