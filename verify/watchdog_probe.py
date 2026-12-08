#!/usr/bin/env python
"""Helper for verify/test_failure.py: deterministically exercise the
HeartbeatWatchdog stale-peer path in a real subprocess.

Builds a run directory with a fake heartbeat for peer rank 1 carrying the
current run id but a timestamp 30s in the past, starts a rank-0 watchdog with
a 3s staleness threshold, and expects the watchdog to print FATAL and call
os._exit(3) within ~15s.  The driver asserts the subprocess exit code is 3
and that stderr contains the clear FATAL message.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from trainlib.config import TrainConfig  # noqa: E402
from trainlib.distributed import HeartbeatWatchdog  # noqa: E402


def main() -> int:
    run_dir = Path(tempfile.mkdtemp(prefix="hbprobe-", dir=str(REPO / "verify" / "runs")))
    (run_dir / "hb").mkdir(parents=True, exist_ok=True)
    run_id = f"probe-{os.getpid()}"
    os.environ["TRAINLIB_RUN_ID"] = run_id
    # A stale beat from peer rank 1 (same launch epoch, old timestamp).
    (run_dir / "hb" / "rank1.hb").write_text(
        f"{run_id}\n{time.time() - 30.0:.6f}\n999999\n", encoding="utf-8"
    )
    cfg = TrainConfig(
        seed=1, world_size=2, rank=0,
        checkpoint_dir=str(run_dir / "ckpt"), run_dir=str(run_dir),
        heartbeat_interval_sec=0.2, heartbeat_stale_sec=3.0,
    )
    HeartbeatWatchdog(cfg).start()
    # The watcher thread should os._exit(3) on its own; if we reach here the
    # mechanism is broken.
    deadline = time.time() + 15.0
    while time.time() < deadline:
        time.sleep(0.2)
    print("WATCHDOG_PROBE_FAIL: watchdog did not exit on stale peer", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
