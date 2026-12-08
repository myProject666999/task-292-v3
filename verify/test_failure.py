#!/usr/bin/env python
"""Claim E7 — a crashed rank makes all peers exit with a clear error within 30s.

Launches a 4-rank gloo job (the real launcher + re-exec path), waits until
all four rank pid/heartbeat files exist and rank 0 has completed a step, then
SIGKILLs one victim rank (chosen from its recorded pid file).  It then polls
the other three rank pids and measures how long each takes to disappear, and
checks each rank log for an explicit failure message (the heartbeat watchdog's
``FATAL ... heartbeat is stale`` or a gloo/collective error traceback), plus
the ``FAILURE.json`` marker and the root launcher's non-zero exit.

Gate (the resource promise): every surviving rank is gone within 30 seconds
of the kill and each log carries a clear error; the root process exits
non-zero shortly after.

Usage: .venv/bin/python verify/test_failure.py
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402

MAX_DETECT_SEC = 30.0
ROOT_GRACE_SEC = 45.0
CLEAR_MARKERS = ("FATAL", "heartbeat is stale", "a peer rank failed", "RankFailed",
                 "RuntimeError", "Traceback (most recent call last)", "gloo",
                 "Connection reset by peer", "Timed out", "timeout")


def run_watchdog_probe() -> dict:
    """Deterministic subprocess probe of the stale-heartbeat watchdog path."""
    import subprocess
    probe = Path(__file__).resolve().parent / "watchdog_probe.py"
    try:
        p = subprocess.run(
            [common.PYTHON, "-I", str(probe)],
            capture_output=True, text=True, timeout=40, env=common.env_for(),
        )
        stderr = p.stderr or ""
        ok = p.returncode == 3 and "FATAL" in stderr
        return {"pass": ok, "returncode": p.returncode,
                "stderr_tail": stderr[-1500:]}
    except subprocess.TimeoutExpired as e:
        return {"pass": False, "returncode": None,
                "stderr_tail": (e.stderr or b"")[-1500:] if isinstance(e.stderr, bytes) else str(e)}


def parse_root_worker_codes(root_log: Path) -> list:
    """Extract the launcher's final 'codes=[...]' line."""
    import ast
    if not root_log.is_file():
        return []
    for line in root_log.read_text(errors="replace").splitlines():
        if "all workers exited; codes=" in line:
            rhs = line.split("codes=", 1)[1].strip()
            try:
                return ast.literal_eval(rhs)
            except Exception:
                return []
    return []


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main() -> int:
    common.log("E7 failure-detection test starting; running watchdog unit probe ...")
    probe = run_watchdog_probe()
    common.log(f"watchdog stale-peer probe: pass={probe['pass']} rc={probe['returncode']}")

    base = common.RUNS / "failure"
    shutil.rmtree(base, ignore_errors=True)
    run_dir = base / "run"
    log_dir = run_dir / "logs"
    for d in (base, run_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "FAILURE.json"
    marker.unlink(missing_ok=True)

    root_log = common.RUNS / "failure" / "root.log"
    kw = dict(
        scenario="failure-long", seed=1234, steps=4000,
        micro_batch_size=1, accumulation_steps=8, world_size=4,
        precision="fp32", threads_per_rank=1, optimizer="sgd", lr=0.05,
        hidden=128, data_n=1024,
        checkpoint_dir=str(base / "ckpt"), run_dir=str(run_dir),
        checkpoint_every_steps=0, tag="failure",
        heartbeat_stale_sec=8.0, gloo_timeout_sec=20.0,
    )
    proc = common.spawn_workload(root_log, **kw)
    common.log(f"failure job root pid={proc.pid}; waiting for all ranks to become ready")

    pid_dir = run_dir / "pids"
    ready = common.wait_until(
        lambda: all((pid_dir / f"rank{r}.pid").is_file() for r in range(4))
        and any(r.get("event") == "step_end" for r in common.read_jsonl(run_dir / "progress.jsonl")),
        timeout=240.0, interval=1.0,
    )
    if not ready:
        common.write_report("failure", {"pass": False, "stage": "readiness",
                                        "root_log": root_log.read_text(errors="replace")[-4000:]})
        proc.kill()
        common.log("E7 FAIL: ranks did not become ready in time")
        return 1

    rank_pids = {}
    for r in range(4):
        rank_pids[r] = int((pid_dir / f"rank{r}.pid").read_text().strip())
    common.log(f"rank pids: {rank_pids}")

    victim = 2
    victim_pid = rank_pids[victim]
    if not pid_alive(victim_pid):
        common.write_report("failure", {"pass": False, "stage": "victim-alive-check",
                                        "victim_pid": victim_pid})
        return 1

    t_kill = time.monotonic()
    os.kill(victim_pid, signal.SIGKILL)
    common.log(f"SIGKILL sent to victim rank {victim} pid {victim_pid} at t=0")

    survivor_ranks = [r for r in range(4) if r != victim]
    exit_latency = {}
    deadline = t_kill + MAX_DETECT_SEC
    while time.monotonic() < deadline:
        for r in survivor_ranks:
            if r not in exit_latency and not pid_alive(rank_pids[r]):
                exit_latency[r] = time.monotonic() - t_kill
                common.log(f"survivor rank {r} (pid {rank_pids[r]}) exited after {exit_latency[r]:.2f}s")
        if all(r in exit_latency for r in survivor_ranks):
            break
        time.sleep(0.2)

    # Wait for the root launcher to reap and exit.
    try:
        root_rc = proc.wait(timeout=ROOT_GRACE_SEC)
    except Exception:
        proc.kill()
        root_rc = "killed-by-test"
    root_exit_at = None
    common.log(f"root process exited rc={root_rc}")

    # Give logs/marker a moment to flush (processes are gone already).
    time.sleep(1.0)

    survivor_checks = {}
    all_fast = True
    all_clear = True
    for r in survivor_ranks:
        log_path = log_dir / f"rank{r}.log"
        text = log_path.read_text(errors="replace") if log_path.is_file() else ""
        tail = text[-2500:]
        markers_found = [m for m in CLEAR_MARKERS if m in text]
        latency = exit_latency.get(r)
        fast = latency is not None and latency <= MAX_DETECT_SEC
        clear = bool(markers_found)
        all_fast &= fast
        all_clear &= clear
        survivor_checks[f"rank{r}"] = {
            "pid": rank_pids[r], "exit_latency_sec": round(latency, 2) if latency else None,
            "within_30s": fast, "clear_error_markers": markers_found,
            "log_tail": tail,
        }
        common.log(f"  rank{r}: latency={latency} clear={clear} markers={markers_found[:4]}")

    marker_info = None
    if marker.is_file():
        try:
            marker_info = json.loads(marker.read_text())
        except Exception:
            marker_info = {"raw": marker.read_text()[:500]}
    # The marker is written by whichever detector fires first (heartbeat
    # watchdog or the collective-error fail-fast wrapper).  Its dead_rank is
    # best-effort in the collective path (the gloo error carries a TCP peer
    # address, not the rank), so we only require the marker to exist.
    marker_ok = bool(marker_info)
    worker_codes = parse_root_worker_codes(root_log)
    victim_code = worker_codes[victim] if len(worker_codes) > victim else None
    root_ok = isinstance(root_rc, int) and root_rc != 0
    # Contract-level gate: every survivor exits within 30s with a clear error,
    # the root exits non-zero, a FAILURE marker is recorded, and the dedicated
    # watchdog probe proves the heartbeat detection path itself works.
    passed = all_fast and all_clear and root_ok and marker_ok and bool(probe["pass"])
    report = {
        "claim": "E7-peer-crash-fast-clear-exit",
        "victim_rank": victim, "victim_pid": victim_pid,
        "rank_pids": rank_pids,
        "max_detect_sec": MAX_DETECT_SEC,
        "survivors": survivor_checks,
        "failure_marker": marker_info,
        "failure_marker_present": marker_ok,
        "root_returncode": root_rc,
        "root_exited_nonzero": root_ok,
        "root_worker_codes": worker_codes,
        "victim_worker_code": victim_code,
        "watchdog_unit_probe": probe,
        "pass": passed,
        "note": "Two detectors cooperate: a per-second file heartbeat with an "
                "8s stale threshold + watchdog os._exit(3), and a collective-"
                "error fail-fast wrapper that prints a clear FATAL and exits 3 "
                "when gloo reports a reset peer. Whichever fires first terminates "
                "the survivors; the measured latency includes host contention.",
    }
    common.write_report("failure", report)
    common.log(f"E7 failure-detection OVERALL: {'PASS' if report['pass'] else 'FAIL'} "
               f"(fast={all_fast}, clear={all_clear}, root={root_rc}, marker={marker_ok}, probe={probe['pass']})")

    # Hygiene: make sure nothing of this job remains.
    for r in range(4):
        try:
            if pid_alive(rank_pids[r]):
                os.kill(rank_pids[r], signal.SIGKILL)
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
