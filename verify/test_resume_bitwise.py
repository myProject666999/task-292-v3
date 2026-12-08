#!/usr/bin/env python
"""Claim E2 — crash-safe resume is bit-exact and data is never repeated/lost.

Procedure
---------
1. Build *uninterrupted* reference runs (500 steps): one single-process
   SGD+momentum run and one 4-gloo-rank run.  Save their final float32 state
   dicts as the bitwise oracle.
2. For each crash trial, start the same workload with frequent checkpoints
   (every 2-3 steps) in a fresh directory, then kill the training process
   with SIGKILL at a random moment:
     - W=1, external random-time kill;
     - W=1, in-process fault hook that SIGKILLs a few ms after the Nth
       checkpoint begins (typically while ``torch.save`` is writing);
     - W=4, SIGKILL the whole process group (root + all ranks) at a random
       time / after a checkpoint lands.
3. Snapshot the newest *complete* checkpoint before restarting.  Relaunch the
   identical command (the library auto-resumes from the newest valid
   checkpoint), let it finish 500 steps.
4. Assert the resumed final parameters are **bit-identical**
   (``torch.equal`` on every tensor) to the uninterrupted oracle.  Also assert
   the resume event's step equals the newest complete checkpoint found after
   the kill and inspect the event stream for a contiguous suffix of iterations.

Bit-exact equality against the oracle is itself the proof that no sample was
repeated or skipped: any duplicated/missing canonical sample would change the
gradient trajectory and break ``torch.equal``.  A small cursor unit check
additionally verifies the planner ranges after a boundary are exactly the
unconsumed suffix.

Usage: .venv/bin/python verify/test_resume_bitwise.py [--trials-w1 3] [--trials-w4 1]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402
from trainlib.checkpoint import list_checkpoints  # noqa: E402

SEED = 1234
STEPS = 500
COMMON = dict(
    scenario="resume", seed=SEED, steps=STEPS, optimizer="sgd-mom", lr=0.05,
    threads_per_rank=1, hidden=128, data_n=1024,
)


def ckpt_steps(ckpt_dir: Path) -> list[int]:
    return sorted(int(p.name.split("-")[1].split(".")[0]) for p in list_checkpoints(ckpt_dir))


def progress_recs(run_dir: Path) -> list[dict]:
    return common.read_jsonl(run_dir / "progress.jsonl")


def wait_process_dead(proc, timeout: float = 60.0) -> int:
    try:
        return proc.wait(timeout=timeout)
    except Exception:
        proc.kill()
        return proc.wait()


def run_reference(world: int, name: str, mbs: int, acc: int) -> Path:
    out_dir = common.REPORTS / "resume"
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"ref_w{world}.final.pt"
    log = common.RUNS / "resume" / f"ref_w{world}.log"
    ref_base = common.RUNS / "resume" / f"ref_w{world}"
    shutil.rmtree(ref_base, ignore_errors=True)
    if final.exists():
        final.unlink()
    kw = dict(
        **COMMON, micro_batch_size=mbs, accumulation_steps=acc, world_size=world,
        checkpoint_dir=str(ref_base / "ckpt"),
        run_dir=str(ref_base / "run"),
        checkpoint_every_steps=50, save_final=str(final),
        result_json=str(out_dir / f"ref_w{world}.result.json"), tag=f"ref_w{world}",
    )
    common.log(f"reference W={world} ...")
    proc = common.run_workload(log, timeout=1800, **kw)
    if proc.returncode != 0 or not final.exists():
        raise RuntimeError(f"reference W={world} failed rc={proc.returncode}\n"
                           + log.read_text(errors="replace")[-4000:])
    common.log(f"reference W={world} done ({final.stat().st_size} bytes)")
    return final


def _wait_first_checkpoint(run_dir: Path, timeout: float = 240.0) -> bool:
    ev = common.wait_for_event(run_dir / "progress.jsonl", "ckpt_end", timeout=timeout)
    return ev is not None


def trial_w1_random(trial_id: str, kill_after_range: tuple[float, float], rng: random.Random) -> dict:
    base = common.RUNS / "resume" / trial_id
    shutil.rmtree(base, ignore_errors=True)
    ckpt_dir, run_dir = base / "ckpt", base / "run"
    log = common.RUNS / "resume" / f"{trial_id}.log"
    final = common.REPORTS / "resume" / f"{trial_id}.final.pt"
    final.unlink(missing_ok=True)
    kw = dict(
        **COMMON, micro_batch_size=1, accumulation_steps=8, world_size=1,
        checkpoint_dir=str(ckpt_dir), run_dir=str(run_dir),
        checkpoint_every_steps=2, save_final=str(final),
        result_json=str(common.REPORTS / "resume" / f"{trial_id}.resume.json"),
        tag=trial_id,
    )
    proc = common.spawn_workload(log, **kw)
    # Do not kill during interpreter startup: wait until at least one complete
    # checkpoint exists, then kill at a random short delay (random step moment).
    if not _wait_first_checkpoint(run_dir):
        proc.kill()
        return {"trial": trial_id, "pass": False, "stage": "wait-first-ckpt",
                "log_tail": log.read_text(errors="replace")[-3000:]}
    delay = rng.uniform(*kill_after_range)
    common.log(f"[{trial_id}] pid={proc.pid} first ckpt seen; SIGKILL after {delay:.2f}s")
    killer = threading.Timer(delay, lambda: proc.kill())
    killer.daemon = True
    killer.start()
    rc = wait_process_dead(proc)
    killer.cancel()
    time.sleep(0.5)
    steps_after_kill = ckpt_steps(ckpt_dir)
    newest = steps_after_kill[-1] if steps_after_kill else None
    common.log(f"[{trial_id}] killed rc={rc}; complete checkpoints after kill: {steps_after_kill}")

    # Restart (auto-resume), same command, no fault hook.
    resume_log = common.RUNS / "resume" / f"{trial_id}.resume.log"
    rproc = common.run_workload(resume_log, timeout=1200, **kw)
    if rproc.returncode != 0 or not final.exists():
        return {"trial": trial_id, "pass": False, "stage": "resume", "rc": rproc.returncode,
                "log_tail": resume_log.read_text(errors="replace")[-4000:]}
    recs = progress_recs(run_dir)
    resume_ev = [r for r in recs if r.get("event") == "resume"]
    resumed_step = resume_ev[-1]["step"] if resume_ev else None
    oracle = common.REPORTS / "resume" / "ref_w1.final.pt"
    bitwise = common.torch_equal_state_dicts(final, oracle)
    suffix_iters = sorted({r["iter"] for r in recs if r.get("event") == "step_end"})
    return {
        "trial": trial_id, "kind": "w1-random-kill", "kill_rc": rc,
        "kill_delay_sec": round(delay, 3),
        "checkpoints_after_kill": steps_after_kill,
        "newest_complete_step": newest,
        "resume_event_step": resumed_step,
        "resume_matches_newest": resumed_step == newest,
        "bitwise_identical_to_oracle": bitwise,
        "completed_iterations_in_log": [suffix_iters[0], suffix_iters[-1]] if suffix_iters else None,
        "pass": bitwise and resumed_step == newest and rc == -9,
    }


def trial_w1_ckpt_hook(trial_id: str, nth_ckpt: int, rng: random.Random) -> dict:
    base = common.RUNS / "resume" / trial_id
    shutil.rmtree(base, ignore_errors=True)
    ckpt_dir, run_dir = base / "ckpt", base / "run"
    log = common.RUNS / "resume" / f"{trial_id}.log"
    final = common.REPORTS / "resume" / f"{trial_id}.final.pt"
    final.unlink(missing_ok=True)
    kw = dict(
        **COMMON, micro_batch_size=1, accumulation_steps=8, world_size=1,
        checkpoint_dir=str(ckpt_dir), run_dir=str(run_dir),
        checkpoint_every_steps=2, fault_kill_ckpt=nth_ckpt,
        save_final=str(final),
        result_json=str(common.REPORTS / "resume" / f"{trial_id}.resume.json"),
        tag=trial_id,
    )
    proc = common.spawn_workload(log, **kw)
    rc = wait_process_dead(proc, timeout=180)
    time.sleep(0.5)
    steps_after_kill = ckpt_steps(ckpt_dir)
    newest = steps_after_kill[-1] if steps_after_kill else None
    tmp_left = list(ckpt_dir.glob("*.tmp*")) if ckpt_dir.exists() else []
    common.log(f"[{trial_id}] ckpt-hook kill rc={rc}; ckpts={steps_after_kill}; tmp_left={len(tmp_left)}")

    kw.pop("fault_kill_ckpt")
    resume_log = common.RUNS / "resume" / f"{trial_id}.resume.log"
    rproc = common.run_workload(resume_log, timeout=1200, **kw)
    if rproc.returncode != 0 or not final.exists():
        return {"trial": trial_id, "pass": False, "stage": "resume", "rc": rproc.returncode,
                "log_tail": resume_log.read_text(errors="replace")[-4000:]}
    recs = progress_recs(run_dir)
    resume_ev = [r for r in recs if r.get("event") == "resume"]
    resumed_step = resume_ev[-1]["step"] if resume_ev else None
    oracle = common.REPORTS / "resume" / "ref_w1.final.pt"
    bitwise = common.torch_equal_state_dicts(final, oracle)
    return {
        "trial": trial_id, "kind": "w1-kill-during-checkpoint-hook", "nth_checkpoint": nth_ckpt,
        "kill_rc": rc, "checkpoints_after_kill": steps_after_kill,
        "newest_complete_step": newest, "resume_event_step": resumed_step,
        "resume_matches_newest": resumed_step == newest,
        "temp_files_left_after_kill": len(tmp_left),
        "bitwise_identical_to_oracle": bitwise,
        "pass": bitwise and resumed_step == newest and rc == -9,
    }


def trial_w4_group_kill(trial_id: str, kill_after_range: tuple[float, float], rng: random.Random) -> dict:
    base = common.RUNS / "resume" / trial_id
    shutil.rmtree(base, ignore_errors=True)
    ckpt_dir, run_dir = base / "ckpt", base / "run"
    log = common.RUNS / "resume" / f"{trial_id}.log"
    final = common.REPORTS / "resume" / f"{trial_id}.final.pt"
    final.unlink(missing_ok=True)
    kw = dict(
        **COMMON, micro_batch_size=1, accumulation_steps=2, world_size=4,
        checkpoint_dir=str(ckpt_dir), run_dir=str(run_dir),
        checkpoint_every_steps=3, save_final=str(final),
        result_json=str(common.REPORTS / "resume" / f"{trial_id}.resume.json"),
        tag=trial_id, heartbeat_stale_sec=8,
    )
    proc = common.spawn_workload(log, new_session=True, **kw)
    pgid = os.getpgid(proc.pid)
    # Wait for the first complete checkpoint (all ranks are up and have
    # synchronized) before killing the whole process group.
    if not _wait_first_checkpoint(run_dir, timeout=300.0):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return {"trial": trial_id, "pass": False, "stage": "wait-first-ckpt",
                "root_log": log.read_text(errors="replace")[-3000:]}
    delay = rng.uniform(*kill_after_range)
    common.log(f"[{trial_id}] W=4 root pid={proc.pid} pgid={pgid} first ckpt seen; killpg after {delay:.2f}s")

    def kill_group():
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    killer = threading.Timer(delay, kill_group)
    killer.daemon = True
    killer.start()
    rc = wait_process_dead(proc, timeout=60)
    killer.cancel()
    time.sleep(1.0)
    steps_after_kill = ckpt_steps(ckpt_dir)
    newest = steps_after_kill[-1] if steps_after_kill else None
    # Ensure no rank workers survived the group kill.
    leftover = []
    for pf in (run_dir / "pids").glob("rank*.pid") if (run_dir / "pids").exists() else []:
        try:
            pid = int(pf.read_text().strip())
            os.kill(pid, 0)
            leftover.append(pid)
        except (ProcessLookupError, PermissionError, ValueError):
            pass
    common.log(f"[{trial_id}] group kill root rc={rc}; ckpts={steps_after_kill}; live rank pids={leftover}")

    resume_log = common.RUNS / "resume" / f"{trial_id}.resume.log"
    rproc = common.run_workload(resume_log, timeout=1500, **kw)
    if rproc.returncode != 0 or not final.exists():
        return {"trial": trial_id, "pass": False, "stage": "resume", "rc": rproc.returncode,
                "log_tail": resume_log.read_text(errors="replace")[-4000:]}
    recs = progress_recs(run_dir)
    resume_ev = [r for r in recs if r.get("event") == "resume"]
    resumed_step = resume_ev[-1]["step"] if resume_ev else None
    oracle = common.REPORTS / "resume" / "ref_w4.final.pt"
    bitwise = common.torch_equal_state_dicts(final, oracle)
    return {
        "trial": trial_id, "kind": "w4-sigkill-process-group", "kill_rc": rc,
        "kill_delay_sec": round(delay, 3),
        "checkpoints_after_kill": steps_after_kill,
        "newest_complete_step": newest, "resume_event_step": resumed_step,
        "resume_matches_newest": resumed_step == newest,
        "surviving_rank_pids_after_kill": leftover,
        "bitwise_identical_to_oracle": bitwise,
        "pass": bitwise and resumed_step == newest and not leftover,
    }


def cursor_unit_check() -> dict:
    """Directly verify planner ranges partition the canonical stream."""
    from trainlib.config import TrainConfig
    from trainlib.data import DataPlanner

    class DS:
        def __len__(self):
            return 100000

        def __getitem__(self, i):
            return i

    cfg = TrainConfig(seed=1, micro_batch_size=1, accumulation_steps=8, world_size=1,
                      checkpoint_dir="/tmp/cursor-unit-ckpt")
    p = DataPlanner(DS(), cfg)
    ranges = []
    for s in range(500):
        for gs, ge in p.microbatch_global_ranges(s):
            ranges.append((gs, ge))
    # Every micro range is exactly m wide, consecutive and non-overlapping.
    ok_width = all(ge - gs == 1 for gs, ge in ranges)
    flat = [x for r in ranges for x in range(*r)]
    ok_consecutive = flat == list(range(500 * 8))
    # Simulate crash after boundary c=123: resume planner starts at 123 and
    # its suffix must be exactly positions [123*8, 500*8).
    c = 123
    suffix = []
    for s in range(c, 500):
        for gs, ge in p.microbatch_global_ranges(s):
            suffix.extend(range(gs, ge))
    ok_suffix = suffix == list(range(c * 8, 500 * 8))
    return {"micro_width_ok": ok_width, "prefix_consecutive_no_dup_no_gap": ok_consecutive,
            "resume_suffix_exact": ok_suffix,
            "pass": ok_width and ok_consecutive and ok_suffix}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials-w1", type=int, default=3)
    ap.add_argument("--trials-w4", type=int, default=1)
    ap.add_argument("--seed-rng", type=int, default=20261209)
    args = ap.parse_args()
    rng = random.Random(args.seed_rng)

    common.log("E2 resume bitwise test starting")
    cursor = cursor_unit_check()
    common.log(f"cursor unit check: {cursor}")

    ref_w1 = run_reference(1, "ref_w1", 1, 8)
    ref_w4 = run_reference(4, "ref_w4", 1, 2)

    trials = []
    # Two external random-time kills + one precise during-checkpoint hook, all W=1.
    for i in range(max(0, args.trials_w1 - 1)):
        trials.append(trial_w1_random(f"trial_w1_rand_{i}", (1.0, 10.0), rng))
    trials.append(trial_w1_ckpt_hook("trial_w1_ckptkill", nth_ckpt=2, rng=rng))
    for i in range(args.trials_w4):
        trials.append(trial_w4_group_kill(f"trial_w4_kill_{i}", (3.0, 14.0), rng))

    for t in trials:
        common.log(f"  {t['trial']:22s} pass={t.get('pass')} bitwise={t.get('bitwise_identical_to_oracle')} "
                   f"resume_step={t.get('resume_event_step')} newest={t.get('newest_complete_step')}")

    overall = cursor["pass"] and all(t.get("pass") for t in trials)
    report = {
        "claim": "E2-crash-resume-bitwise",
        "steps": STEPS, "seed": SEED, "optimizer": "sgd-mom",
        "cursor_unit_check": cursor,
        "reference_w1": str(ref_w1), "reference_w4": str(ref_w4),
        "trials": trials, "pass": overall,
        "note": "Bit-identical means torch.equal on every float32 tensor of the "
                "final state dict vs the uninterrupted reference.",
    }
    path = common.write_report("resume_bitwise", report)
    common.log(f"report -> {path}")
    common.log(f"E2 OVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
