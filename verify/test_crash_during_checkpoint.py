#!/usr/bin/env python
"""Claim E2b — SIGKILL lands *while a checkpoint file is being written*.

The main E2 suite (`test_resume_bitwise.py`) kills at random moments and via
a checkpoint-begin hook; this script makes the mid-write case deterministic:

1. Run an uninterrupted 120-step reference (SmallMLP hidden=256, SGD+momentum,
   m=1/A=8/W=1, checkpoint every 10) and save its final state dict as oracle.
2. Start the same workload in a trial directory.  A watcher thread polls the
   checkpoint directory; once at least two complete checkpoints exist it arms
   and kills the process with SIGKILL the moment a ``*.pt.tmp.*`` temp file
   has grown past 4 KiB (i.e. ``torch.save`` is mid-write).
3. Snapshot the complete checkpoints and the leftover partial temp file, then
   restart the identical command (auto-resume).  Assert the resume step equals
   the newest *complete* checkpoint after the kill and that the resumed final
   parameters are bit-identical (``torch.equal``) to the oracle.

This proves a partially-written checkpoint is never selected and the atomic
tmp+rename protocol yields a bit-exact continuation from the last good boundary.

Usage: .venv/bin/python verify/test_crash_during_checkpoint.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402
from trainlib.checkpoint import list_checkpoints  # noqa: E402

STEPS = 120
EVERY = 10


def build_kw(label: str, ckpt_dir: Path, run_dir: Path, final: Path, result: Path) -> dict:
    return dict(
        scenario="resume", seed=1234, steps=STEPS,
        micro_batch_size=1, accumulation_steps=8, world_size=1,
        precision="fp32", threads_per_rank=1, optimizer="sgd-mom", lr=0.05,
        hidden=256, data_n=1024,
        checkpoint_dir=str(ckpt_dir), run_dir=str(run_dir),
        checkpoint_every_steps=EVERY, keep_last_checkpoints=3,
        save_final=str(final), result_json=str(result), tag=label,
    )


def watch_and_kill(proc, ckpt_dir: Path, state: dict, stop_after: float = 300.0) -> None:
    """Kill proc when a checkpoint temp file is observed mid-write."""
    t0 = time.monotonic()
    armed = False
    while time.monotonic() - t0 < stop_after:
        if proc.poll() is not None:
            state["ended_early"] = True
            return
        try:
            finals = list_checkpoints(ckpt_dir)
            if not armed and len(finals) >= 2:
                armed = True
                state["armed_at_steps"] = sorted(
                    int(p.name.split("-")[1].split(".")[0]) for p in finals)
            if armed:
                for p in ckpt_dir.iterdir():
                    if ".pt.tmp" in p.name and p.is_file():
                        size = p.stat().st_size
                        if size > 4096:
                            state["saw_tmp"] = True
                            state["tmp_path"] = p.name
                            state["tmp_size"] = size
                            state["armed_complete_steps"] = sorted(
                                int(q.name.split("-")[1].split(".")[0]) for q in list_checkpoints(ckpt_dir))
                            proc.kill()
                            state["kill_sent"] = True
                            return
        except FileNotFoundError:
            pass
        except Exception as exc:  # pragma: no cover - watcher must not die silently
            state["watcher_error"] = repr(exc)
        time.sleep(0.005)
    state["watch_timeout"] = True


def main() -> int:
    import shutil
    base = common.RUNS / "ckpt-write-kill"
    shutil.rmtree(base, ignore_errors=True)
    common.REPORTS.mkdir(parents=True, exist_ok=True)

    ref_ckpt, ref_run = base / "ref_ckpt", base / "ref_run"
    trial_ckpt, trial_run = base / "trial_ckpt", base / "trial_run"
    ref_final = common.REPORTS / "ckptwrite_ref.final.pt"
    trial_final = common.REPORTS / "ckptwrite_trial.final.pt"
    ref_result = common.REPORTS / "ckptwrite_ref.result.json"
    trial_result = common.REPORTS / "ckptwrite_trial.result.json"
    ref_final.unlink(missing_ok=True)
    trial_final.unlink(missing_ok=True)

    # 1) uninterrupted oracle
    ref_log = common.RUNS / "ckpt-write-kill-ref.log"
    common.log("E2b reference run (120 steps, hidden=256) ...")
    rp = common.run_workload(ref_log, timeout=1800,
                             **build_kw("ckptwrite-ref", ref_ckpt, ref_run, ref_final, ref_result))
    if rp.returncode != 0 or not ref_final.exists():
        common.write_report("crash_during_checkpoint",
                            {"pass": False, "stage": "reference", "rc": rp.returncode,
                             "log_tail": ref_log.read_text(errors="replace")[-4000:]})
        common.log("E2b FAIL: reference failed")
        return 1
    common.log("E2b reference done")

    # 2) watched trial
    trial_log = common.RUNS / "ckpt-write-kill-trial.log"
    proc = common.spawn_workload(trial_log, **build_kw(
        "ckptwrite-trial", trial_ckpt, trial_run, trial_final, trial_result))
    state: dict = {}
    watcher = threading.Thread(target=watch_and_kill, args=(proc, trial_ckpt, state), daemon=True)
    watcher.start()
    try:
        rc = proc.wait(timeout=360)
    except Exception:
        proc.kill()
        rc = proc.wait()
    watcher.join(timeout=5)
    time.sleep(0.8)

    complete_after_kill = sorted(
        int(p.name.split("-")[1].split(".")[0]) for p in list_checkpoints(trial_ckpt))
    tmp_left = [p.name for p in trial_ckpt.glob("*.tmp*")] if trial_ckpt.is_dir() else []
    newest = complete_after_kill[-1] if complete_after_kill else None
    common.log(f"E2b kill: rc={rc} state={state} complete={complete_after_kill} tmp={tmp_left}")

    if not state.get("saw_tmp") or rc != -9 or newest is None:
        report = {"claim": "E2b-kill-during-checkpoint-write", "pass": False,
                  "stage": "crash-injection", "rc": rc, "state": state,
                  "complete_after_kill": complete_after_kill, "tmp_left": tmp_left,
                  "trial_log_tail": trial_log.read_text(errors="replace")[-4000:]}
        common.write_report("crash_during_checkpoint", report)
        return 1

    # 3) restart (auto-resume from newest complete checkpoint)
    resume_log = common.RUNS / "ckpt-write-kill-resume.log"
    rproc = common.run_workload(resume_log, timeout=1800,
                               **build_kw("ckptwrite-resume", trial_ckpt, trial_run,
                                          trial_final, trial_result))
    if rproc.returncode != 0 or not trial_final.exists():
        common.write_report("crash_during_checkpoint",
                            {"pass": False, "stage": "resume", "rc": rproc.returncode,
                             "log_tail": resume_log.read_text(errors="replace")[-4000:]})
        common.log("E2b FAIL: resume failed")
        return 1

    recs = common.read_jsonl(trial_run / "progress.jsonl")
    resume_ev = [r for r in recs if r.get("event") == "resume"]
    resumed_step = resume_ev[-1]["step"] if resume_ev else None
    bitwise = common.torch_equal_state_dicts(trial_final, ref_final)

    passed = (
        state.get("saw_tmp") is True
        and rc == -9
        and len(tmp_left) >= 1
        and resumed_step == newest
        and bitwise
    )
    report = {
        "claim": "E2b-sigkill-during-checkpoint-write",
        "pass": passed,
        "injection": state,
        "kill_returncode": rc,
        "complete_checkpoints_after_kill": complete_after_kill,
        "newest_complete_step": newest,
        "partial_temp_files_left": tmp_left,
        "resume_event_step": resumed_step,
        "resume_matches_newest_complete": resumed_step == newest,
        "bitwise_identical_to_oracle": bitwise,
        "oracle_steps": STEPS,
    }
    common.write_report("crash_during_checkpoint", report)
    common.log(f"E2b OVERALL: {'PASS' if passed else 'FAIL'} "
               f"(midwrite={state.get('saw_tmp')}, newest={newest}, resume={resumed_step}, bitwise={bitwise})")

    # hygiene
    try:
        proc.kill()
    except Exception:
        pass
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
