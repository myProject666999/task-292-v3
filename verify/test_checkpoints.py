#!/usr/bin/env python
"""Claim E6 — checkpoint retention and checkpoint-write latency.

Runs BigMLP for 30 steps with a checkpoint every 5 steps and
``keep_last_checkpoints=3``.  Asserts:

1. Exactly the newest 3 ``ckpt-*.pt`` files remain (steps 20, 25, 30) and no
   ``*.tmp*`` leftovers exist after clean completion.
2. The median checkpoint write time (engine-recorded, includes torch.save +
   fsync + atomic rename + dir fsync) is <= 2x the median training-step time
   (the engine's step clock excludes the checkpoint write).

The timing comparison uses a large micro-batch so compute dominates the
fixed-cost checkpoint serialization; both numbers are reported raw.

Usage: .venv/bin/python verify/test_checkpoints.py
"""

from __future__ import annotations

import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402
from trainlib.checkpoint import list_checkpoints  # noqa: E402


def main() -> int:
    shutil.rmtree(common.RUNS / "ckpt-timing", ignore_errors=True)
    ckpt_dir = common.RUNS / "ckpt-timing" / "ckpt"
    run_dir = common.RUNS / "ckpt-timing" / "run"
    log = common.RUNS / "ckpt-timing" / "run.log"
    out_json = common.REPORTS / "ckpt_timing.result.json"
    common.REPORTS.mkdir(parents=True, exist_ok=True)

    kw = dict(
        scenario="ckpt-timing", seed=1234, steps=30,
        micro_batch_size=256, accumulation_steps=1, world_size=1,
        precision="fp32", threads_per_rank=2, optimizer="sgd-mom", lr=0.05,
        hidden=1024, dim=256, layers=3, data_n=8192,
        checkpoint_dir=str(ckpt_dir), run_dir=str(run_dir),
        checkpoint_every_steps=5, keep_last_checkpoints=3,
        result_json=str(out_json), tag="ckpt-timing",
    )
    proc = common.run_workload(log, timeout=1200, **kw)
    if proc.returncode != 0:
        common.write_report("checkpoints", {"pass": False, "rc": proc.returncode,
                                            "log_tail": log.read_text(errors="replace")[-4000:]})
        common.log("E6 FAIL: workload failed")
        return 1

    ckpts = list_checkpoints(ckpt_dir)
    steps_on_disk = sorted(int(p.name.split("-")[1].split(".")[0]) for p in ckpts)
    tmp_left = list(ckpt_dir.glob("*.tmp*"))
    recs = common.read_jsonl(run_dir / "metrics.jsonl")
    step_times = [float(r["step_time_sec"]) for r in recs if r.get("event") == "step_end"]
    ckpt_times = [float(r["sec"]) for r in recs if r.get("event") == "ckpt_end"]
    step_med = statistics.median(step_times)
    ckpt_med = statistics.median(ckpt_times)
    ratio = ckpt_med / step_med if step_med else None

    retention_ok = steps_on_disk == [20, 25, 30]
    no_tmp = len(tmp_left) == 0
    timing_ok = ratio is not None and ratio <= 2.0
    # Also check every individual checkpoint write vs 2x median step (stricter
    # operational reading); report but gate on medians per the spec wording.
    per_ckpt_ratios = [c / step_med for c in ckpt_times]

    report = {
        "claim": "E6-checkpoint-retention-and-latency",
        "steps_on_disk": steps_on_disk,
        "expected": [20, 25, 30],
        "retention_exactly_last_3": retention_ok,
        "temp_files_left": len(tmp_left),
        "no_temp_leftover": no_tmp,
        "step_time_median_sec": step_med,
        "ckpt_times_sec": ckpt_times,
        "ckpt_time_median_sec": ckpt_med,
        "ckpt_to_step_median_ratio": ratio,
        "per_checkpoint_ratio_vs_step_median": per_ckpt_ratios,
        "gate_ratio_max": 2.0,
        "timing_pass": timing_ok,
        "pass": retention_ok and no_tmp and timing_ok,
    }
    common.write_report("checkpoints", report)
    common.log(f"E6: ckpts={steps_on_disk} tmp={len(tmp_left)} "
               f"step_med={step_med:.4f}s ckpt_med={ckpt_med:.4f}s ratio={ratio:.2f} "
               f"pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
