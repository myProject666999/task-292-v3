#!/usr/bin/env python
"""Claim E5 — gradient accumulation peak memory <= 1.2x the single-microbatch run.

Two W=1 runs use the SAME BigMLP and the SAME micro-batch shape (m=32):

* baseline:  micro=32, accumulation=1  (one small batch per optimizer step);
* accum:    micro=32, accumulation=8 (eight such micro-batches per step).

The library accumulates gradients in-place in ``param.grad`` (each micro's
graph is released immediately after backward) and keeps no extra activation
or gradient buffer, so peak RSS should be essentially identical.  Peak RSS is
taken from ``getrusage(RUSAGE_SELF).ru_maxrss`` inside the workload (true
process high-water mark, KB on Linux) and cross-checked with the per-step
``VmRSS`` samples in metrics.

Gate: ``peak_rss_accum / peak_rss_base <= 1.2``.

Usage: .venv/bin/python verify/test_memory.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402


def run_mem(label: str, accum: int) -> dict:
    out_json = common.REPORTS / "memory" / f"{label}.result.json"
    log = common.RUNS / "memory" / f"{label}.log"
    kw = dict(
        scenario="memory", seed=1234, steps=25,
        micro_batch_size=32, accumulation_steps=accum, world_size=1,
        precision="fp32", threads_per_rank=2, optimizer="sgd", lr=0.05,
        hidden=1024, dim=256, layers=3, data_n=4096,
        checkpoint_dir=str(common.RUNS / "memory" / label / "ckpt"),
        run_dir=str(common.RUNS / "memory" / label / "run"),
        checkpoint_every_steps=0,
        result_json=str(out_json), tag=label,
    )
    proc = common.run_workload(log, timeout=1200, **kw)
    if proc.returncode != 0 or not out_json.exists():
        return {"label": label, "returncode": proc.returncode,
                "log_tail": log.read_text(errors="replace")[-3000:]}
    import json
    data = json.loads(out_json.read_text())
    return {
        "label": label, "returncode": 0,
        "peak_rss_kb": data["peak_rss_kb_ru_maxrss"],
        "peak_rss_mb": round(data["peak_rss_kb_ru_maxrss"] / 1024, 1),
        "rss_kb_max_sampled": data.get("rss_kb_max"),
        "step_time_median": data.get("step_time_median"),
    }


def main() -> int:
    import shutil
    shutil.rmtree(common.RUNS / "memory", ignore_errors=True)
    common.REPORTS.mkdir(parents=True, exist_ok=True)
    (common.REPORTS / "memory").mkdir(exist_ok=True)
    base = run_mem("mem_base_m32_a1", accum=1)
    accum = run_mem("mem_acc_m32_a8", accum=8)
    if base.get("returncode") != 0 or accum.get("returncode") != 0:
        report = {"claim": "E5-memory-accum", "pass": False, "base": base, "accum": accum}
        common.write_report("memory", report)
        common.log(f"E5 FAIL: workload error {base.get('returncode')} {accum.get('returncode')}")
        return 1
    ratio = accum["peak_rss_kb"] / base["peak_rss_kb"]
    sampled_ratio = (
        accum.get("rss_kb_max_sampled") / base.get("rss_kb_max_sampled")
        if accum.get("rss_kb_max_sampled") and base.get("rss_kb_max_sampled") else None
    )
    passed = ratio <= 1.2
    report = {
        "claim": "E5-accumulation-peak-memory",
        "method": "ru_maxrss high-water mark; identical micro shape m=32; "
                  "base A=1 vs accum A=8",
        "base": base, "accum": accum,
        "peak_rss_ratio": round(ratio, 4),
        "sampled_rss_ratio": round(sampled_ratio, 4) if sampled_ratio else None,
        "gate_ratio_max": 1.2,
        "pass": passed,
    }
    common.write_report("memory", report)
    common.log(f"E5 memory: base={base['peak_rss_mb']}MB accum={accum['peak_rss_mb']}MB "
               f"ratio={ratio:.3f} (sampled {sampled_ratio:.3f}) gate<=1.2 -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
