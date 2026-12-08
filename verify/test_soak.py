#!/usr/bin/env python
"""Claim E8 — memory does not grow during continuous training.

Runs the BigMLP workload for ``--steps`` steps with checkpoint rotation
(keep 3) and analyses the per-step ``VmRSS`` samples the engine writes to
``metrics.jsonl``.  After an initial warm-up (allocator/oneDNN caches settle)
we fit a linear slope over the last 80% of samples and compare the median RSS
of the first and last measurement windows.

The default compressed run (4000 steps) is a leak *screening* test; the
literal 24-hour run is driven by ``verify/run_soak_24h.sh`` (same analysis
with a long step count).  A correct loop keeps all per-step structures
bounded (events are streamed to JSONL, no per-step tensor/history lists are
retained).

Gate: the fitted slope over the last 80% must be below
``--gate-slope-mb-per-1k`` MB per 1000 steps (default 5.0) and the
last-window median must not exceed the first-window median by more than
``--gate-growth-mb`` (default 256 MB).

Usage: .venv/bin/python verify/test_soak.py [--steps 4000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402


def linear_slope(xs, ys) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--checkpoint-every", type=int, default=200)
    ap.add_argument("--micro", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--gate-slope-mb-per-1k", type=float, default=5.0)
    ap.add_argument("--gate-growth-mb", type=float, default=256.0)
    args = ap.parse_args()
    import shutil
    shutil.rmtree(common.RUNS / "soak", ignore_errors=True)

    run_dir = common.RUNS / "soak" / "run"
    ckpt_dir = common.RUNS / "soak" / "ckpt"
    log = common.RUNS / "soak" / "run.log"
    out_json = common.REPORTS / "soak.result.json"
    common.REPORTS.mkdir(parents=True, exist_ok=True)

    kw = dict(
        scenario="soak", seed=1234, steps=args.steps,
        micro_batch_size=args.micro, accumulation_steps=1, world_size=1,
        precision="fp32", threads_per_rank=args.threads, optimizer="sgd-mom", lr=0.05,
        hidden=args.hidden, dim=256, layers=args.layers, data_n=8192,
        checkpoint_dir=str(ckpt_dir), run_dir=str(run_dir),
        checkpoint_every_steps=args.checkpoint_every, keep_last_checkpoints=3,
        result_json=str(out_json), tag="soak",
    )
    proc = common.run_workload(log, timeout=10000, **kw)
    if proc.returncode != 0:
        common.write_report("soak", {"pass": False, "rc": proc.returncode,
                                     "log_tail": log.read_text(errors="replace")[-4000:]})
        common.log("E8 FAIL: soak workload failed")
        return 1

    recs = common.read_jsonl(run_dir / "metrics.jsonl")
    series = [(int(r["step"]), int(r["rss_kb"])) for r in recs
              if r.get("event") == "step_end" and r.get("rss_kb")]
    if len(series) < 50:
        common.write_report("soak", {"pass": False, "reason": "too few RSS samples",
                                     "n": len(series)})
        return 1
    steps = [s for s, _ in series]
    rss_mb = [r / 1024.0 for _, r in series]
    cut = int(len(series) * 0.2)
    tail_x = list(range(cut, len(series)))
    tail_y = rss_mb[cut:]
    slope_mb_per_step = linear_slope(tail_x, tail_y)
    slope_mb_per_1k = slope_mb_per_step * 1000.0
    w = max(1, len(rss_mb) // 10)
    first_med = sorted(rss_mb[:w])[w // 2]
    last_med = sorted(rss_mb[-w:])[w // 2]
    growth_mb = last_med - first_med
    peak_mb = max(rss_mb)
    import json
    result_json = json.loads(out_json.read_text()) if out_json.is_file() else {}
    ru_peak_mb = result_json.get("peak_rss_kb_ru_maxrss", 0) / 1024.0

    slope_ok = abs(slope_mb_per_1k) <= args.gate_slope_mb_per_1k
    growth_ok = growth_mb <= args.gate_growth_mb
    passed = slope_ok and growth_ok
    report = {
        "claim": "E8-long-run-memory-flat",
        "steps": args.steps, "rss_samples": len(series),
        "rss_first_window_median_mb": round(first_med, 1),
        "rss_last_window_median_mb": round(last_med, 1),
        "rss_growth_mb": round(growth_mb, 1),
        "rss_peak_sampled_mb": round(peak_mb, 1),
        "ru_maxrss_peak_mb": round(ru_peak_mb, 1),
        "tail_slope_mb_per_1k_steps": round(slope_mb_per_1k, 4),
        "gate_slope_max_mb_per_1k": args.gate_slope_mb_per_1k,
        "gate_growth_max_mb": args.gate_growth_mb,
        "slope_pass": slope_ok, "growth_pass": growth_ok,
        "pass": passed,
        "extrapolation_note": "Compressed screening run; verify/run_soak_24h.sh runs the "
                             "literal 24h-duration soak with the same analysis.",
    }
    common.write_report("soak", report)
    # Persist the raw series for the record (small).
    (common.REPORTS / "soak_rss_series.csv").write_text(
        "step,rss_mb\n" + "\n".join(f"{s},{r:.2f}" for s, r in zip(steps, rss_mb)),
        encoding="utf-8")
    common.log(f"E8 soak: {args.steps} steps, RSS {first_med:.0f}->{last_med:.0f} MB "
               f"(growth {growth_mb:+.1f}), tail slope {slope_mb_per_1k:+.3f} MB/1k "
               f"peak(ru_maxrss)={ru_peak_mb:.0f}MB -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
