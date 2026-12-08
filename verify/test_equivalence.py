#!/usr/bin/env python
"""Claim E1 — "怎么切都是同一个实验" (cross-configuration equivalence).

Runs the same model family / data / seed for 500 optimizer steps in eight
configurations covering every combination of the two axes the team fights
over:

* gradient accumulation (micro=1, accum=8) vs one large batch (micro=8,
  accum=1) — both consume the same 8 canonical samples per step;
* 1 process vs 4 gloo ranks (with matching global batch 8: W=4 uses
  m=1,A=2 or m=2,A=1).

Two data families are covered: fixed-shape classification and variable-length
token sequences padded to a fixed length with a masking pooler.

Each configuration is a REAL subprocess running ``verify/workload.py`` through
the public ``trainlib.run`` API (the W=4 cases exercise the launcher + gloo
path).  Final float32 state dicts are compared against the canonical reference
(accumulate-8 small micro-batches, 1 process).

Gate (the delivered promise): every pair must satisfy the elementwise 1e-6
relative envelope with a float32 zero floor of 1e-7
(``torch.allclose(rtol=1e-6, atol=1e-7)``).  The report also records the
smallest absolute floor actually required (``atol_required``) and raw
relative errors at several parameter-scale thresholds so the margin is
visible.

Usage:  .venv/bin/python verify/test_equivalence.py [--steps 500] [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402

# Each entry: (name, workload kwargs).  global batch = W*A*m must be 8.
FIXED_MATRIX = [
    ("fixed_acc8_m1_w1", dict(scenario="equiv-fixed", micro_batch_size=1, accumulation_steps=8, world_size=1)),
    ("fixed_big_m8_w1", dict(scenario="equiv-fixed", micro_batch_size=8, accumulation_steps=1, world_size=1)),
    ("fixed_acc2_m1_w4", dict(scenario="equiv-fixed", micro_batch_size=1, accumulation_steps=2, world_size=4)),
    ("fixed_big_m2_w4", dict(scenario="equiv-fixed", micro_batch_size=2, accumulation_steps=1, world_size=4)),
]
VARLEN_MATRIX = [
    ("varlen_acc8_m1_w1", dict(scenario="equiv-varlen", micro_batch_size=1, accumulation_steps=8, world_size=1)),
    ("varlen_big_m8_w1", dict(scenario="equiv-varlen", micro_batch_size=8, accumulation_steps=1, world_size=1)),
    ("varlen_acc2_m1_w4", dict(scenario="equiv-varlen", micro_batch_size=1, accumulation_steps=2, world_size=4)),
    ("varlen_big_m2_w4", dict(scenario="equiv-varlen", micro_batch_size=2, accumulation_steps=1, world_size=4)),
]

GATE_RTOL = 1e-6
GATE_ATOL = 1e-7


def run_matrix(matrix, family: str, steps: int, optimizer: str, lr: float,
               out_dir: Path, threads: int) -> list[dict]:
    import shutil
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, kw in matrix:
        final = out_dir / f"{name}.final.pt"
        result_json = out_dir / f"{name}.result.json"
        log = common.RUNS / "equiv" / f"{name}.log"
        # Fresh per-config artifacts every matrix run: never resume from a
        # previous (e.g. --quick) run's checkpoint or append stale metrics.
        shutil.rmtree(out_dir / name, ignore_errors=True)
        final.unlink(missing_ok=True)
        result_json.unlink(missing_ok=True)
        cmd_kw = dict(
            seed=1234, steps=steps, precision="fp32",
            threads_per_rank=threads, optimizer=optimizer, lr=lr,
            checkpoint_dir=str(out_dir / name / "ckpt"),
            run_dir=str(out_dir / name / "run"),
            checkpoint_every_steps=0,
            save_final=str(final),
            result_json=str(result_json),
            tag=name,
        )
        cmd_kw.update(kw)
        common.log(f"running {name}: " + " ".join(
            f"--{k.replace('_','-')} {v}" for k, v in kw.items()))
        t0 = time.time()
        proc = common.run_workload(log, timeout=900, **cmd_kw)
        dt = time.time() - t0
        row = {"name": name, "kwargs": kw, "returncode": proc.returncode,
               "wall_sec": round(dt, 1), "final_exists": final.exists()}
        if proc.returncode != 0 or not final.exists():
            row["error_tail"] = log.read_text(errors="replace")[-3000:] if log.exists() else "no log"
            results.append(row)
            common.log(f"  FAILED rc={proc.returncode} (see {log})")
            continue
        results.append(row)
        common.log(f"  ok in {dt:.1f}s")
    return results


def compare_family(family: str, rows: list[dict], out_dir: Path) -> list[dict]:
    ref_name = rows[0]["name"]
    ref_final = out_dir / f"{ref_name}.final.pt"
    comparisons = []
    for row in rows[1:]:
        name = row["name"]
        cand = out_dir / f"{name}.final.pt"
        if not cand.exists() or not ref_final.exists():
            comparisons.append({"name": name, "skipped": True})
            continue
        stats = common.equivalence_stats(ref_final, cand, rtol=GATE_RTOL)
        gate = stats["allclose_rtol_1e6_atol_1e-7"]
        comparisons.append({"name": name, "reference": ref_name, "gate_pass": gate, **stats})
        common.log(
            f"  {family} {name:22s} vs {ref_name:22s} "
            f"gate(atol={GATE_ATOL:.0e})={'PASS' if gate else 'FAIL'} "
            f"atol_req={stats['atol_required']:.2e} max_abs={stats['max_abs']:.2e} "
            f"rel(|b|>=1e-2)={stats['max_rel_where_abs_b_ge']['0.01']:.2e}"
        )
    return comparisons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=int(__import__("os").environ.get("TRAINLIB_EQ_STEPS", "500")))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--optimizer", default="sgd")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    if args.quick:
        args.steps = 30

    out_dir = common.REPORTS / "equiv"
    out_dir.mkdir(parents=True, exist_ok=True)
    common.log(f"E1 equivalence: steps={args.steps} optimizer={args.optimizer} lr={args.lr} threads={args.threads}")

    all_report = {"claim": "E1-cross-config-equivalence", "steps": args.steps,
                  "optimizer": args.optimizer, "lr": args.lr,
                  "gate": {"rtol": GATE_RTOL, "atol": GATE_ATOL}, "families": {}}
    overall_pass = True

    for family, matrix in (("fixed", FIXED_MATRIX), ("varlen", VARLEN_MATRIX)):
        common.log(f"--- family: {family} ---")
        rows = run_matrix(matrix, family, args.steps, args.optimizer, args.lr,
                          out_dir / family, args.threads)
        run_ok = all(r.get("returncode") == 0 and r.get("final_exists") for r in rows)
        comps = compare_family(family, rows, out_dir / family)
        family_pass = run_ok and all(c.get("gate_pass", False) for c in comps if not c.get("skipped"))
        overall_pass &= family_pass
        all_report["families"][family] = {"runs": rows, "comparisons": comps, "pass": family_pass}

    report_path = common.write_report(
        "equivalence", {**all_report, "pass": overall_pass})
    common.log(f"report -> {report_path}")
    common.log(f"E1 OVERALL: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
