#!/usr/bin/env python
"""Claim E3 — fp16 overflow: the offending step leaves parameters unchanged
and training recovers without any NaN cascade.

Two parts:

1. In-process deterministic overflow scenario (W=1, fp16 autocast, dynamic
   loss scaling): the dataset contains one poisoned sample with feature
   magnitude 1e5 placed at canonical iteration 5 (via the same CanonicalOrder
   the library uses).  A callback snapshots the parameter state at every
   successful step and, crucially, compares against the previous good state
   *inside the overflow callback* (the invariant "that step changed nothing"
   must be observed at the event, before later successful steps update the
   model).  We assert:
     - exactly one overflow event, at iteration 5 (a conservative initial
       loss scale keeps normal fp16 steps finite; the poison's fp16 forward
       overflows independent of the scale);
     - the parameter state at the overflow event is torch.equal to the state
       after the previous successful step;
     - final parameters are all finite and differ from the pre-overflow state
       (training continued and learned on clean samples);
     - mean CE on clean training samples (excluding the poison) drops versus
       the freshly initialized model.
2. Subprocess combo smoke: fp16 + 4 gloo ranks + accumulation on normal data
   with a conservative scale completes, produces finite parameters and no
   overflow vote (exercises the collective overflow decision and the
   fp16/DDP/accumulation combination).

Usage: .venv/bin/python verify/test_overflow.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common  # noqa: E402
import refmodels as rm  # noqa: E402
import workload as wl  # noqa: E402
import trainlib  # noqa: E402
from trainlib import TrainConfig  # noqa: E402
from trainlib.engine import Callback  # noqa: E402


class OverflowRecorder(Callback):
    def __init__(self):
        self.last_good_sd = None
        self.last_good_step = None
        self.step_losses = []
        self.overflow_events = []
        self.overflow_sd = None
        self.unchanged_at_event = []
        self.pre_overflow_sd = None

    @staticmethod
    def _snapshot(model):
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def on_step_end(self, engine, step, info):
        self.last_good_sd = self._snapshot(engine.model)
        self.last_good_step = step
        self.step_losses.append({"committed_step": step, "loss": float(info["loss"]),
                                  "scale": float(info.get("scale", 1.0))})

    def on_overflow(self, engine, attempt, scale_after):
        cur = self._snapshot(engine.model)
        unchanged = self.last_good_sd is not None and state_equal(cur, self.last_good_sd)
        self.unchanged_at_event.append(bool(unchanged))
        if self.pre_overflow_sd is None and self.last_good_sd is not None:
            self.pre_overflow_sd = {k: v.clone() for k, v in self.last_good_sd.items()}
        self.overflow_events.append({"iter": int(engine.step), "attempt": attempt,
                                     "scale_after": float(scale_after),
                                     "params_unchanged_at_event": bool(unchanged)})
        self.overflow_sd = cur


def state_equal(a: dict, b: dict) -> bool:
    return a is not None and b is not None and set(a) == set(b) and all(
        torch.equal(a[k], b[k]) for k in a)


def clean_eval_loss(model, dataset, exclude_idx: int, n: int = 200) -> float:
    """Mean CE over the first ``n`` dataset rows except the poisoned index."""
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(n):
            if i == exclude_idx:
                continue
            x, y = dataset[i]
            out = model(x.unsqueeze(0))
            tot += float(F.cross_entropy(out, torch.tensor([y])).item())
            cnt += 1
    model.train()
    return tot / cnt


def run_overflow_case() -> dict:
    import shutil
    out_dir = common.REPORTS / "overflow"
    run_dir = common.RUNS / "overflow_w1" / "run"
    ckpt_dir = common.RUNS / "overflow_w1" / "ckpt"
    shutil.rmtree(common.RUNS / "overflow_w1", ignore_errors=True)
    for d in (out_dir, run_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    poison_step = 5
    args = SimpleNamespace(
        scenario="overflow", seed=1234, data_n=1024, poison_step=poison_step,
        poison_scale=1e5, hidden=64, dim=256, layers=3,
        optimizer="sgd", lr=0.1,
    )
    model, dataset, optimizer, loss_fn, collate_fn = wl.build_scenario(args)
    # The poisoned dataset index is perm[poison_step] (same order the engine
    # builds from the same seed); recover it for the clean-eval exclusion.
    from trainlib.data import CanonicalOrder
    poison_idx = int(CanonicalOrder(dataset, 1234).permutation(0)[poison_step])
    loss_init = clean_eval_loss(model, dataset, poison_idx)

    rec = OverflowRecorder()
    cfg = TrainConfig(
        seed=1234, steps=80, micro_batch_size=1, accumulation_steps=1, world_size=1,
        precision="fp16", threads_per_rank=1,
        checkpoint_dir=str(ckpt_dir), run_dir=str(run_dir),
        checkpoint_every_steps=0,
        # Conservative scale + long growth interval: normal fp16 steps stay
        # finite; the 1e5-feature poison overflows the fp16 forward directly.
        loss_scale_init=512.0, loss_scale_min=1.0, loss_scale_max=16777216.0,
        loss_scale_growth_interval=2000,
    )
    result = trainlib.run(model, dataset, optimizer, cfg, callbacks=[rec])

    final_sd = rec._snapshot(model)
    all_finite = all(bool(torch.isfinite(v).all()) for v in final_sd.values())
    event_ok = len(rec.overflow_events) == 1 and rec.overflow_events[0]["iter"] == poison_step
    unchanged_ok = bool(rec.unchanged_at_event) and all(rec.unchanged_at_event)
    continued_after = rec.pre_overflow_sd is not None and not state_equal(final_sd, rec.pre_overflow_sd)
    loss_trained = clean_eval_loss(model, dataset, poison_idx)
    # Recovery proof: after the skipped step the run keeps learning on clean
    # samples; require a clear (>=5%) CE reduction over the fresh init model.
    recovered_learning = loss_trained < 0.95 * loss_init
    loss_drop_pct = round(100.0 * (loss_init - loss_trained) / loss_init, 2)

    report = {
        "case": "fp16-poison-overflow-w1",
        "poison_canonical_step": poison_step,
        "poison_dataset_index": poison_idx,
        "run_result": result,
        "overflow_events": rec.overflow_events,
        "step_losses": rec.step_losses,
        "loss_init_clean_eval": loss_init,
        "loss_trained_clean_eval": loss_trained,
        "clean_eval_loss_drop_pct": loss_drop_pct,
        "checks": {
            "exactly_one_overflow_at_poison_iter": event_ok,
            "params_unchanged_at_overflow_event": unchanged_ok,
            "final_params_all_finite": all_finite,
            "training_continued_after_skip": continued_after,
            "clean_eval_loss_dropped_5pct": recovered_learning,
        },
        "pass": event_ok and unchanged_ok and all_finite and continued_after and recovered_learning,
    }
    common.write_report("overflow_w1", report)
    common.log(
        f"[overflow-w1] events={rec.overflow_events} "
        f"unchanged_at_event={unchanged_ok} finite={all_finite} continued={continued_after} "
        f"eval_loss {loss_init:.4f} -> {loss_trained:.4f} (drop {loss_drop_pct}%) pass={report['pass']}"
    )
    return report


def run_fp16_w4_combo() -> dict:
    import shutil
    shutil.rmtree(common.RUNS / "overflow" / "fp16_w4_ckpt", ignore_errors=True)
    shutil.rmtree(common.RUNS / "overflow" / "fp16_w4_run", ignore_errors=True)
    out_final = common.REPORTS / "overflow" / "fp16_w4.final.pt"
    out_final.unlink(missing_ok=True)
    result_json = common.REPORTS / "overflow" / "fp16_w4.result.json"
    log = common.RUNS / "overflow" / "fp16_w4.log"
    kw = dict(
        scenario="equiv-fixed", seed=1234, steps=40,
        micro_batch_size=1, accumulation_steps=2, world_size=4,
        precision="fp16", threads_per_rank=1, optimizer="sgd", lr=0.05,
        hidden=64, data_n=1024,
        loss_scale_init=128.0, loss_scale_growth_interval=2000,
        checkpoint_dir=str(common.RUNS / "overflow" / "fp16_w4_ckpt"),
        run_dir=str(common.RUNS / "overflow" / "fp16_w4_run"),
        checkpoint_every_steps=0,
        save_final=str(out_final), result_json=str(result_json), tag="fp16_w4",
    )
    proc = common.run_workload(log, timeout=900, **kw)
    ok_rc = proc.returncode == 0 and out_final.exists()
    finite = False
    n_overflow = None
    if out_final.exists():
        sd = torch.load(str(out_final), map_location="cpu", weights_only=False)
        finite = all(bool(torch.isfinite(v).all()) for v in sd.values())
        recs = common.read_jsonl(common.RUNS / "overflow" / "fp16_w4_run" / "progress.jsonl")
        n_overflow = sum(1 for r in recs if r.get("event") == "overflow")
    report = {
        "case": "fp16-ddp-w4-combo",
        "returncode": proc.returncode,
        "final_exists": out_final.exists(),
        "final_all_finite": finite,
        "overflow_events": n_overflow,
        "log_tail": log.read_text(errors="replace")[-2000:] if log.exists() else "",
        "pass": ok_rc and finite and (n_overflow == 0),
    }
    common.write_report("overflow_fp16_w4", report)
    common.log(f"[overflow-w4] rc={proc.returncode} finite={finite} overflows={n_overflow} pass={report['pass']}")
    return report


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-w4", action="store_true")
    args = ap.parse_args()
    r1 = run_overflow_case()
    r2 = {"pass": True, "skipped": True} if args.skip_w4 else run_fp16_w4_combo()
    overall = r1["pass"] and r2["pass"]
    common.write_report("overflow", {"claim": "E3-fp16-overflow-recovery",
                                     "w1_poison": r1, "w4_combo": r2, "pass": overall})
    common.log(f"E3 OVERALL: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
