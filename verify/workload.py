#!/usr/bin/env python
"""Canonical verification workload for trainlib.

This is the *caller script* in the delivered verification setup: it builds a
model/dataset/optimizer from ``verify/refmodels.py`` and calls the public
``trainlib.run`` API.  The test drivers launch it once per configuration; for
``--world-size > 1`` trainlib's launcher re-executes this same script once per
rank (worker mode is selected by the ``TRAINLIB_WORKER`` environment marker).

It writes ``--save-final`` (rank 0 only) with the final float32 parameter
state and ``--result-json`` with aggregate timing.  It also supports a
verification-only fault injection callback that SIGKILLs the process during
the Nth checkpoint write.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import trainlib  # noqa: E402
from trainlib import TrainConfig  # noqa: E402
from trainlib.engine import Callback  # noqa: E402
import refmodels as rm  # noqa: E402


class KillDuringCheckpoint(Callback):
    """Test hook: SIGKILL this process shortly after the Nth ckpt begins.

    The timer is armed in ``on_checkpoint_begin``, which runs immediately
    before rank 0 calls ``torch.save``; the random delay is chosen so the kill
    typically lands while the checkpoint file is being written.
    """

    def __init__(self, nth: int, delay_min: float = 0.001, delay_max: float = 0.05):
        self.nth = nth
        self.delay_min = delay_min
        self.delay_max = delay_max
        self.count = 0
        self.armed = False

    def on_checkpoint_begin(self, engine, step):
        self.count += 1
        if self.count == self.nth and not self.armed:
            self.armed = True
            delay = random.uniform(self.delay_min, self.delay_max)
            print(f"[fault] arming SIGKILL in {delay*1000:.1f}ms at checkpoint #{self.count} step {step}",
                  file=sys.stderr, flush=True)
            t = threading.Timer(delay, lambda: os.kill(os.getpid(), signal.SIGKILL))
            t.daemon = True
            t.start()


def build_scenario(args):
    seed = int(args.seed)
    torch.manual_seed(seed)
    scenario = args.scenario

    if scenario in ("equiv-fixed", "resume", "failure-long"):
        model = rm.SmallMLP(dim=16, hidden=int(args.hidden), classes=4, seed=seed)
        dataset = rm.SynthClsDataset(n=int(args.data_n), dim=16, classes=4, seed=2024)
        loss_fn = None
        collate_fn = None
    elif scenario == "equiv-varlen":
        model = rm.VarLenClassifier(vocab=rm.VAR_VOCAB, embed_dim=16, classes=4, seed=seed)
        dataset = rm.VarLenDataset(n=int(args.data_n), vocab=rm.VAR_VOCAB, max_len=rm.VAR_MAX_LEN, seed=2025)
        loss_fn = None  # default cross_entropy on (logits, labels)
        collate_fn = rm.varlen_collate
    elif scenario == "overflow":
        # Poison the dataset sample that canonical position `poison_step` maps
        # to, so exactly that iteration sees fp16-overflowing features.
        from trainlib.data import CanonicalOrder

        n = int(args.data_n)
        order = CanonicalOrder(rm.SynthClsDataset(n=n, dim=16, classes=4, seed=2024), seed)
        poison_idx = int(order.permutation(0)[int(args.poison_step)])
        dataset = rm.SynthClsDataset(
            n=n, dim=16, classes=4, seed=2024, poison=(poison_idx, float(args.poison_scale))
        )
        model = rm.SmallMLP(dim=16, hidden=64, classes=4, seed=seed)
        loss_fn = None
        collate_fn = None
    elif scenario in ("perf", "memory", "ckpt-timing", "soak"):
        model = rm.BigMLP(
            dim=int(args.dim), hidden=int(args.hidden), layers=int(args.layers),
            classes=10, seed=seed,
        )
        dataset = rm.BigSynthDataset(n=int(args.data_n), dim=int(args.dim), classes=10, seed=3030)
        loss_fn = None
        collate_fn = None
    else:
        raise ValueError(f"unknown scenario {scenario}")

    optimizer = rm.build_optimizer(model, kind=args.optimizer, lr=float(args.lr))
    return model, dataset, optimizer, loss_fn, collate_fn


def aggregate_timings(run_dir: Path) -> dict:
    metrics = run_dir / "metrics.jsonl"
    step_times, ckpt_times = [], []
    rss = []
    if metrics.is_file():
        for line in metrics.read_text().splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event") == "step_end" or ("step_time_sec" in rec and rec.get("event") is None):
                if "step_time_sec" in rec:
                    step_times.append(float(rec["step_time_sec"]))
            if rec.get("event") == "ckpt_end":
                ckpt_times.append(float(rec["sec"]))
            if rec.get("rss_kb"):
                rss.append(int(rec["rss_kb"]))
    return {
        "n_step_timed": len(step_times),
        "step_time_mean": sum(step_times) / len(step_times) if step_times else None,
        "step_time_median": sorted(step_times)[len(step_times) // 2] if step_times else None,
        "step_time_max": max(step_times) if step_times else None,
        "ckpt_times": ckpt_times,
        "ckpt_time_mean": sum(ckpt_times) / len(ckpt_times) if ckpt_times else None,
        "rss_kb_last": rss[-1] if rss else None,
        "rss_kb_max": max(rss) if rss else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--accumulation-steps", type=int, default=8)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--threads-per-rank", type=int, default=None)
    ap.add_argument("--checkpoint-dir", default="verify/runs/default/ckpt")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--checkpoint-every-steps", type=int, default=100)
    ap.add_argument("--keep-last-checkpoints", type=int, default=3)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--optimizer", default="sgd-mom")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--data-n", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--poison-step", type=int, default=5)
    ap.add_argument("--poison-scale", type=float, default=1e5)
    ap.add_argument("--loss-scale-init", type=float, default=65536.0)
    ap.add_argument("--loss-scale-max", type=float, default=16777216.0)
    ap.add_argument("--loss-scale-growth-interval", type=int, default=2000)
    ap.add_argument("--heartbeat-stale-sec", type=float, default=8.0)
    ap.add_argument("--gloo-timeout-sec", type=float, default=20.0)
    ap.add_argument("--save-final", default=None)
    ap.add_argument("--result-json", default=None)
    ap.add_argument("--fault-kill-ckpt", type=int, default=0,
                    help="SIGKILL during the Nth checkpoint begin (verification hook)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    run_dir = args.run_dir or str(Path(args.checkpoint_dir) / "_run")
    cfg = TrainConfig(
        seed=args.seed,
        steps=args.steps,
        micro_batch_size=args.micro_batch_size,
        accumulation_steps=args.accumulation_steps,
        world_size=args.world_size,
        precision=args.precision,
        threads_per_rank=args.threads_per_rank,
        checkpoint_dir=args.checkpoint_dir,
        run_dir=run_dir,
        checkpoint_every_steps=args.checkpoint_every_steps,
        keep_last_checkpoints=args.keep_last_checkpoints,
        resume=bool(args.resume),
        loss_scale_init=args.loss_scale_init,
        loss_scale_max=args.loss_scale_max,
        loss_scale_growth_interval=args.loss_scale_growth_interval,
        heartbeat_stale_sec=args.heartbeat_stale_sec,
        gloo_timeout_sec=args.gloo_timeout_sec,
        run_name=args.tag or args.scenario,
    )

    model, dataset, optimizer, loss_fn, collate_fn = build_scenario(args)
    callbacks = []
    if args.fault_kill_ckpt:
        callbacks.append(KillDuringCheckpoint(args.fault_kill_ckpt))

    t0 = time.perf_counter()
    result = trainlib.run(
        model, dataset, optimizer, cfg,
        loss_fn=loss_fn, collate_fn=collate_fn, callbacks=callbacks,
    )
    elapsed = time.perf_counter() - t0
    import resource
    peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    rank = int(os.environ.get("TRAINLIB_RANK", "0"))
    if rank == 0:
        if args.save_final:
            out = Path(args.save_final)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(out))
        if args.result_json:
            agg = aggregate_timings(Path(run_dir))
            payload = {
                "tag": args.tag,
                "scenario": args.scenario,
                "args": vars(args),
                "run_result": result if isinstance(result, dict) else None,
                "elapsed_sec": round(elapsed, 4),
                "rank": rank,
                "peak_rss_kb_ru_maxrss": peak_rss_kb,
                **agg,
            }
            out = Path(args.result_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[workload] wrote result {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
