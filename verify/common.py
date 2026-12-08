"""Shared helpers for the trainlib verification scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_DIR = REPO_ROOT / "verify"
REPORTS = VERIFY_DIR / "reports"
RUNS = VERIFY_DIR / "runs"
PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")
WORKLOAD = VERIFY_DIR / "workload.py"

REPORTS.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)


def env_for() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def workload_cmd(**kw: Any) -> List[str]:
    """Build the workload command line from keyword args (dashes converted)."""
    cmd = [PYTHON, "-I", str(WORKLOAD)]
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                cmd.append(flag)
        else:
            cmd.append(flag)
            cmd.append(str(v))
    return cmd


def run_workload(
    log_path: Path,
    timeout: float = 600.0,
    **kw: Any,
) -> subprocess.CompletedProcess:
    """Run the workload to completion; capture combined output to log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = workload_cmd(**kw)
    with open(log_path, "wb") as lf:
        proc = subprocess.run(
            cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT),
            env=env_for(), timeout=timeout,
        )
    return proc


def spawn_workload(log_path: Path, new_session: bool = False, **kw: Any) -> subprocess.Popen:
    """Start the workload without waiting (for crash/failure tests)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = workload_cmd(**kw)
    lf = open(log_path, "wb")
    kwargs: Dict[str, Any] = dict(
        stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT), env=env_for(),
    )
    if new_session:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def wait_for_event(progress_path: Path, event: str, timeout: float = 120.0,
                   predicate=None, since: int = 0) -> Optional[Dict[str, Any]]:
    """Tail progress.jsonl until an event of the given type appears."""
    t0 = time.time()
    seen = since
    while time.time() - t0 < timeout:
        recs = read_jsonl(progress_path)
        while seen < len(recs):
            rec = recs[seen]
            seen += 1
            if rec.get("event") == event and (predicate is None or predicate(rec)):
                return rec
        time.sleep(0.2)
    return None


def wait_until(predicate, timeout: float = 120.0, interval: float = 0.2) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if predicate():
                return True
        except Exception:
            pass
        time.sleep(interval)
    return False


def load_state_dict(path: Path) -> Dict[str, Any]:
    import torch

    return torch.load(str(path), map_location="cpu", weights_only=False)


def compare_state_dicts(a: Path, b: Path) -> Dict[str, Any]:
    """Elementwise float32 relative-error comparison.

    Returns per-tensor and aggregate statistics.  The gate uses
    ``max_rel = max_i |a_i-b_i| / (|b_i| + floor)`` with a fixed floor of
    1e-8 on the denominator, and also reports the raw denominator-free max
    relative error over elements with ``|b_i| >= 1e-6``.
    """
    import torch

    sa = torch.load(str(a), map_location="cpu", weights_only=False)
    sb = torch.load(str(b), map_location="cpu", weights_only=False)
    assert set(sa.keys()) == set(sb.keys()), "state dict key mismatch"
    max_rel_floored = 0.0
    max_rel_raw = 0.0
    max_abs = 0.0
    worst = None
    n_elements = 0
    per_tensor = {}
    for k in sa:
        ta = sa[k].detach().float()
        tb = sb[k].detach().float()
        if ta.shape != tb.shape:
            raise AssertionError(f"shape mismatch for {k}: {ta.shape} vs {tb.shape}")
        diff = (ta - tb).abs()
        abs_max = float(diff.max().item())
        max_abs = max(max_abs, abs_max)
        denom_floor = tb.abs() + 1e-8
        rel_f = float((diff / denom_floor).max().item())
        max_rel_floored = max(max_rel_floored, rel_f)
        mask = tb.abs() >= 1e-6
        rel_raw = 0.0
        if mask.any():
            rel_raw = float((diff[mask] / tb[mask].abs()).max().item())
            max_rel_raw = max(max_rel_raw, rel_raw)
        n_elements += int(ta.numel())
        per_tensor[k] = {
            "max_abs": abs_max,
            "max_rel_floored": rel_f,
            "max_rel_raw_small_denom_filtered": rel_raw,
        }
        if rel_f >= max_rel_floored or (worst is None):
            if rel_f >= (per_tensor.get(worst, {}).get("max_rel_floored", -1) if worst else -1):
                worst = k
    return {
        "tensors": len(sa),
        "elements": n_elements,
        "max_abs": max_abs,
        "max_rel_floored": max_rel_floored,
        "max_rel_raw": max_rel_raw,
        "worst_tensor": worst,
        "per_tensor": per_tensor,
    }


def torch_equal_state_dicts(a: Path, b: Path) -> bool:
    import torch

    sa = torch.load(str(a), map_location="cpu", weights_only=False)
    sb = torch.load(str(b), map_location="cpu", weights_only=False)
    if set(sa.keys()) != set(sb.keys()):
        return False
    for k in sa:
        if not torch.equal(sa[k].detach(), sb[k].detach()):
            return False
    return True


def equivalence_stats(a: Path, b: Path, rtol: float = 1e-6) -> Dict[str, Any]:
    """Strict cross-configuration equivalence statistics.

    The promise is an elementwise relative error <= ``rtol`` in float32.
    Relative error is undefined at parameters exactly zero / near zero, so we
    report the envelope as ``|a-b| <= rtol*|b| + A`` and return the smallest
    absolute floor ``A_req`` that makes the inequality hold for every element
    (equivalently ``torch.allclose(rtol=rtol, atol=A_req)``).  We also report
    the raw max relative error over parameters with ``|b|`` above thresholds
    and the global max absolute difference.
    """
    import torch

    sa = torch.load(str(a), map_location="cpu", weights_only=False)
    sb = torch.load(str(b), map_location="cpu", weights_only=False)
    assert set(sa.keys()) == set(sb.keys()), "state dict key mismatch"
    a_req = 0.0
    max_abs = 0.0
    raw_rel = {1e-3: 0.0, 1e-2: 0.0, 1e-1: 0.0, 1.0: 0.0}
    worst_raw = None
    n_el = 0
    for k in sa:
        ta = sa[k].detach().float()
        tb = sb[k].detach().float()
        d = (ta - tb).abs()
        n_el += int(ta.numel())
        max_abs = max(max_abs, float(d.max().item()))
        a_req = max(a_req, float((d - rtol * tb.abs()).max().item()))
        fb, fd = tb.flatten(), d.flatten()
        for thr in raw_rel:
            m = fb.abs() >= thr
            if m.any():
                raw_rel[thr] = max(raw_rel[thr], float((fd[m] / fb[m].abs()).max().item()))
        m = fb.abs() > 0
        if m.any():
            r = fd[m] / fb[m].abs()
            mr = float(r.max().item())
            if worst_raw is None or mr > worst_raw[0]:
                j = int(r.argmax().item())
                worst_raw = (mr, k, float(fb[m][j].item()), float(fd[m][j].item()))
    return {
        "rtol": rtol,
        "atol_required": max(0.0, a_req),
        "max_abs": max_abs,
        "max_rel_where_abs_b_ge": {str(t): v for t, v in raw_rel.items()},
        "strict_raw_max_rel_all_nonzero": worst_raw[0] if worst_raw else None,
        "strict_raw_worst": (
            {"tensor": worst_raw[1], "b": worst_raw[2], "diff": worst_raw[3]}
            if worst_raw else None
        ),
        "elements": n_el,
        "allclose_rtol_1e6_atol_1e-7": bool(_allclose(sa, sb, 1e-6, 1e-7)),
        "allclose_rtol_1e6_atol_1e-6": bool(_allclose(sa, sb, 1e-6, 1e-6)),
    }


def _allclose(sa: Dict[str, Any], sb: Dict[str, Any], rtol: float, atol: float) -> bool:
    import torch

    for k in sa:
        if not torch.allclose(sa[k].detach().float(), sb[k].detach().float(), rtol=rtol, atol=atol):
            return False
    return True


def write_report(name: str, payload: Dict[str, Any]) -> Path:
    import json

    p = REPORTS / f"{name}.json"
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def log(msg: str) -> None:
    print(f"[verify] {msg}", flush=True)
