"""Crash-safe checkpointing with atomic writes and rolling retention.

Write protocol for a checkpoint at step ``s``:

1. ``torch.save`` the full payload to ``ckpt-XXXXXXXX.pt.tmp.<pid>``
   (a kill at any point here leaves only a temp file; the final name never
   appears).
2. flush + ``fsync`` the file.
3. ``os.replace`` it to the final ``ckpt-XXXXXXXX.pt`` (atomic on POSIX).
4. ``fsync`` the containing directory so the rename is durable.
5. Rotate: keep the newest ``keep_last`` final checkpoints, delete the rest.

A restart lists ``ckpt-*.pt`` files, newest step first, and loads the first
one that passes format validation.  Because final files are only created by
an atomic rename after a complete, fsynced write, every final checkpoint is
complete; corrupt/unreadable files are skipped in favour of an older one.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .config import TrainConfig
from .errors import CheckpointError

CKPT_FORMAT = "trainlib-checkpoint/v1"
_CKPT_RE = re.compile(r"^ckpt-(\d+)\.pt$")


def ckpt_path(checkpoint_dir: str | os.PathLike[str], step: int) -> Path:
    return Path(checkpoint_dir) / f"ckpt-{int(step):08d}.pt"


def list_checkpoints(checkpoint_dir: str | os.PathLike[str]) -> List[Path]:
    d = Path(checkpoint_dir)
    if not d.is_dir():
        return []
    found: List[tuple[int, Path]] = []
    for p in d.iterdir():
        m = _CKPT_RE.match(p.name)
        if m and p.is_file():
            found.append((int(m.group(1)), p))
    found.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in found]


def cleanup_temp_files(checkpoint_dir: str | os.PathLike[str]) -> int:
    """Remove leftover ``*.tmp*`` files from killed writers. Returns count."""
    d = Path(checkpoint_dir)
    if not d.is_dir():
        return 0
    n = 0
    for p in d.iterdir():
        if p.is_file() and (".pt.tmp" in p.name or p.name.endswith(".tmp")):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    return n


def rotate_checkpoints(checkpoint_dir: str | os.PathLike[str], keep_last: int) -> List[Path]:
    """Keep the newest ``keep_last`` checkpoints; delete older ones."""
    paths = list_checkpoints(checkpoint_dir)
    kept = paths[: max(1, int(keep_last))]
    for p in paths[max(1, int(keep_last)):]:
        try:
            p.unlink()
        except OSError:
            pass
    return kept


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_torch_save(payload: Dict[str, Any], final_path: Path) -> float:
    """Save ``payload`` atomically at ``final_path``; return write seconds."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_path.with_name(f"{final_path.name}.tmp.{os.getpid()}")
    t0 = time.perf_counter()
    try:
        torch.save(payload, str(tmp))
        with open(tmp, "rb+") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final_path)
        _fsync_dir(final_path.parent)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return time.perf_counter() - t0


def load_checkpoint_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt/partial (should not happen for finals)
        print(f"[trainlib] warning: cannot load checkpoint {path}: {exc}", flush=True)
        return None
    if not isinstance(obj, dict) or obj.get("format") != CKPT_FORMAT:
        print(f"[trainlib] warning: ignoring {path}: bad format marker", flush=True)
        return None
    return obj


def load_latest_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    expected_identity: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Load the newest valid checkpoint, validating config identity.

    Returns ``None`` when no usable checkpoint exists.  Raises
    :class:`CheckpointError` if checkpoints exist but none is readable or the
    configuration identity disagrees (so a restart never silently trains a
    different experiment).
    """
    cleanup_temp_files(checkpoint_dir)
    paths = list_checkpoints(checkpoint_dir)
    if not paths:
        return None
    last_error: Optional[str] = None
    for p in paths:
        obj = load_checkpoint_file(p)
        if obj is None:
            continue
        if expected_identity is not None:
            saved_id = obj.get("identity", {})
            mismatches = {
                k: (saved_id.get(k), expected_identity.get(k))
                for k in expected_identity
                if saved_id.get(k) != expected_identity.get(k)
            }
            if mismatches:
                raise CheckpointError(
                    f"checkpoint {p} was created with a different experiment "
                    f"configuration: {mismatches}. Use a fresh checkpoint_dir or "
                    "the same TrainConfig."
                )
        return obj
    raise CheckpointError(
        f"found {len(paths)} checkpoint(s) in {checkpoint_dir} but none could be loaded: {last_error}"
    )


class CheckpointManager:
    """Thin wrapper tying checkpoint files to a :class:`TrainConfig`."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.dir = Path(cfg.checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        cleanup_temp_files(self.dir)

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        rng_state: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> tuple[Path, float]:
        payload: Dict[str, Any] = {
            "format": CKPT_FORMAT,
            "step": int(step),
            "samples_consumed": int(step) * self.cfg.global_batch_size(),
            "config": self.cfg.experiment_dict(),
            "identity": self.cfg.critical_identity(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng": rng_state,
            "trainlib_version": "1.0.0",
        }
        if extra:
            payload.update(extra)
        path = ckpt_path(self.dir, step)
        dt = atomic_torch_save(payload, path)
        rotate_checkpoints(self.dir, self.cfg.keep_last_checkpoints)
        # Keep a small machine-readable record next to the checkpoints.
        try:
            rec = {
                "latest_step": int(step),
                "latest_file": path.name,
                "kept": [p.name for p in list_checkpoints(self.dir)[: self.cfg.keep_last_checkpoints]],
                "last_write_sec": round(dt, 6),
                **(metrics or {}),
            }
            tmp = self.dir / "checkpoint_state.json.tmp"
            tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            os.replace(tmp, self.dir / "checkpoint_state.json")
        except OSError:
            pass
        return path, dt

    def load_latest(self) -> Optional[Dict[str, Any]]:
        if not self.cfg.resume:
            return None
        return load_latest_checkpoint(self.dir, self.cfg.critical_identity())
