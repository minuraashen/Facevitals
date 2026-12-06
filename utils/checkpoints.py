"""Atomic checkpointing, resume-compatibility checks, RNG capture and experiment bookkeeping.

Files used by callers inside an experiment directory:
  best.pt, latest.pt              written by CheckpointManager.save_best / save_latest
  repphys_unfused.pt, repphys_fused.pt, optimizer_state.pt   written by callers with atomic_save
  training_config.yaml            caller: save_yaml(path, cfg)
  training_history.csv            caller: append_history_csv(path, row) once per epoch
  subject_split.csv               caller: DataFrame.to_csv (split id/subjects; hash goes into the signature)
Resume is only allowed when the stored signature hash (model config + split id + cache id) equals the expected one.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

log = logging.getLogger(__name__)


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_save(obj: Any, path: str | os.PathLike) -> Path:
    """torch.save to a temp file in the same directory, fsync, then os.replace. The target is either the old
    complete file or the new complete file, never a partial one; the temp file is removed on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    _fsync_dir(path.parent)
    return path


def signature_hash(signature: Any) -> str | None:
    """SHA-256 of the canonical JSON of a signature dict (or of str(signature) for other types)."""
    if signature is None:
        return None
    if isinstance(signature, str):
        return signature
    return hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()


def capture_rng_state() -> dict[str, Any]:
    """Python, NumPy, torch CPU and (if available) all CUDA generators."""
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    cuda = state.get("cuda")
    if cuda is not None and torch.cuda.is_available() and len(cuda) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda])


def make_state(model, optimizer, scheduler, scaler, epoch: int, best_metric: float, early_stop_state: dict | None,
               model_config: dict | None, signature: Any, extra: dict | None = None) -> dict[str, Any]:
    """Assemble a resumable training state. optimizer/scheduler/scaler may be None."""
    return dict(model=model.state_dict(),
                optimizer=None if optimizer is None else optimizer.state_dict(),
                scheduler=None if scheduler is None else scheduler.state_dict(),
                scaler=None if scaler is None else scaler.state_dict(),
                epoch=int(epoch), best_metric=float(best_metric), early_stop_state=early_stop_state,
                model_config=model_config, signature=signature, signature_hash=signature_hash(signature),
                rng=capture_rng_state(), extra=extra or {})


class CheckpointManager:
    def __init__(self, directory: str | os.PathLike) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.dir / "latest.pt"
        self.best_path = self.dir / "best.pt"

    def save_latest(self, state: dict) -> Path:
        return atomic_save(state, self.latest_path)

    def save_best(self, state: dict) -> Path:
        return atomic_save(state, self.best_path)

    def load_latest(self, expected_signature: Any = None, map_location: str = "cpu") -> dict | None:
        """Return the latest state if it exists, loads cleanly and (when expected_signature is given) has the same
        signature hash; otherwise log the reason and return None. A missing stored signature also refuses."""
        if not self.latest_path.exists():
            log.info("no latest checkpoint at %s; starting fresh", self.latest_path)
            return None
        try:
            state = torch.load(self.latest_path, map_location=map_location, weights_only=False)
        except Exception as exc:
            log.warning("cannot resume: failed to load %s (%r)", self.latest_path, exc)
            return None
        if expected_signature is not None:
            want, have = signature_hash(expected_signature), state.get("signature_hash")
            if have != want:
                log.warning("cannot resume: signature mismatch (checkpoint %s, expected %s); "
                            "model config, split or cache differs", have, want)
                return None
        return state


def append_history_csv(path: str | os.PathLike, row: dict[str, Any]) -> None:
    """Append one row; the header is written for a new file and the file is rewritten if new columns appear."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            header, rows = list(rd.fieldnames or []), list(rd)
        new = [k for k in row if k not in header]
        if new:
            header += new
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=header)
                w.writeheader()
                w.writerows(rows)
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=header).writerow(row)
            f.flush()
            os.fsync(f.fileno())
    else:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerow(row)
            f.flush()
            os.fsync(f.fileno())


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return x


def save_yaml(path: str | os.PathLike, data: dict) -> Path:
    """Atomic YAML write (numpy scalars/arrays and Paths converted to plain Python)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(_plain(data), f, sort_keys=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def experiment_dir(root: str | os.PathLike, name: str, timestamp: bool = True) -> Path:
    """Create root/<name>[_YYYYmmdd-HHMMSS]; if it already exists a numeric suffix _1, _2, ... is added.
    An existing experiment directory is never reused or overwritten."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    base = f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}" if timestamp else name
    k = 0
    while True:
        cand = root / (base if k == 0 else f"{base}_{k}")
        try:
            cand.mkdir()
            return cand
        except FileExistsError:
            k += 1
