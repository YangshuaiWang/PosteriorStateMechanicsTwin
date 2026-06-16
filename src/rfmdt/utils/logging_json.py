"""Structured JSON metrics logging (HANDOFF §6.2 reproducibility stamping)."""
from __future__ import annotations
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict


def git_commit(cwd: str | Path = ".") -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd), capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def _to_jsonable(obj: Any) -> Any:
    import numpy as np
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_metrics(path: str | Path, metrics: Dict[str, Any],
                  config: Dict[str, Any] | None = None, seed: int | None = None,
                  config_hash: str | None = None) -> Path:
    """Write a timestamped, seed-stamped metrics record. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": git_commit(path.parent),
        "seed": seed,
        "config_hash": config_hash,
        "config": _to_jsonable(config) if config is not None else None,
        "metrics": _to_jsonable(metrics),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return path
