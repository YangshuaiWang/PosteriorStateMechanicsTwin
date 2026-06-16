"""Config loading + content hashing (HANDOFF §6.2: versioned config + seed per run)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def config_hash(cfg: Dict[str, Any]) -> str:
    """Stable short hash of a config dict (order-independent)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]
