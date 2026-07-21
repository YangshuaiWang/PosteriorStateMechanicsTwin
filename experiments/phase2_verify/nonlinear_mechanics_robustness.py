#!/usr/bin/env python
"""Multi-seed robustness for the nonlinear mechanics benchmarks E10 and E11.

The main E10/E11 runs provide the manuscript figures. This script repeats those
same experiment drivers under independent sensor/noise seeds and separate output
directories, then summarizes the field-error and UQ metrics used in the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import site
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

from rfmdt.utils import config_hash, load_config, write_metrics


RUNS = {
    "E10": {
        "script": _ROOT / "experiments" / "e10_nonlinear_field" / "run_e10.py",
        "config": _ROOT / "configs" / "e10_nonlinear_field.yaml",
        "seeds": [20260711, 20260712, 20260713, 20260714, 20260715],
    },
    "E11": {
        "script": _ROOT / "experiments" / "e11_nonlinear_continuum" / "run_e11.py",
        "config": _ROOT / "configs" / "e11_nonlinear_continuum.yaml",
        "seeds": [20260721, 20260722, 20260723, 20260724, 20260725],
    },
}


def _write_yaml(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def _run_one(case: str, seed: int, reuse_existing: bool) -> Path:
    spec = RUNS[case]
    cfg = load_config(spec["config"])
    cfg["seed"] = int(seed)
    cfg["output_dir"] = str(Path("results") / "phase2_verification" / "nonlinear_runs" / f"{case.lower()}_seed_{seed}")
    cfg_dir = _ROOT / "results" / "phase2_verification" / "nonlinear_configs"
    cfg_path = cfg_dir / f"{case.lower()}_seed_{seed}.yaml"
    _write_yaml(cfg_path, cfg)
    metrics_path = _ROOT / cfg["output_dir"] / "metrics.json"
    if reuse_existing and metrics_path.exists():
        return metrics_path
    cmd = [sys.executable, str(spec["script"]), "--config", str(cfg_path)]
    subprocess.run(cmd, cwd=str(_ROOT), check=True)
    return metrics_path


def _extract(case: str, metrics_path: Path) -> dict:
    with open(metrics_path, "r", encoding="utf-8") as f:
        record = json.load(f)
    m = record["metrics"]
    if case == "E10":
        linear = m["field"]["linear_small_displacement"]
        nonlinear = m["field"]["nonlinear_equilibrium"]
        element_count = m["mesh"]["bars"]
    else:
        linear = m["field"]["linear_small_strain"]
        nonlinear = m["field"]["nonlinear_continuum"]
        element_count = m["mesh"]["triangles"]
    return {
        "case": case,
        "seed": int(m["seed"]),
        "metrics_path": str(metrics_path.relative_to(_ROOT)),
        "observations": int(m["commissioning"]["observations"]),
        "free_dofs": int(m["mesh"]["free_dofs"]),
        "elements": int(element_count),
        "linear_rel_L2_final": float(linear["rel_L2_final"]),
        "nonlinear_rel_L2_final": float(nonlinear["rel_L2_final"]),
        "linear_coverage95": float(linear["coverage95"]),
        "nonlinear_coverage95": float(nonlinear["coverage95"]),
        "linear_nlpd": float(linear["nlpd"]),
        "nonlinear_nlpd": float(nonlinear["nlpd"]),
        "linear_max_abs_z": float(linear["max_abs_z"]),
        "nonlinear_max_abs_z": float(nonlinear["max_abs_z"]),
        "linear_young_hat": float(linear["young_hat"]),
        "nonlinear_young_hat": float(nonlinear["young_hat"]),
    }


def _summ(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def _summary(rows: list[dict]) -> dict:
    keys = [
        "linear_rel_L2_final",
        "nonlinear_rel_L2_final",
        "linear_coverage95",
        "nonlinear_coverage95",
        "linear_nlpd",
        "nonlinear_nlpd",
        "linear_max_abs_z",
        "nonlinear_max_abs_z",
        "linear_young_hat",
        "nonlinear_young_hat",
    ]
    return {key: _summ([float(row[key]) for row in rows]) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-existing", action="store_true", help="Summarize existing run directories without rerunning.")
    args = parser.parse_args()

    t0 = time.time()
    rows: list[dict] = []
    for case in ("E10", "E11"):
        for seed in RUNS[case]["seeds"]:
            metrics_path = _run_one(case, seed, bool(args.reuse_existing))
            rows.append(_extract(case, metrics_path))

    summaries = {case: _summary([row for row in rows if row["case"] == case]) for case in ("E10", "E11")}
    metrics = {
        "description": "Five independent sensor/noise seeds for each nonlinear mechanics benchmark.",
        "cases": ["E10", "E11"],
        "seeds": {case: RUNS[case]["seeds"] for case in ("E10", "E11")},
        "rows": rows,
        "summary": summaries,
        "runtime_s": float(time.time() - t0),
    }
    out = _ROOT / "results" / "phase2_verification" / "nonlinear_mechanics_robustness.json"
    cfg = {
        "script": "experiments/phase2_verify/nonlinear_mechanics_robustness.py",
        "runs": {
            case: {
                "base_config": str(RUNS[case]["config"].relative_to(_ROOT)),
                "script": str(RUNS[case]["script"].relative_to(_ROOT)),
                "seeds": RUNS[case]["seeds"],
            }
            for case in ("E10", "E11")
        },
    }
    write_metrics(out, metrics, config=cfg, config_hash=config_hash(cfg))
    print("NONLINEAR MECHANICS ROBUSTNESS")
    for case in ("E10", "E11"):
        s = summaries[case]
        print(
            f"  {case}: nonlinear rel_L2={s['nonlinear_rel_L2_final']['mean']:.4e}"
            f"+/-{s['nonlinear_rel_L2_final']['std']:.1e}, "
            f"coverage={s['nonlinear_coverage95']['mean']:.3f}"
            f"+/-{s['nonlinear_coverage95']['std']:.3f}"
        )
    print(f"  metrics -> {out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
