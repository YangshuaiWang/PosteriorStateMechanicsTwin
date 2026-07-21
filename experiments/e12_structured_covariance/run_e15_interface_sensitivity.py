#!/usr/bin/env python
"""E15 companion: sensitivity of the mechanics handoff to the interface size.

Repeats the E15 study at several interface strides, which change the number of
interface degrees of freedom m_I while leaving every other setting fixed.  The
covariance candidates are recalibrated at each m_I, because Q_eta is defined on
the interface point set.  Backs the m_I recommendation in the Methods section.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rfmdt.utils import config_hash, load_config, write_metrics

STRIDES = [2, 3, 4, 6]
RUNNER = os.path.join(_HERE, "run_e15_mechanics_handoff.py")


def main():
    base_path = os.path.join(_ROOT, "configs", "e15_mechanics_handoff.yaml")
    base = load_config(base_path)
    rows = []

    for stride in STRIDES:
        cfg = copy.deepcopy(base)
        cfg["engine"]["interface_stride"] = int(stride)
        cfg["output_dir"] = f"results/e15_interface_sensitivity/stride{stride}"
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            yaml.safe_dump(cfg, handle)
            tmp = handle.name
        try:
            subprocess.run(
                [sys.executable, RUNNER, "--config", tmp], check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            )
        finally:
            os.unlink(tmp)

        import json

        metrics_path = os.path.join(_ROOT, cfg["output_dir"], "metrics.json")
        payload = json.load(open(metrics_path))
        d = payload.get("metrics", payload)
        s, p = d["summary"], d["paired"]
        m_i = int(d["interface"]["n_interface_rows"])
        rows.append(
            {
                "interface_stride": int(stride),
                "m_interface": m_i,
                "M": int(cfg["engine"]["M"]),
                "m_over_M": float(m_i / cfg["engine"]["M"]),
                "structured_relative_l2": s["calibrated_structured"]["relative_l2"]["mean"],
                "structured_coverage_95": s["calibrated_structured"]["coverage_95"]["mean"],
                "structured_nlpd": s["calibrated_structured"]["nlpd"]["mean"],
                "scalar_relative_l2": s["calibrated_scalar"]["relative_l2"]["mean"],
                "scalar_coverage_95": s["calibrated_scalar"]["coverage_95"]["mean"],
                "nlpd_wins_vs_scalar": int(p["nlpd_wins_vs_scalar"]),
                "l2_wins_vs_scalar": int(p["l2_wins_vs_scalar"]),
                "n_realisations": int(p["n_realisations"]),
            }
        )

    rows.sort(key=lambda r: r["m_interface"])
    out = os.path.join(_ROOT, "results", "e15_interface_sensitivity")
    path = write_metrics(
        os.path.join(out, "metrics.json"),
        {"records": rows, "strides": STRIDES},
        config=base,
        seed=int(base["seed"]),
        config_hash=config_hash(base),
    )

    print("E15 interface-size sensitivity")
    print(f"  {'m_I':>5} {'m_I/M':>6} {'struct relL2':>13} {'struct cov':>11} {'scalar cov':>11} {'NLPD wins':>10}")
    for r in rows:
        print(
            f"  {r['m_interface']:>5d} {r['m_over_M']:>6.1f} {r['structured_relative_l2']:>13.4f} "
            f"{r['structured_coverage_95']:>11.3f} {r['scalar_coverage_95']:>11.3f} "
            f"{r['nlpd_wins_vs_scalar']:>7d}/{r['n_realisations']:d}"
        )
    print(f"  metrics -> {path}")


if __name__ == "__main__":
    main()
