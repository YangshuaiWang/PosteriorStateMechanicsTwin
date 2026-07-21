#!/usr/bin/env python
"""E15 companion: sensitivity to band-limiting of the reference discrepancy.

The headline E15 study band-limits the reference interface discrepancy to the
modal subspace the twin always retains, so that misspecification of the
interface covariance model is not conflated with modal truncation.  This script
removes that simplification in stages -- discrepancy drawn from the 24
persistently retained modes, from the full 30-mode retained set, and from the
full 40-mode reference space -- and reports how each interface model degrades.

The qualitative finding is that the field-error advantage of structured
transport is insensitive to the band, while its calibration is not: a sharper
interface covariance has less spare dispersion available to absorb truncation
error than an inflated scalar one.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rfmdt.utils import config_hash, load_config, write_metrics

BANDS = [24, 30, 40]
RUNNER = os.path.join(_HERE, "run_e15_mechanics_handoff.py")


def main():
    base = load_config(os.path.join(_ROOT, "configs", "e15_mechanics_handoff.yaml"))
    rows = []

    for band in BANDS:
        cfg = copy.deepcopy(base)
        cfg["engine"]["discrepancy_band"] = int(band)
        cfg["output_dir"] = f"results/e15_band_sensitivity/band{band}"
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

        payload = json.load(open(os.path.join(_ROOT, cfg["output_dir"], "metrics.json")))
        d = payload.get("metrics", payload)
        s, p = d["summary"], d["paired"]
        rows.append(
            {
                "discrepancy_band": int(band),
                "twin_modes": int(cfg["engine"]["M"]),
                "persistently_retained_modes": int(cfg["engine"]["low_modes"]),
                "reference_modes": int(cfg["problem"]["truth_modes"]),
                "band_limited": band <= int(cfg["engine"]["low_modes"]),
                "structured": {
                    "relative_l2": s["calibrated_structured"]["relative_l2"]["mean"],
                    "coverage_95": s["calibrated_structured"]["coverage_95"]["mean"],
                    "nlpd": s["calibrated_structured"]["nlpd"]["mean"],
                },
                "calibrated_scalar": {
                    "relative_l2": s["calibrated_scalar"]["relative_l2"]["mean"],
                    "coverage_95": s["calibrated_scalar"]["coverage_95"]["mean"],
                    "nlpd": s["calibrated_scalar"]["nlpd"]["mean"],
                },
                "dense_oracle": {
                    "relative_l2": s["dense_oracle"]["relative_l2"]["mean"],
                    "coverage_95": s["dense_oracle"]["coverage_95"]["mean"],
                    "nlpd": s["dense_oracle"]["nlpd"]["mean"],
                },
                "nlpd_wins_vs_scalar": int(p["nlpd_wins_vs_scalar"]),
                "l2_wins_vs_scalar": int(p["l2_wins_vs_scalar"]),
                "n_realisations": int(p["n_realisations"]),
            }
        )

    out = os.path.join(_ROOT, "results", "e15_band_sensitivity")
    path = write_metrics(
        os.path.join(out, "metrics.json"),
        {"records": rows, "bands": BANDS},
        config=base,
        seed=int(base["seed"]),
        config_hash=config_hash(base),
    )

    print("E15 discrepancy-band sensitivity (twin retains 30 modes, 24 persistently)")
    header = f"  {'band':>5} {'struct L2':>10} {'scal L2':>9} {'struct cov':>11} {'scal cov':>9} {'oracle cov':>11} {'L2 wins':>8} {'NLPD wins':>10}"
    print(header)
    for r in rows:
        print(
            f"  {r['discrepancy_band']:>5d} {r['structured']['relative_l2']:>10.4f} "
            f"{r['calibrated_scalar']['relative_l2']:>9.4f} {r['structured']['coverage_95']:>11.3f} "
            f"{r['calibrated_scalar']['coverage_95']:>9.3f} {r['dense_oracle']['coverage_95']:>11.3f} "
            f"{r['l2_wins_vs_scalar']:>5d}/{r['n_realisations']:d} {r['nlpd_wins_vs_scalar']:>7d}/{r['n_realisations']:d}"
        )
    print(f"  metrics -> {path}")


if __name__ == "__main__":
    main()
