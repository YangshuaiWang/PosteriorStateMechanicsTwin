#!/usr/bin/env python
"""Thesis figure: coverage alone cannot distinguish calibration from inflation.

Panel (a) shows empirical 95% coverage against the amount of the reference
discrepancy that lies outside the twin's persistent modal subspace.  As that
amount grows, the calibrated *scalar* interface model appears to improve, drifting
to over-coverage, while the structured model and the generating covariance appear
to deteriorate.  Panel (b) shows the mean 95% interval half-width for the same
runs and supplies the explanation: the scalar model achieves its coverage by
being wide, and it is absorbing modal truncation error that it never attributed.

Reads results/e15_band_sensitivity/metrics.json; run `make e15_band` first.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rfmdt.figure_style import OKABE_ITO, clean_jcp_axis, label_panels, save_figure, setup_jcp_style

SERIES = [
    ("calibrated_scalar", "calibrated scalar", OKABE_ITO["orange"], "s--"),
    ("structured", "calibrated structured", OKABE_ITO["blue"], "o-"),
    ("dense_oracle", "generating covariance", OKABE_ITO["green"], "^-."),
]


def load_records():
    path = os.path.join(_ROOT, "results", "e15_band_sensitivity", "metrics.json")
    payload = json.load(open(path))
    d = payload.get("metrics", payload)
    return sorted(d["records"], key=lambda r: r["discrepancy_band"])


def halfwidths(rows):
    """Mean 95% interval half-width per band, read from the per-band E15 runs."""
    out = {}
    for r in rows:
        band = int(r["discrepancy_band"])
        run = os.path.join(_ROOT, "results", "e15_band_sensitivity", f"band{band}", "metrics.json")
        payload = json.load(open(run))
        s = payload.get("metrics", payload)["summary"]
        out[band] = {
            "calibrated_scalar": s["calibrated_scalar"]["mean_interval_halfwidth"]["mean"],
            "structured": s["calibrated_structured"]["mean_interval_halfwidth"]["mean"],
            "dense_oracle": s["dense_oracle"]["mean_interval_halfwidth"]["mean"],
        }
    return out


def main():
    rows = load_records()
    hw = halfwidths(rows)
    bands = [int(r["discrepancy_band"]) for r in rows]
    retained = int(rows[0]["persistently_retained_modes"])
    # x axis: modes of the reference discrepancy outside the persistent subspace
    x = [b - retained for b in bands]

    font_scale = 6.0 / 5.0
    setup_jcp_style(font_scale=font_scale)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)

    for key, label, colour, style in SERIES:
        src = "structured" if key == "structured" else key
        y = [r[src]["coverage_95"] for r in rows]
        axes[0].plot(x, y, style, color=colour, label=label,
                     markeredgecolor="0.20", markeredgewidth=0.6)
    axes[0].axhline(0.95, color="0.20", linestyle=":", linewidth=1.0)
    axes[0].annotate("nominal", xy=(x[-1], 0.95), xytext=(-2, 4),
                     textcoords="offset points", ha="right", fontsize=7.5 * font_scale, color="0.30")
    axes[0].set_ylabel("empirical 95% coverage")
    axes[0].set_xticks(x)
    axes[0].legend(loc="center left", frameon=False)
    clean_jcp_axis(axes[0])

    for key, label, colour, style in SERIES:
        src = "structured" if key == "structured" else key
        y = [hw[b][src] for b in bands]
        axes[1].plot(x, y, style, color=colour, label=label,
                     markeredgecolor="0.20", markeredgewidth=0.6)
    axes[1].set_ylabel("mean 95% interval half-width")
    axes[1].set_xticks(x)
    clean_jcp_axis(axes[1])

    fig.supxlabel("discrepancy modes outside the retained subspace", fontsize=9.0 * font_scale)
    label_panels(axes, labels=["(a)", "(b)"], fontsize=10.5 * font_scale)
    figdir = os.path.join(_ROOT, "results", "e15_band_sensitivity", "figures")
    save_figure(fig, figdir, "F17_coverage_vs_sharpness.png")
    plt.close(fig)

    print("thesis figure written to", figdir)
    print(f"  {'outside':>8} {'scalar cov':>11} {'struct cov':>11} {'scalar hw':>11} {'struct hw':>11}")
    for xi, b in zip(x, bands):
        r = next(r for r in rows if r["discrepancy_band"] == b)
        print(f"  {xi:>8d} {r['calibrated_scalar']['coverage_95']:>11.3f} "
              f"{r['structured']['coverage_95']:>11.3f} "
              f"{hw[b]['calibrated_scalar']:>11.3e} {hw[b]['structured']:>11.3e}")


if __name__ == "__main__":
    main()
