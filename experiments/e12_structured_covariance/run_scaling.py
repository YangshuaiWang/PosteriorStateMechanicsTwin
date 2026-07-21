#!/usr/bin/env python
"""Scaling comparison for dense and low-rank interface whitening."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rfmdt.assimilation import GaussianPosterior, StructuredInterfaceCovariance
from rfmdt.assimilation.propagation import whiten_interface_rows
from rfmdt.figure_style import OKABE_ITO, clean_jcp_axis, label_panels, save_figure, setup_jcp_style
from rfmdt.utils import config_hash, load_config, write_metrics


def timed(call, repeats, budget=2.0, max_samples=200):
    """Minimum per-call wall time over a fixed sample budget.

    Two warm-up calls absorb BLAS thread spin-up and first-touch page faults.
    We report the *minimum* rather than the median: on a shared machine,
    scheduling, garbage collection and memory pressure can only add time to a
    deterministic dense-linear-algebra call, so the minimum is the least
    contaminated estimate of its cost.  An earlier median-based protocol was
    discarded because rare multi-hundred-millisecond outliers both inflated the
    median and, by consuming the time budget, truncated the sample count.
    Sampling stops once ``repeats`` samples have been taken and either the
    accumulated time exceeds ``budget`` or ``max_samples`` is reached.
    """
    call()
    call()
    values = []
    total = 0.0
    while len(values) < repeats or (total < budget and len(values) < max_samples):
        start = time.perf_counter()
        call()
        elapsed = time.perf_counter() - start
        values.append(elapsed)
        total += elapsed
    return float(np.min(values)), values


def plot_results(figdir, records):
    """Regenerate the scaling figure from stored records without rerunning timings."""

    font_scale = 6.0 / 5.0
    setup_jcp_style(font_scale=font_scale)
    x = np.asarray([row["n_interface"] for row in records])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    axes[0].loglog(
        x,
        [row["dense_seconds"] for row in records],
        "o-",
        color=OKABE_ITO["vermillion"],
        markeredgecolor="0.20",
        markeredgewidth=0.6,
        label="dense Cholesky",
    )
    axes[0].loglog(
        x,
        [row["lowrank_seconds"] for row in records],
        "s-",
        color=OKABE_ITO["blue"],
        markeredgecolor="0.20",
        markeredgewidth=0.6,
        label="structured low-rank",
    )
    axes[0].set_xlabel("interface nodes")
    axes[0].set_ylabel("handoff time (s)")
    axes[0].legend(loc="best")
    clean_jcp_axis(axes[0])
    axes[1].loglog(
        x,
        [row["dense_covariance_mib"] for row in records],
        "o-",
        color=OKABE_ITO["vermillion"],
        markeredgecolor="0.20",
        markeredgewidth=0.6,
        label="dense covariance",
    )
    axes[1].loglog(
        x,
        [row["lowrank_factor_mib"] for row in records],
        "s-",
        color=OKABE_ITO["blue"],
        markeredgecolor="0.20",
        markeredgewidth=0.6,
        label="low-rank factors",
    )
    axes[1].set_xlabel("interface nodes")
    axes[1].set_ylabel("stored interface data (MiB)")
    axes[1].legend(loc="best")
    clean_jcp_axis(axes[1])
    label_panels(axes, labels=["(a)", "(b)"], fontsize=10.5 * font_scale)
    save_figure(fig, figdir, "F13_interface_scaling.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(_ROOT, "configs", "e12_structured_covariance.yaml"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    scfg = cfg["scaling"]
    sizes = [32, 64, 128] if args.smoke else [int(v) for v in scfg["interface_sizes"]]
    repeats = 2 if args.smoke else int(scfg["repeats"])
    m, rank = int(scfg["M"]), int(scfg["rank"])
    rng = np.random.default_rng(int(cfg["seed"]) + 20000)
    qcfg = dict(cfg["problem"]["true_covariance"])
    qcfg["rank"] = rank
    spec = StructuredInterfaceCovariance(**qcfg)
    records = []

    for n in sizes:
        points = np.linspace(0.0, 1.0, n + 2)[1:-1]
        phi_curr = rng.normal(size=(n, m)) / np.sqrt(m)
        phi_next = rng.normal(size=(n, m)) / np.sqrt(m)
        u_bar = rng.normal(size=n)
        root = rng.normal(size=(m, m))
        sigma = root @ root.T / m + 0.05 * np.eye(m)
        post = GaussianPosterior(mu=np.zeros(m), Sigma=sigma)
        dense_q = spec.matrix(points)

        low_call = lambda: whiten_interface_rows(post, phi_curr, phi_next, u_bar, points, spec)
        dense_call = lambda: whiten_interface_rows(post, phi_curr, phi_next, u_bar, points, dense_q)
        low_time, low_samples = timed(low_call, repeats)
        dense_time, dense_samples = timed(dense_call, repeats)
        a_low, b_low = low_call()
        a_dense, b_dense = dense_call()
        info_low = a_low.T @ a_low
        info_dense = a_dense.T @ a_dense
        rhs_low = a_low.T @ b_low
        rhs_dense = a_dense.T @ b_dense
        error = max(
            np.linalg.norm(info_low - info_dense) / np.linalg.norm(info_dense),
            np.linalg.norm(rhs_low - rhs_dense) / np.linalg.norm(rhs_dense),
        )
        records.append(
            {
                "n_interface": n,
                "dense_seconds": dense_time,
                "lowrank_seconds": low_time,
                "speedup": dense_time / low_time,
                "information_relative_error": float(error),
                "dense_covariance_mib": float(8 * n * n / 2**20),
                "lowrank_factor_mib": float(8 * n * (m + rank) / 2**20),
                "dense_samples": dense_samples,
                "lowrank_samples": low_samples,
            }
        )
        print(
            f"n={n:4d} dense={dense_time:.4f}s low-rank={low_time:.4f}s "
            f"speedup={dense_time / low_time:.2f}x info_err={error:.2e}"
        )

    out = os.path.join(_ROOT, cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    figdir = os.path.join(out, "figures")
    plot_results(figdir, records)
    path = write_metrics(
        os.path.join(out, "scaling_metrics.json"),
        {"records": records, "M": m, "rank": rank},
        config=cfg,
        seed=int(cfg["seed"]),
        config_hash=config_hash(cfg),
    )
    print(f"scaling metrics -> {path}")


if __name__ == "__main__":
    main()
