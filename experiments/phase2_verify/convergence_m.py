#!/usr/bin/env python
"""Empirical convergence with respect to the number of PDE-exact features M."""
from __future__ import annotations

import json
import os
import site
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from rfmdt.engine import EngineConfig, RecursiveTwin
from rfmdt.features import Heat1DExactFeatures
from rfmdt.figure_style import OKABE_ITO, clean_axis, save_figure
from rfmdt.pdes import Heat1DProblem, make_blocks


def _add_arrow_axes(ax):
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    arrowprops = {
        "arrowstyle": "-|>",
        "color": "0.05",
        "lw": 0.70,
        "mutation_scale": 7.0,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    ax.annotate(
        "",
        xy=(1.018, 0.0),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )
    ax.annotate(
        "",
        xy=(0.0, 1.018),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )


SEED = 20260616
KAPPA_TRUE = 0.05
IC_COEFFS = {1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15}
T = 0.5
M_LIST = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24]
BLOCK_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
ONLINE_SENSORS_X = [0.25, 0.5, 0.75]
ONLINE_TIMES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
NOISE = 0.01
LAM = 1e-6
SIGMA_Q = 5e-3
QUERY_TIMES = [0.1, 0.25, 0.4, 0.5]


def make_twin(M):
    cfg = EngineConfig(M=M, lam=LAM, sigma_Q=SIGMA_Q, gate=None, n_interface=0)
    return RecursiveTwin(lambda t0, kappa: Heat1DExactFeatures(M=M, kappa=kappa, t0=t0), cfg)


def eval_run(twin, run, prob, x_grid):
    sq_err = []
    sq_truth = []
    z_all = []
    for t in QUERY_TIMES:
        tq = np.full_like(x_grid, t)
        mean, std = twin.predict(run, x_grid, tq)
        truth = prob.field(x_grid, tq)
        sq_err.append((mean - truth) ** 2)
        sq_truth.append(truth**2)
        std = np.maximum(std, 1e-12)
        z_all.append((truth - mean) / std)
    err = np.concatenate(sq_err)
    truth2 = np.concatenate(sq_truth)
    z = np.concatenate(z_all)
    rel_l2 = float(np.sqrt(np.mean(err)) / np.sqrt(np.mean(truth2)))
    coverage = float(np.mean(np.abs(z) <= norm.ppf(0.975)))
    return rel_l2, coverage


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    out_dir = os.path.join(root, "results", "phase2_verification")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    rng = np.random.default_rng(SEED)
    prob = Heat1DProblem(kappa_true=KAPPA_TRUE, ic_coeffs=IC_COEFFS, T=T)
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)
    sample = prob.sample(ONLINE_SENSORS_X, ONLINE_TIMES, NOISE, rng)
    blocks = make_blocks(BLOCK_EDGES, sample)
    x_grid = np.linspace(0.02, 0.98, 97)

    t0 = time.time()
    rel_l2 = []
    coverage = []
    cond_block0 = []
    for M in M_LIST:
        twin = make_twin(M)
        run = twin.run(ic, blocks, KAPPA_TRUE, gate=None)
        e, cov = eval_run(twin, run, prob, x_grid)
        rel_l2.append(e)
        coverage.append(cov)
        cond_block0.append(float(run.blocks[0].post.condition_number()))
        print(f"M={M:2d}  rel_L2={e:.4e}  cov95={cov:.3f}  cond={cond_block0[-1]:.3e}")

    runtime = time.time() - t0
    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED,
        "experiment": "E1 empirical feature-count convergence",
        "config": {
            "M_list": M_LIST,
            "kappa_true": KAPPA_TRUE,
            "sigma_Q": SIGMA_Q,
            "lam": LAM,
            "query_times": QUERY_TIMES,
            "online_sensors_x": ONLINE_SENSORS_X,
            "online_times": ONLINE_TIMES,
            "noise": NOISE,
        },
        "metrics": {
            "rel_l2": rel_l2,
            "coverage95": coverage,
            "cond_block0": cond_block0,
        },
        "runtime_s": runtime,
    }
    json_path = os.path.join(out_dir, "convergence_m.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    fig_text_size = 12
    conv_style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "font.size": fig_text_size,
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{txfonts}",
        "axes.labelsize": fig_text_size,
        "axes.titlesize": fig_text_size,
        "xtick.labelsize": fig_text_size,
        "ytick.labelsize": fig_text_size,
        "legend.fontsize": fig_text_size,
    }
    with plt.rc_context(conv_style):
        fig, axes = plt.subplots(1, 2, figsize=(5.35, 2.35), constrained_layout=True)
        fig.set_constrained_layout_pads(wspace=0.22)
        x_low = min(M_LIST) - 0.35
        x_high = max(M_LIST) + 0.45

        axes[0].semilogy(M_LIST, rel_l2, "o-", lw=1.40, ms=3.2, color=OKABE_ITO["blue"])
        axes[0].set_xlabel(r"$M$")
        axes[0].set_ylabel(r"relative $L_2$")
        axes[0].set_xlim(x_low, x_high)
        axes[0].set_ylim(5.5e-4, 2.3e-1)
        axes[0].locator_params(axis="x", nbins=5)
        clean_axis(axes[0], grid=False)
        _add_arrow_axes(axes[0])

        axes[1].plot(M_LIST, coverage, "s-", lw=1.30, ms=3.0, color=OKABE_ITO["vermillion"], label="empirical")
        axes[1].axhline(0.95, color="0.15", ls=":", lw=0.95, label=r"$0.95$ nominal")
        axes[1].set_xlabel(r"$M$")
        axes[1].set_ylabel(r"$95\%$ coverage")
        axes[1].set_xlim(x_low, x_high)
        axes[1].set_ylim(0.0, 1.08)
        axes[1].set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        axes[1].locator_params(axis="x", nbins=5)
        clean_axis(axes[1], grid=False)
        _add_arrow_axes(axes[1])
        axes[1].legend(
            loc="lower right",
            frameon=False,
            handlelength=1.45,
            handletextpad=0.45,
            labelspacing=0.25,
            borderaxespad=0.15,
        )
        fig_path = os.path.join(fig_dir, "convergence_m.png")
        save_figure(fig, fig_dir, "convergence_m.png")
        plt.close(fig)

    print("=" * 70)
    print("FEATURE-COUNT CONVERGENCE")
    print(f"  json   -> {json_path}")
    print(f"  figure -> {fig_path}")
    print(f"  runtime = {runtime:.3f} s")
    print("=" * 70)


if __name__ == "__main__":
    main()
