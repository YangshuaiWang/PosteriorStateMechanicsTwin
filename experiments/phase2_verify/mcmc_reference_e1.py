#!/usr/bin/env python
"""Small Bayesian reference posterior for E1.

We sample the nonlinear diffusivity kappa with Metropolis-Hastings using the
prequential likelihood, and keep the conditional field posterior over feature
weights in closed form by QR. The resulting mixture posterior is a lightweight
full-Bayes reference for the scalar nonlinear parameter in the controlled 1D
case.
"""
from __future__ import annotations

import json
import os
import site
import sys
import time
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, norm

from rfmdt.calibration import calibrate_scalar
from rfmdt.calibration.prequential import loglik_at
from rfmdt.engine import EngineConfig, RecursiveTwin
from rfmdt.features import Heat1DExactFeatures
from rfmdt.figure_style import OKABE_ITO, clean_axis, save_figure
from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.utils import load_config, set_seed


def _add_arrow_axes(ax):
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    arrowprops = {
        "arrowstyle": "-|>",
        "color": "0.05",
        "lw": 0.65,
        "mutation_scale": 6.5,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    ax.annotate(
        "",
        xy=(1.02, 0.0),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )
    ax.annotate(
        "",
        xy=(0.0, 1.02),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )


def build_twin(cfg):
    e = cfg["engine"]
    ec = EngineConfig(
        M=int(e["M"]),
        lam=float(e["lam"]),
        sigma_Q=float(e["sigma_Q"]),
        gate=float(e["gate"]),
        n_interface=int(e.get("n_interface", 0)),
    )
    return RecursiveTwin(lambda t0, kappa: Heat1DExactFeatures(M=int(e["M"]), kappa=kappa, t0=t0), ec)


def coverage_nlpd_from_mean_var(mean, var, truth):
    var = np.maximum(var, 1e-12)
    z = (truth - mean) / np.sqrt(var)
    return {
        "coverage95": float(np.mean(np.abs(z) <= norm.ppf(0.975))),
        "nlpd": float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (truth - mean) ** 2 / var)),
    }


def predict_all(twin, run, x_grid, query_times):
    means = []
    vars_ = []
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean, std = twin.predict(run, x_grid, tq)
        means.append(mean)
        vars_.append(std**2)
    return np.concatenate(means), np.concatenate(vars_)


def main():
    cfg = load_config(os.path.join(_ROOT, "configs", "e1_heat1d.yaml"))
    seed = int(cfg["seed"])
    rng_data = set_seed(seed)
    rng = set_seed(seed + 313)
    out = os.path.join(_ROOT, "results", "phase2_verification")
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    prob = Heat1DProblem(
        kappa_true=float(cfg["problem"]["kappa_true"]),
        ic_coeffs={int(k): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()},
        T=float(cfg["problem"]["T"]),
    )
    twin = build_twin(cfg)
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)
    edges = cfg["blocks"]["edges"]

    comm = cfg["commissioning"]
    samp_comm = prob.sample(comm["sensors_x"], comm["times"], float(comm["noise"]), rng_data)
    blocks_comm = make_blocks(edges, samp_comm)
    cal = calibrate_scalar(
        twin,
        ic,
        blocks_comm,
        bounds=tuple(cfg["calibration"]["bounds"]),
        n_grid=int(cfg["calibration"]["n_grid"]),
    )

    lo, hi = tuple(cfg["calibration"]["bounds"])
    proposal = 8.0e-4
    n_steps = 12000
    burn = 2000
    thin = 5
    x = float(cal.kappa_hat)
    ll = loglik_at(twin, ic, blocks_comm, x)
    chain = []
    accepted = 0
    t0 = time.time()
    for _ in range(n_steps):
        prop = x + proposal * rng.standard_normal()
        if lo < prop < hi:
            llp = loglik_at(twin, ic, blocks_comm, float(prop))
            if np.log(rng.random()) < llp - ll:
                x, ll = float(prop), float(llp)
                accepted += 1
        chain.append(x)
    chain = np.asarray(chain)
    kept = chain[burn::thin]

    # Held-out online clean stream: use the same RNG order as run_e1.py up to clean data.
    onl = cfg["online"]
    _ = prob.sample(onl["sensors_x"], comm["times"], float(comm["noise"]), rng_data)
    samp_clean = prob.sample(onl["sensors_x"], onl["times"], float(onl["noise"]), rng_data)
    blocks_clean = make_blocks(edges, samp_clean)
    x_grid = np.linspace(0.02, 0.98, 97)
    query_times = cfg["uq"]["query_times"]
    truth = np.concatenate([prob.field(x_grid, np.full_like(x_grid, t)) for t in query_times])

    run_fixed = twin.run(ic, blocks_clean, cal.kappa_hat, gate=None)
    fixed_mean, fixed_var = predict_all(twin, run_fixed, x_grid, query_times)
    fixed_scores = coverage_nlpd_from_mean_var(fixed_mean, fixed_var, truth)

    # Mixture posterior over kappa and conditional Gaussian field posteriors.
    subsample = kept[np.linspace(0, kept.size - 1, 400).astype(int)]
    means = []
    vars_ = []
    for kappa in subsample:
        run = twin.run(ic, blocks_clean, float(kappa), gate=None)
        m, v = predict_all(twin, run, x_grid, query_times)
        means.append(m)
        vars_.append(v)
    means = np.asarray(means)
    vars_ = np.asarray(vars_)
    mix_mean = means.mean(axis=0)
    mix_var = (vars_ + means**2).mean(axis=0) - mix_mean**2
    mix_scores = coverage_nlpd_from_mean_var(mix_mean, mix_var, truth)
    rel_l2_mix = float(np.sqrt(np.mean((mix_mean - truth) ** 2)) / np.sqrt(np.mean(truth**2)))
    rel_l2_fixed = float(np.sqrt(np.mean((fixed_mean - truth) ** 2)) / np.sqrt(np.mean(truth**2)))

    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "experiment": "E1 kappa MH-MCMC reference with conditional Gaussian field posterior",
        "seed": seed,
        "mcmc": {
            "n_steps": n_steps,
            "burn": burn,
            "thin": thin,
            "proposal": proposal,
            "acceptance_rate": float(accepted / n_steps),
            "kappa_mean": float(np.mean(kept)),
            "kappa_sd": float(np.std(kept, ddof=1)),
            "kappa_ci95": [float(x) for x in np.quantile(kept, [0.025, 0.975])],
            "kappa_hat_profile": float(cal.kappa_hat),
            "profile_ci95": [float(x) for x in cal.ci95],
            "kappa_true": float(prob.kappa_true),
        },
        "field_scores": {
            "fixed_kappa_gaussian": {**fixed_scores, "rel_L2": rel_l2_fixed},
            "mcmc_mixture": {**mix_scores, "rel_L2": rel_l2_mix},
            "n_mixture_samples": int(subsample.size),
        },
        "runtime_s": float(time.time() - t0),
    }
    path = os.path.join(out, "mcmc_reference_e1.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    fig_text_size = 8
    mcmc_style = {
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
    with plt.rc_context(mcmc_style):
        fig, ax = plt.subplots(figsize=(3.35, 2.35), constrained_layout=True)
        lo_q, hi_q = np.quantile(kept, [0.005, 0.995])
        pad = 0.16 * float(hi_q - lo_q)
        x_min = float(min(lo_q, prob.kappa_true, cal.kappa_hat) - pad)
        x_max = float(max(hi_q, prob.kappa_true, cal.kappa_hat) + pad)
        density, _, _ = ax.hist(
            kept,
            bins=24,
            range=(x_min, x_max),
            density=True,
            color=OKABE_ITO["blue"],
            alpha=0.68,
            label="MH samples",
        )
        xx = np.linspace(x_min, x_max, 300)
        kde = gaussian_kde(kept)
        yy = kde(xx)
        ax.plot(xx, yy, "k-", lw=1.1, label="posterior KDE")
        y_top = float(max(np.nanmax(density), np.nanmax(yy)) * 1.20)
        marker_y = y_top * 0.045
        ax.plot(prob.kappa_true, marker_y, marker="v", ms=3.6, color="0.05", clip_on=False)
        ax.plot(cal.kappa_hat, marker_y, marker="v", ms=3.6, color=OKABE_ITO["vermillion"], clip_on=False)
        ax.text(prob.kappa_true, marker_y + 0.035 * y_top, "truth", ha="center", va="bottom", fontsize=fig_text_size, color="0.05")
        ax.text(cal.kappa_hat, marker_y + 0.035 * y_top, r"$\hat{\alpha}$", ha="center", va="bottom", fontsize=fig_text_size, color=OKABE_ITO["vermillion"])
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(0.0, y_top)
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel("posterior density")
        ax.locator_params(axis="x", nbins=5)
        ax.locator_params(axis="y", nbins=5)
        clean_axis(ax, grid=False)
        _add_arrow_axes(ax)
        ax.legend(
            loc="upper right",
            frameon=False,
            handlelength=1.45,
            handletextpad=0.45,
            labelspacing=0.25,
            borderaxespad=0.15,
        )
        fig_path = os.path.join(figdir, "mcmc_reference_e1.png")
        save_figure(fig, figdir, "mcmc_reference_e1.png")
        plt.close(fig)

    print("=" * 72)
    print("E1 MCMC REFERENCE")
    print(f"  kappa mean={payload['mcmc']['kappa_mean']:.5f} sd={payload['mcmc']['kappa_sd']:.5f}")
    print(f"  MCMC CI95={tuple(round(v, 5) for v in payload['mcmc']['kappa_ci95'])} profile CI95={tuple(round(v, 5) for v in cal.ci95)}")
    print(f"  fixed coverage/NLPD={fixed_scores['coverage95']:.3f}/{fixed_scores['nlpd']:.3f}")
    print(f"  mixture coverage/NLPD={mix_scores['coverage95']:.3f}/{mix_scores['nlpd']:.3f}")
    print(f"  acceptance={payload['mcmc']['acceptance_rate']:.3f} runtime={payload['runtime_s']:.2f}s")
    print(f"  -> {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
