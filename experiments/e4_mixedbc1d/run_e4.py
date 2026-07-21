#!/usr/bin/env python
"""E4: a non-Dirichlet 1D heat demonstration.

This is a small positive generality check for the manuscript: the same recursive
closed-form engine is run with a Neumann--Dirichlet eigenbasis instead of the
Dirichlet sine basis used in E1.
"""
from __future__ import annotations

import argparse
import os
import site
import sys
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from rfmdt.calibration import calibrate_scalar
from rfmdt.engine import EngineConfig, ICSpec, RecursiveTwin
from rfmdt.features import Heat1DMixedBCExactFeatures
from rfmdt.pdes import make_blocks
from rfmdt.utils import config_hash, load_config, set_seed, write_metrics
from rfmdt.figure_style import OKABE_ITO, clean_axis, save_figure


@dataclass
class Heat1DMixedBCProblem:
    kappa_true: float = 0.05
    ic_coeffs: Dict[int, float] = field(
        default_factory=lambda: {1: 1.0, 2: -0.45, 3: 0.25, 4: 0.15}
    )
    T: float = 0.5

    def field(self, x, t) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, float))
        t = np.atleast_1d(np.asarray(t, float))
        x, t = np.broadcast_arrays(x, t)
        out = np.zeros(np.shape(x))
        for k, b in self.ic_coeffs.items():
            alpha = (int(k) - 0.5) * np.pi
            out = out + b * np.cos(alpha * x) * np.exp(-self.kappa_true * alpha**2 * t)
        return out

    def ic_spec(self, n_nodes: int = 41, sigma: float = 1e-3) -> ICSpec:
        x = np.linspace(0.0, 1.0, n_nodes + 2)[1:-1]
        return ICSpec(x=x, u0=self.field(x, np.zeros_like(x)), sigma=sigma)

    def sample(self, x_sensors, times, noise: float, rng: np.random.Generator):
        x_sensors = np.atleast_1d(np.asarray(x_sensors, float))
        times = np.atleast_1d(np.asarray(times, float))
        xx, tt = np.meshgrid(x_sensors, times, indexing="ij")
        sx = xx.ravel()
        st = tt.ravel()
        clean = self.field(sx, st)
        sy = clean + rng.normal(0.0, noise, clean.shape)
        return {
            "sx": sx,
            "st": st,
            "sy": sy,
            "ssigma": np.full(sx.shape, noise),
            "clean": clean,
            "faulty": np.zeros(sx.shape, dtype=bool),
        }


def build_twin(cfg):
    e = cfg["engine"]
    ec = EngineConfig(
        M=int(e["M"]),
        lam=float(e["lam"]),
        sigma_Q=float(e["sigma_Q"]),
        gate=float(e["gate"]),
        n_interface=int(e.get("n_interface", 0)),
    )
    return RecursiveTwin(
        lambda t0, kappa: Heat1DMixedBCExactFeatures(M=int(e["M"]), kappa=kappa, t0=t0),
        ec,
    )


def coverage_and_nlpd(twin, run, prob, x_grid, query_times, nominal=0.95):
    zs = []
    nlpd_terms = []
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean, std = twin.predict(run, x_grid, tq)
        truth = prob.field(x_grid, tq)
        std = np.maximum(std, 1e-12)
        z = (truth - mean) / std
        zs.append(z)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std**2) + 0.5 * (truth - mean) ** 2 / std**2)
    z = np.concatenate(zs)
    halfwidth = norm.ppf(0.5 + nominal / 2.0)
    return {
        "coverage": float(np.mean(np.abs(z) <= halfwidth)),
        "nlpd": float(np.mean(np.concatenate(nlpd_terms))),
        "z_field": z,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = set_seed(int(cfg["seed"]))

    out = os.path.join(_ROOT, cfg.get("output_dir", "results/e4_mixedbc1d"))
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    prob = Heat1DMixedBCProblem(
        kappa_true=float(cfg["problem"]["kappa_true"]),
        ic_coeffs={int(k): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()},
        T=float(cfg["problem"]["T"]),
    )
    twin = build_twin(cfg)
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)
    edges = cfg["blocks"]["edges"]

    comm = cfg["commissioning"]
    samp_comm = prob.sample(comm["sensors_x"], comm["times"], float(comm["noise"]), rng)
    blocks_comm = make_blocks(edges, samp_comm)
    cal = calibrate_scalar(
        twin,
        ic,
        blocks_comm,
        bounds=tuple(cfg["calibration"]["bounds"]),
        n_grid=int(cfg["calibration"]["n_grid"]),
    )

    onl = cfg["online"]
    samp_online = prob.sample(onl["sensors_x"], onl["times"], float(onl["noise"]), rng)
    blocks_online = make_blocks(edges, samp_online)
    run = twin.run(ic, blocks_online, cal.kappa_hat, gate=None)

    x_grid = np.linspace(0.0, 1.0, 121)
    query_times = cfg["uq"]["query_times"]
    uq = coverage_and_nlpd(twin, run, prob, x_grid, query_times, float(cfg["uq"]["coverage_nominal"]))
    tq = np.full_like(x_grid, float(query_times[-1]))
    mean, std = twin.predict(run, x_grid, tq)
    truth = prob.field(x_grid, tq)
    rel_l2 = float(np.sqrt(np.mean((mean - truth) ** 2)) / np.sqrt(np.mean(truth**2)))
    z_innov = np.array([r["z"] for r in run.innov])

    metrics = {
        "config_name": cfg.get("name"),
        "boundary_conditions": "u_x(0,t)=0, u(1,t)=0",
        "kappa_true": prob.kappa_true,
        "calibration": {
            "kappa_hat": float(cal.kappa_hat),
            "ci95": list(cal.ci95),
            "truth_in_ci": bool(cal.ci95[0] <= prob.kappa_true <= cal.ci95[1]),
            "n_obs": int(samp_comm["sx"].size),
        },
        "field": {
            "relative_l2_final": rel_l2,
            "coverage95": uq["coverage"],
            "nlpd": uq["nlpd"],
        },
        "innovation_clean": {
            "mean": float(np.mean(z_innov)),
            "std": float(np.std(z_innov)),
            "n": int(z_innov.size),
        },
        "condition_number_block0": float(run.blocks[0].post.condition_number()),
    }

    _fig_calibration(figdir, cal, prob)
    _fig_field(figdir, x_grid, mean, std, truth, float(query_times[-1]))
    path = write_metrics(
        os.path.join(out, "metrics.json"),
        metrics,
        config=cfg,
        seed=int(cfg["seed"]),
        config_hash=config_hash(cfg),
    )

    print("=" * 70)
    print("E4 MIXED-BOUNDARY RESULTS")
    print(f"  kappa_hat              = {cal.kappa_hat:.5f}  CI95={tuple(round(c,5) for c in cal.ci95)}")
    print(f"  truth in CI            = {metrics['calibration']['truth_in_ci']}")
    print(f"  rel L2 at T            = {rel_l2:.4e}")
    print(f"  coverage(95%) / NLPD   = {uq['coverage']:.3f} / {uq['nlpd']:.3f}")
    print(f"  innovation mean/std    = {metrics['innovation_clean']['mean']:+.3f} / {metrics['innovation_clean']['std']:.3f}")
    print(f"  cond block0            = {metrics['condition_number_block0']:.3e}")
    print(f"  metrics -> {path}")
    print("=" * 70)


def _fig_calibration(figdir, cal, prob):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(cal.grid_kappa, cal.grid_loglik, lw=1.4, color=OKABE_ITO["blue"])
    ax.axvline(cal.kappa_hat, color=OKABE_ITO["vermillion"], ls="--", label=fr"$\hat\alpha$={cal.kappa_hat:.4f}")
    ax.axvline(prob.kappa_true, color="k", ls=":", label=fr"$\alpha_{{\mathrm{{true}}}}$={prob.kappa_true}")
    ax.axvspan(cal.ci95[0], cal.ci95[1], color=OKABE_ITO["vermillion"], alpha=0.15, label="95% CI")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("prequential log-likelihood")
    clean_axis(ax, grid=True)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, figdir, "F1_mixedbc_calibration.png")
    plt.close(fig)


def _fig_field(figdir, x_grid, mean, std, truth, t_final):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.fill_between(x_grid, mean - 1.96 * std, mean + 1.96 * std, color=OKABE_ITO["sky"], alpha=0.22, label="95% band")
    ax.plot(x_grid, mean, color=OKABE_ITO["blue"], lw=1.3, label="posterior mean")
    ax.plot(x_grid, truth, "k--", lw=1.1, label="truth")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$u(x,t)$")
    ax.set_title(f"Mixed BC field at t={t_final:g}")
    clean_axis(ax, grid=True)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, figdir, "F2_mixedbc_field.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
