#!/usr/bin/env python
"""H2 / H3 diagnostic: sweep the process-noise inflation sigma_Q on E1.

The charter (HANDOFF §2.1) names sigma_Q as the knob that prevents covariance collapse /
overconfidence. H2 is only 'falsified' if NO admissible sigma_Q calibrates the posterior.
This script measures 95% field coverage, NLPD, innovation std, and gated-vs-ungated field
error across a sigma_Q grid, so we can pick a calibrated value before judging H2/H4.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from scipy.stats import norm
from rfmdt.utils import set_seed, load_config
from rfmdt.features import Heat1DExactFeatures
from rfmdt.engine import RecursiveTwin, EngineConfig
from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.calibration import calibrate_scalar


def factory(M):
    return lambda t0, kappa: Heat1DExactFeatures(M=M, kappa=kappa, t0=t0)


def coverage_nlpd(twin, run, prob, x_grid, query_times, nominal=0.95):
    zs, nlpd = [], []
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean, std = twin.predict(run, x_grid, tq)
        truth = prob.field(x_grid, tq)
        std = np.maximum(std, 1e-12)
        zs.append((truth - mean) / std)
        nlpd.append(0.5*np.log(2*np.pi*std**2) + 0.5*(truth-mean)**2/std**2)
    z = np.concatenate(zs)
    hw = norm.ppf(0.5 + nominal/2)
    return float(np.mean(np.abs(z) <= hw)), float(np.mean(np.concatenate(nlpd))), float(np.std(z))


def max_err_T(twin, run, prob, x_grid, T=0.5):
    tq = np.full_like(x_grid, T)
    mean, _ = twin.predict(run, x_grid, tq)
    return float(np.nanmax(np.abs(mean - prob.field(x_grid, tq))))


def main():
    cfg = load_config(os.path.join(_ROOT, "configs", "e1_heat1d.yaml"))
    rng = set_seed(int(cfg["seed"]))
    prob = Heat1DProblem(kappa_true=float(cfg["problem"]["kappa_true"]),
                         ic_coeffs={int(k): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()},
                         T=float(cfg["problem"]["T"]))
    edges = cfg["blocks"]["edges"]; M = cfg["engine"]["M"]
    ic = prob.ic_spec(41, 1e-3)
    comm, onl = cfg["commissioning"], cfg["online"]
    fault = [dict(x=float(cfg["fault"]["x"]), t_start=float(cfg["fault"]["t_start"]), bias=float(cfg["fault"]["bias"]))]
    x_grid = np.linspace(0.02, 0.98, 97)
    qt = cfg["uq"]["query_times"]

    grid = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
    rows = []
    print(f"{'sigma_Q':>9} {'kappa_hat':>9} {'cover95':>8} {'NLPD':>9} {'z_std':>7} "
          f"{'errT_ung':>9} {'errT_gat':>9} {'ratio':>6}")
    for sq in grid:
        ec = EngineConfig(M=M, lam=float(cfg["engine"]["lam"]), sigma_Q=sq,
                          gate=float(cfg["engine"]["gate"]))
        twin = RecursiveTwin(factory(M), ec)
        # recalibrate kappa under this sigma_Q (it affects the evidence)
        cal = calibrate_scalar(twin, ic, make_blocks(edges, prob.sample(comm["sensors_x"], comm["times"], float(comm["noise"]), set_seed(int(cfg["seed"])))),
                               bounds=tuple(cfg["calibration"]["bounds"]), n_grid=int(cfg["calibration"]["n_grid"]))
        kh = cal.kappa_hat
        rng2 = set_seed(int(cfg["seed"]) + 1)
        run_clean = twin.run(ic, make_blocks(edges, prob.sample(onl["sensors_x"], onl["times"], float(onl["noise"]), rng2)), kh, gate=None)
        cov, nlpd, zstd = coverage_nlpd(twin, run_clean, prob, x_grid, qt)
        rng3 = set_seed(int(cfg["seed"]) + 2)
        sf = prob.sample(onl["sensors_x"], onl["times"], float(onl["noise"]), rng3, faults=fault)
        run_ung = twin.run(ic, make_blocks(edges, sf), kh, gate=None)
        run_gat = twin.run(ic, make_blocks(edges, sf), kh, gate=float(cfg["engine"]["gate"]))
        eu, eg = max_err_T(twin, run_ung, prob, x_grid), max_err_T(twin, run_gat, prob, x_grid)
        ratio = eu / eg if eg > 0 else float("inf")
        rows.append(dict(sigma_Q=sq, kappa_hat=kh, coverage=cov, nlpd=nlpd, z_std=zstd,
                         errT_ungated=eu, errT_gated=eg, ratio=ratio))
        print(f"{sq:>9.0e} {kh:>9.4f} {cov:>8.3f} {nlpd:>9.3f} {zstd:>7.3f} "
              f"{eu:>9.4f} {eg:>9.4f} {ratio:>6.2f}")

    outp = os.path.join(_ROOT, "results", "e1_heat1d", "sigmaQ_sweep.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w") as f:
        json.dump(rows, f, indent=2)
    # recommend sigma_Q whose coverage is closest to 0.95
    best = min(rows, key=lambda r: abs(r["coverage"] - 0.95))
    print(f"\nRecommended sigma_Q (coverage closest to 0.95): {best['sigma_Q']:.0e} "
          f"(coverage={best['coverage']:.3f}, NLPD={best['nlpd']:.3f}, gate-ratio={best['ratio']:.2f})")


if __name__ == "__main__":
    main()
