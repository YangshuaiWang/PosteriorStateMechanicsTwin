#!/usr/bin/env python
"""GP-regression baseline on E1 (1D heat) -- HANDOFF Phase 6 head-to-head.

Apples-to-apples with our method: SAME E1 data, SAME query grid / times, SAME
metric definitions (L2 = RMSE over space; Linf = max abs error; 95% coverage
of the credible band; NLPD; wall-clock runtime).

We evaluate four GP variants honestly and report all of them:
  - rbf            : pure physics-agnostic RBF GP, zero mean.
  - matern52       : pure physics-agnostic Matern-5/2 GP, zero mean.
  - rbf+sine       : RBF GP on the residual of a truncated-sine physics mean.
  - matern52+sine  : Matern-5/2 GP on the residual of a sine physics mean.
The "best" entry (by NLPD on the query grid) is also surfaced, but the full
table is written so nothing is cherry-picked.

Run (server):  python experiments/comparison/run_gp.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.stats import norm

# make the verified engine importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from rfmdt.pdes import Heat1DProblem  # noqa: E402
from rfmdt.baselines.gp import GPField  # noqa: E402


# ----------------------------- E1 data (fairness spec) --------------------- #
SEED = 20260616
NOISE = 0.01
ONLINE_X = [0.25, 0.5, 0.75]
ONLINE_T = [round(0.05 * i, 2) for i in range(1, 11)]  # 0.05 .. 0.50 step .05
QUERY_X = np.linspace(0.02, 0.98, 97)
QUERY_T = [0.1, 0.25, 0.4, 0.5]
NOMINAL = 0.95


def make_e1_problem() -> Heat1DProblem:
    return Heat1DProblem(kappa_true=0.05,
                         ic_coeffs={1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15},
                         T=0.5)


def make_e1_sample(prob: Heat1DProblem) -> dict:
    rng = np.random.default_rng(SEED)
    return prob.sample(ONLINE_X, ONLINE_T, NOISE, rng)


# ----------------------------- metric protocol (identical to E1) ----------- #
def evaluate(gp: GPField, prob: Heat1DProblem) -> dict:
    """L2/Linf per query time + aggregate, plus coverage & NLPD over the grid.

    Mirrors experiments/e1_heat1d/run_e1.py:
      L2(t)   = sqrt(nanmean(err^2))         (RMSE over space)
      Linf(t) = nanmax(|err|)
      z       = (truth - mean)/std,  pooled over all query points x all times
      coverage= mean(|z| <= z_{0.5+nom/2})
      NLPD    = mean(0.5 log(2 pi std^2) + 0.5 (truth-mean)^2/std^2)
    """
    l2_per_t, linf_per_t = {}, {}
    all_err2, all_abserr = [], []
    zs, nlpd_terms = [], []
    for t in QUERY_T:
        tq = np.full_like(QUERY_X, t)
        mean, std = gp.predict(QUERY_X, tq)
        truth = prob.field(QUERY_X, tq)
        err = mean - truth
        l2_per_t[str(t)] = float(np.sqrt(np.nanmean(err ** 2)))
        linf_per_t[str(t)] = float(np.nanmax(np.abs(err)))
        all_err2.append(err ** 2)
        all_abserr.append(np.abs(err))
        std = np.maximum(std, 1e-12)
        z = (truth - mean) / std
        zs.append(z)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2) + 0.5 * (truth - mean) ** 2 / std ** 2)

    z = np.concatenate(zs)
    nlpd = float(np.mean(np.concatenate(nlpd_terms)))
    halfwidth = norm.ppf(0.5 + NOMINAL / 2.0)
    coverage = float(np.mean(np.abs(z) <= halfwidth))

    # aggregate L2 over the whole query set (pooled RMSE), Linf overall
    l2_all = float(np.sqrt(np.nanmean(np.concatenate(all_err2))))
    linf_all = float(np.nanmax(np.concatenate(all_abserr)))

    # reliability-diagram data (same construction as E1)
    levels = np.linspace(0.05, 0.99, 20)
    emp = [float(np.mean(np.abs(z) <= norm.ppf(0.5 + p / 2.0))) for p in levels]

    return dict(
        L2=l2_all, Linf=linf_all,
        L2_per_t=l2_per_t, Linf_per_t=linf_per_t,
        coverage95=coverage, nominal=NOMINAL, nlpd=nlpd,
        rel_levels=levels.tolist(), rel_emp=emp,
    )


def run_variant(kernel: str, mean: str, prob, sample, sigma_f_floor: float = 0.3) -> dict:
    t0 = time.perf_counter()
    gp = GPField(kernel=kernel, mean=mean, noise=NOISE, sigma_f_floor=sigma_f_floor)
    gp.fit(sample["sx"], sample["st"], sample["sy"],
           n_restarts=8, rng=np.random.default_rng(SEED + 1))
    metrics = evaluate(gp, prob)
    runtime = time.perf_counter() - t0
    metrics["runtime_s"] = float(runtime)
    metrics["nlml_train"] = float(gp.nlml)
    metrics["hyperparams"] = gp.theta
    if gp._mean_fn is not None:
        metrics["physics_mean_kappa"] = float(gp._mean_fn.kappa)
    return metrics


def main():
    prob = make_e1_problem()
    sample = make_e1_sample(prob)
    n_obs = int(sample["sx"].size)

    # (kernel, mean, sigma_f_floor). The two "+sine" entries use a fair signal-std
    # floor so their UQ does not degenerate; the "+sine(degenerate)" entries set the
    # floor ~0 and are kept as an HONEST ablation showing the type-II MLE pathology.
    variants = [
        ("rbf", "zero", 1e-4),
        ("matern52", "zero", 1e-4),
        ("rbf", "sine", 0.3),
        ("matern52", "sine", 0.3),
        ("rbf", "sine", 1e-6),       # degenerate ablation (sigma_f -> floor)
    ]
    results = {}
    for kernel, mean, floor in variants:
        name = f"{kernel}+{mean}" if mean != "zero" else kernel
        if mean == "sine" and floor < 1e-3:
            name += "(degenerate)"
        print(f"[gp] fitting variant {name} (sf_floor={floor}) ...", flush=True)
        results[name] = run_variant(kernel, mean, prob, sample, sigma_f_floor=floor)
        r = results[name]
        print(f"     L2={r['L2']:.4e}  Linf={r['Linf']:.4e}  cov95={r['coverage95']:.3f}"
              f"  NLPD={r['nlpd']:.4f}  t={r['runtime_s']:.3f}s  theta={r['hyperparams']}",
              flush=True)

    # pick the "headline" variant by NLPD (lower is better) among the NON-degenerate
    # variants; the degenerate ablation is reported but never used as the headline.
    candidates = [k for k in results if "degenerate" not in k]
    best_name = min(candidates, key=lambda k: results[k]["nlpd"])
    headline = results[best_name]

    out = dict(
        method="GP regression (physics-agnostic RBF/Matern; optional physics-informed sine mean)",
        experiment="E1_heat1d",
        seed=SEED,
        data=dict(online_x=ONLINE_X, online_t=ONLINE_T, noise=NOISE, n_obs=n_obs),
        query=dict(x="linspace(0.02,0.98,97)", times=QUERY_T, nominal=NOMINAL),
        headline_variant=best_name,
        headline=dict(
            L2=headline["L2"], Linf=headline["Linf"],
            coverage95=headline["coverage95"], nlpd=headline["nlpd"],
            runtime_s=headline["runtime_s"],
        ),
        variants=results,
        our_method_reference=dict(
            coverage95=0.9226804123711341, nlpd=-4.500899267852895,
            note="from results/e1_heat1d/metrics.json H2_uq (same query grid/times).",
        ),
    )

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "comparison")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "gp.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("=" * 70)
    print(f"GP baseline (E1) -> {out_path}")
    print(f"  headline variant : {best_name}")
    print(f"  L2 / Linf        : {headline['L2']:.4e} / {headline['Linf']:.4e}")
    print(f"  coverage95       : {headline['coverage95']:.3f}  (nominal {NOMINAL})")
    print(f"  NLPD             : {headline['nlpd']:.4f}")
    print(f"  runtime_s        : {headline['runtime_s']:.3f}")
    print(f"  (ours ref) cov95={out['our_method_reference']['coverage95']:.3f}"
          f"  NLPD={out['our_method_reference']['nlpd']:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
