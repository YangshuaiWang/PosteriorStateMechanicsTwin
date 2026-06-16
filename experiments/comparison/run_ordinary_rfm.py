#!/usr/bin/env python
"""Ordinary-RFM baseline runner (HANDOFF Phase 6 fair comparison).

Reconstructs the 1D heat field on the SAME E1 data as our method, using the
deterministic global random-feature collocation solver in
`rfmdt.baselines.ordinary_rfm` (NO Bayesian filter, NO calibrated UQ).

Fairness (identical to our method's E1):
    prob = Heat1DProblem(kappa_true=0.05, ic_coeffs={1:1.0,2:-0.5,3:0.4,4:0.2,5:0.15}, T=0.5)
    seed = 20260616
    online sensors x=[0.25,0.5,0.75], times 0.05..0.5 step 0.05, noise 0.01
    blocks edges 0..0.5 step 0.1  (used only by our method; the ordinary RFM is global)
Evaluation grid (identical):
    x = linspace(0.02, 0.98, 97), times [0.1, 0.25, 0.4, 0.5]
Reports: L2, Linf, (uncalibrated) 95% coverage, NLPD, wall-clock runtime.

We reproduce the *exact* random draw order of E1's run_e1: calibration sample,
sparse sample, then the clean online sample (the one used for reconstruction),
so the online sensor data fed to this baseline is byte-identical to ours.

Run:  python experiments/comparison/run_ordinary_rfm.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

# make src importable
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "src"))

from scipy.stats import norm

from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.baselines.ordinary_rfm import OrdinaryRFM, OrdinaryRFMConfig

# our-method reference (for an honest head-to-head); engine on same data
from rfmdt.features import Heat1DExactFeatures
from rfmdt.engine import RecursiveTwin, EngineConfig


SEED = 20260616
KAPPA_CAL = 0.0508          # the calibrated kappa_hat from E1 (results/e1_heat1d/metrics.json)
NOMINAL = 0.95
QUERY_X = np.linspace(0.02, 0.98, 97)
QUERY_T = [0.1, 0.25, 0.4, 0.5]


def reproduce_e1_online_sample(prob, rng):
    """Replay E1's RNG-consuming draws so the online clean sample matches exactly.

    run_e1 order: commissioning sample -> sparse sample -> clean online sample.
    We consume the first two to land on the identical online draw.
    """
    comm_x = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
    comm_t = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    onl_x = [0.25, 0.5, 0.75]
    onl_t = [round(0.05 * k, 10) for k in range(1, 11)]   # 0.05 .. 0.5 step 0.05
    noise = 0.01
    _ = prob.sample(comm_x, comm_t, noise, rng)           # commissioning (dense)
    _ = prob.sample(onl_x, comm_t, noise, rng)            # sparse (H5 identifiability)
    samp = prob.sample(onl_x, onl_t, noise, rng)          # clean online (reconstruction)
    return samp, onl_x, onl_t, noise


def eval_field(predict_fn, prob, x_grid, query_times):
    """L2/Linf of the reconstruction vs analytic truth on the query grid."""
    errs = []
    per_t = {}
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean = predict_fn(x_grid, tq)
        truth = prob.field(x_grid, tq)
        e = mean - truth
        errs.append(e)
        per_t[str(t)] = dict(l2=float(np.sqrt(np.mean(e ** 2))),
                             linf=float(np.max(np.abs(e))))
    e_all = np.concatenate(errs)
    l2 = float(np.sqrt(np.mean(e_all ** 2)))
    linf = float(np.max(np.abs(e_all)))
    return l2, linf, per_t


def eval_uq(predict_std_fn, prob, x_grid, query_times, nominal=NOMINAL):
    """Uncalibrated coverage + NLPD using the baseline's flat residual std."""
    zs, nlpd_terms = [], []
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean, std = predict_std_fn(x_grid, tq)
        truth = prob.field(x_grid, tq)
        std = np.maximum(std, 1e-12)
        zs.append((truth - mean) / std)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2)
                          + 0.5 * (truth - mean) ** 2 / std ** 2)
    z = np.concatenate(zs)
    half = norm.ppf(0.5 + nominal / 2.0)
    coverage = float(np.mean(np.abs(z) <= half))
    nlpd = float(np.mean(np.concatenate(nlpd_terms)))
    return coverage, nlpd


def run_our_method(prob, samp_clean, edges, x_grid, query_times):
    """Re-run the engine on the identical online data for a fair side-by-side."""
    M = 12
    ec = EngineConfig(M=M, lam=1e-6, sigma_Q=0.005, gate=3.0, n_interface=0)
    twin = RecursiveTwin(lambda t0, kappa: Heat1DExactFeatures(M=M, kappa=kappa, t0=t0), ec)
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)
    blocks = make_blocks(edges, samp_clean)
    t0 = time.perf_counter()
    run = twin.run(ic, blocks, KAPPA_CAL, gate=None)
    runtime = time.perf_counter() - t0
    l2, linf, per_t = eval_field(
        lambda x, t: twin.predict(run, x, t)[0], prob, x_grid, query_times)
    # calibrated UQ
    zs, nlpd_terms = [], []
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean, std = twin.predict(run, x_grid, tq)
        truth = prob.field(x_grid, tq)
        std = np.maximum(std, 1e-12)
        zs.append((truth - mean) / std)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2)
                          + 0.5 * (truth - mean) ** 2 / std ** 2)
    z = np.concatenate(zs)
    half = norm.ppf(0.5 + NOMINAL / 2.0)
    return dict(method="ours (recursive Bayesian RFM)", l2=l2, linf=linf,
                coverage95=float(np.mean(np.abs(z) <= half)),
                nlpd=float(np.mean(np.concatenate(nlpd_terms))),
                runtime_s=runtime, per_time=per_t)


def main():
    rng = np.random.default_rng(SEED)
    prob = Heat1DProblem(kappa_true=0.05,
                         ic_coeffs={1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15},
                         T=0.5)
    edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    samp, onl_x, onl_t, noise = reproduce_e1_online_sample(prob, rng)
    sx, st, sy, ss = samp["sx"], samp["st"], samp["sy"], samp["ssigma"]

    # --- honest tuning (see _tune2.py diagnostic) ---
    # Ordinary RFM has the classic random-feature accuracy/conditioning tradeoff:
    # a light ridge gives the best field accuracy (L2~4e-2) but a poorly conditioned
    # design (cond~1e11); a heavier ridge conditions the system at the cost of
    # accuracy. We report BOTH, honestly, since the ill-conditioning is precisely
    # what our recursive square-root engine removes (our block-0 cond ~ 1.0).
    SCAN_BOUNDS = (0.01, 0.1)   # physically reasonable kappa window for the misfit scan
    SCAN_N = 37
    base = dict(M=200, x_scale=6.0, t_scale=3.0,
                n_coll_x=60, n_coll_t=40, n_bc_t=40, n_ic_x=60, seed=SEED)

    def fit_variant(lam):
        cfg = OrdinaryRFMConfig(lam=lam, **base)
        solver = OrdinaryRFM(prob, cfg)
        # fixed calibrated kappa
        t0 = time.perf_counter()
        fit_fx = solver.fit_kappa(KAPPA_CAL, sx, st, sy, ss)
        rt_fx = time.perf_counter() - t0
        l2_fx, linf_fx, per_fx = eval_field(fit_fx.predict, prob, QUERY_X, QUERY_T)
        cov_fx, nlpd_fx = eval_uq(fit_fx.predict_with_std, prob, QUERY_X, QUERY_T)
        # kappa estimated by data-misfit scan (deterministic, non-Bayesian)
        t0 = time.perf_counter()
        khat, kgrid, kmis = solver.estimate_kappa(sx, st, sy, ss, SCAN_BOUNDS, SCAN_N)
        fit_es = solver.fit_kappa(khat, sx, st, sy, ss)
        rt_es = time.perf_counter() - t0
        l2_es, linf_es, per_es = eval_field(fit_es.predict, prob, QUERY_X, QUERY_T)
        cov_es, nlpd_es = eval_uq(fit_es.predict_with_std, prob, QUERY_X, QUERY_T)
        return dict(
            lam=lam,
            fixed_kappa=dict(
                kappa=KAPPA_CAL, L2=l2_fx, Linf=linf_fx,
                coverage95_uncalibrated=cov_fx, nlpd_uncalibrated=nlpd_fx,
                sensor_rmse=fit_fx.sensor_rmse, pde_residual_rms=fit_fx.pde_residual_rms,
                cond=fit_fx.cond, resid_std=fit_fx.resid_std,
                runtime_s=rt_fx, per_time=per_fx),
            estimated_kappa=dict(
                kappa_hat=khat, scan_bounds=list(SCAN_BOUNDS), L2=l2_es, Linf=linf_es,
                coverage95_uncalibrated=cov_es, nlpd_uncalibrated=nlpd_es,
                sensor_rmse=fit_es.sensor_rmse, pde_residual_rms=fit_es.pde_residual_rms,
                cond=fit_es.cond, resid_std=fit_es.resid_std, runtime_s=rt_es,
                scan_kappa=kgrid.tolist(), scan_misfit=kmis.tolist(), per_time=per_es),
        )

    light = fit_variant(1e-9)    # headline: best accuracy, ill-conditioned
    regd = fit_variant(1e-7)     # well(er)-conditioned variant, lower accuracy

    # headline = light-ridge fixed-calibrated-kappa fit
    head = light["fixed_kappa"]

    # ---------------- our method (same data, for context) ------------------
    ours = run_our_method(prob, samp, edges, QUERY_X, QUERY_T)

    out = dict(
        method="ordinary_rfm (deterministic global random-feature collocation, NO Bayesian layer)",
        experiment="E1_heat1d", seed=SEED, kappa_true=0.05,
        eval_grid=dict(x="linspace(0.02,0.98,97)", times=QUERY_T, n_x=int(QUERY_X.size),
                       nominal=NOMINAL),
        sensor_data=dict(x=onl_x, times=onl_t, noise=noise, n_obs=int(sx.size)),
        config=dict(**base, scan_bounds=list(SCAN_BOUNDS)),
        headline=dict(L2=head["L2"], Linf=head["Linf"],
                      coverage95=head["coverage95_uncalibrated"],
                      nlpd=head["nlpd_uncalibrated"], runtime_s=head["runtime_s"],
                      kappa=KAPPA_CAL, lam=1e-9, cond=head["cond"],
                      uq_note="coverage95/nlpd are UNCALIBRATED (flat residual std)"),
        variants={"light_ridge_lam1e-9": light, "regularized_lam1e-7": regd},
        our_method_reference=ours,
        notes=("Ordinary RFM = single global least-squares fit of random tanh features "
               "over the whole space-time slab (PDE-residual + BC + IC + sensor rows), "
               "solved once by Tikhonov least squares. No recursive Bayesian filter, no "
               "block covariance propagation, no calibrated posterior. Light ridge "
               "(lam=1e-9) gives best field accuracy but cond~2e11; lam=1e-7 conditions "
               "the design (cond~2e9) at ~4x worse L2. kappa estimated by a 1-D data-misfit "
               "scan over a physical window [0.01,0.1] recovers ~0.055 (true 0.05). "
               "coverage95/nlpd use a flat residual-based std and are NOT calibrated."),
    )

    out_path = os.path.join(_HERE, "..", "..", "results", "comparison", "ordinary_rfm.json")
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("=" * 76)
    print("ORDINARY-RFM BASELINE (honest, deterministic collocation, NO Bayesian layer)")
    print(f"  sensor n_obs                 = {sx.size}")
    for tag, v in [("light lam=1e-9", light), ("regd  lam=1e-7", regd)]:
        fx, es = v["fixed_kappa"], v["estimated_kappa"]
        print(f"  [{tag}] fixed k={KAPPA_CAL}: L2={fx['L2']:.4e} Linf={fx['Linf']:.4e}"
              f" cond={fx['cond']:.2e} srmse={fx['sensor_rmse']:.3e}")
        print(f"  [{tag}] est k={es['kappa_hat']:.4f}: L2={es['L2']:.4e} Linf={es['Linf']:.4e}")
    print(f"  uncalibrated cov95/nlpd (headline) = {head['coverage95_uncalibrated']:.3f}"
          f" / {head['nlpd_uncalibrated']:.4f}")
    print(f"  HEADLINE (light, fixed k)    L2={head['L2']:.4e} Linf={head['Linf']:.4e}"
          f" runtime={head['runtime_s']*1e3:.1f} ms")
    print(f"  OUR METHOD (same data)       L2={ours['l2']:.4e} Linf={ours['linf']:.4e}"
          f" cov95={ours['coverage95']:.3f} nlpd={ours['nlpd']:.4f}"
          f" runtime={ours['runtime_s']*1e3:.1f} ms")
    print(f"  metrics -> {out_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
