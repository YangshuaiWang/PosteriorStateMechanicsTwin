#!/usr/bin/env python
"""Inverse-PINN baseline on the E2 2D-chip case (red-team R3, "ideally E2").

Apples-to-apples with our recursive twin: SAME problem, SAME seed, SAME sparse sensor
stream (12 sensors x 10 times, noise 0.01), SAME 30x30 query grid at t in {0.15,0.3,0.5}.
In run_e2.py the clean sensor sample is the FIRST rng draw, so we reproduce it byte-for-byte
with one default_rng(SEED) draw. The PINN infers kappa AND the two source intensities (known
locations/widths) -- the same unknowns our T2 step estimates.

Reports L2, Linf, coverage95, NLPD, rel_L2 @ t=0.5, kappa_hat, source intensities, runtime.

Run:  python experiments/comparison/run_pinn_e2.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rfmdt.pdes.heat2d import Heat2DProblem  # noqa: E402
from rfmdt.baselines.pinn2d import PINN2DConfig, PINN2DEnsemble, InversePINN2D  # noqa: E402

# ----------------------------- protocol constants (configs/e2_chip2d.yaml) --- #
SEED = 20260616
KAPPA_TRUE = 0.05
T = 0.5
K_TRUTH = 16
IC_COEFFS = {(1, 1): 0.6, (2, 1): 0.2, (1, 2): 0.2}
SOURCES = [dict(x=0.30, y=0.30, width=0.08, intensity=4.0),
           dict(x=0.70, y=0.60, width=0.08, intensity=3.0)]
SENSOR_P = np.array([[0.2, 0.2], [0.5, 0.2], [0.8, 0.2], [0.2, 0.5], [0.5, 0.5], [0.8, 0.5],
                     [0.2, 0.8], [0.5, 0.8], [0.8, 0.8], [0.35, 0.65], [0.65, 0.35], [0.5, 0.9]], float)
TIMES = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], float)
NOISE = 0.01
QUERY_TIMES = [0.15, 0.3, 0.5]
NOMINAL = 0.95


def grid_points(n=30, lo=0.05, hi=0.95):
    g = np.linspace(lo, hi, n)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    return np.column_stack([GX.ravel(), GY.ravel()])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--adam-iters", type=int, default=12000)
    ap.add_argument("--lbfgs-iters", type=int, default=400)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--ensemble", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(_ROOT, "results", "comparison", "pinn_e2.json"))
    args = ap.parse_args()

    torch_threads = None
    try:
        import torch
        n_thr = os.environ.get("SLURM_CPUS_ON_NODE") or os.environ.get("PINN_THREADS")
        n_thr = int(n_thr) if n_thr else 2
        torch.set_num_threads(max(1, n_thr))
        torch_threads = torch.get_num_threads()
    except Exception:
        pass

    prob = Heat2DProblem(kappa_true=KAPPA_TRUE, ic_coeffs=IC_COEFFS, sources=SOURCES, T=T, K_truth=K_TRUTH)
    # reproduce run_e2.py's FIRST rng draw == the clean online sensor stream
    rng = np.random.default_rng(SEED)
    samp = prob.sample(SENSOR_P, TIMES, NOISE, rng)
    P, st, sy = samp["P"], samp["st"], samp["sy"]
    print(f"[data] {P.shape[0]} obs from {SENSOR_P.shape[0]} sensors x {TIMES.size} times; "
          f"rms(noisy-clean)={np.sqrt(np.mean((sy-samp['clean'])**2)):.4f} (~{NOISE})", flush=True)

    cfg = PINN2DConfig(width=args.width, depth=args.depth,
                       adam_iters=args.adam_iters, lbfgs_iters=args.lbfgs_iters,
                       kappa_init=0.05, q_init=1.0,
                       print_every=max(args.adam_iters // 6, 1), device="cpu")

    t0 = time.time()
    with_uq = args.ensemble >= 2
    if with_uq:
        ens = PINN2DEnsemble(IC_COEFFS, SOURCES, T, cfg, n_members=args.ensemble, base_seed=SEED)
        ens.fit(P, st, sy, verbose=True)
        kappa_hats = ens.kappa_hats()
        q_members = ens.q_hats()
        kappa_hat = float(np.mean(kappa_hats))
        q_hat = np.mean(np.array(q_members), axis=0).tolist()
        predict_fn = lambda Pq, t: ens.predict(Pq, t, noise=NOISE)
    else:
        pinn = InversePINN2D(IC_COEFFS, SOURCES, T, cfg, seed=SEED)
        out = pinn.fit(P, st, sy, verbose=True)
        kappa_hats = [pinn.kappa_value()]; q_members = [pinn.q_values()]
        kappa_hat = pinn.kappa_value(); q_hat = pinn.q_values()
        predict_fn = lambda Pq, t: (pinn.predict(Pq, t), np.full(Pq.shape[0], NOISE))
    runtime = time.time() - t0

    # ----- evaluation on the 30x30 query grid -----
    from scipy.stats import norm
    Pq = grid_points(30)
    errs, zs, nlpd_terms, per_time = [], [], [], {}
    for t in QUERY_TIMES:
        mean, std = predict_fn(Pq, t)
        std = np.maximum(std, 1e-12)
        truth = prob.field(Pq, t)
        err = mean - truth
        z = (truth - mean) / std
        errs.append(err); zs.append(z)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2) + 0.5 * (truth - mean) ** 2 / std ** 2)
        per_time[str(t)] = dict(L2=float(np.sqrt(np.mean(err ** 2))), Linf=float(np.max(np.abs(err))))
    err_all = np.concatenate(errs); z = np.concatenate(zs)
    mT, _ = predict_fn(Pq, 0.5); trT = prob.field(Pq, 0.5)
    rel_L2_T = float(np.sqrt(np.mean((mT - trT) ** 2)) / np.sqrt(np.mean(trT ** 2)))

    result = dict(
        method="inverse_pinn_2d", protocol="E2_chip2d", seed=SEED,
        kappa_true=KAPPA_TRUE, kappa_hat=kappa_hat, kappa_hat_members=kappa_hats,
        kappa_abs_err=float(abs(kappa_hat - KAPPA_TRUE)),
        source_true=[s["intensity"] for s in SOURCES], source_est=q_hat, source_est_members=q_members,
        L2=float(np.sqrt(np.mean(err_all ** 2))), Linf=float(np.max(np.abs(err_all))),
        rel_L2_T=rel_L2_T, per_time=per_time,
        coverage95=float(np.mean(np.abs(z) <= norm.ppf(0.5 + NOMINAL / 2.0))),
        nlpd=float(np.mean(np.concatenate(nlpd_terms))),
        runtime_s=float(runtime), n_obs=int(P.shape[0]),
        config=dict(width=args.width, depth=args.depth, adam_iters=args.adam_iters,
                    lbfgs_iters=args.lbfgs_iters, ensemble=args.ensemble,
                    w_pde=cfg.w_pde, w_ic=cfg.w_ic, w_data=cfg.w_data, torch_threads=torch_threads),
        uq_kind=("deep_ensemble_approx" if with_uq else "none_pointwise"),
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print("=" * 72)
    print("PINN BASELINE E2 (honest)")
    print(f"  kappa_true = {KAPPA_TRUE}   kappa_hat = {kappa_hat:.5f} (|err|={result['kappa_abs_err']:.5f})")
    print(f"  sources true={result['source_true']} est={[round(v,3) for v in q_hat]}")
    print(f"  L2(grid)={result['L2']:.5f}  Linf={result['Linf']:.5f}  relL2@0.5={rel_L2_T:.4f}")
    print(f"  coverage95={result['coverage95']:.3f}  NLPD={result['nlpd']:.4f}  runtime_s={runtime:.1f}")
    print(f"  -> {args.out}")
    print("=" * 72)
    return result


if __name__ == "__main__":
    main()
