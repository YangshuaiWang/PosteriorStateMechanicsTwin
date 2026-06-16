#!/usr/bin/env python
"""Run the inverse-PINN baseline on the E1 1D-heat case (HANDOFF Phase 6).

Apples-to-apples with our recursive-twin method: SAME problem, SAME seed, SAME
online sensor data (x=[0.25,0.5,0.75], t=0.05..0.5 step .05, noise=0.01), SAME
query grid x=linspace(0.02,0.98,97) at t in [0.1,0.25,0.4,0.5].

The PINN gets the *clean* online sensor stream (no injected fault) -- identical to
what our method assimilates in run_e1.py's H2/UQ block. We replicate run_e1.py's
RNG draw order so the noise realization is byte-for-byte the same.

Reports: L2, Linf vs truth on the query grid, kappa_hat, 95% coverage, NLPD,
and wall-clock runtime. This is expected to be the slowest baseline.

Run:  python experiments/comparison/run_pinn.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

# make src importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rfmdt.pdes import Heat1DProblem, make_blocks  # noqa: E402
from rfmdt.baselines.pinn import PINNConfig, PINNEnsemble, InversePINN  # noqa: E402


# ----------------------------- protocol constants ---------------------------- #
SEED = 20260616
KAPPA_TRUE = 0.05
IC_COEFFS = {1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15}
T = 0.5
NOISE = 0.01

# blocks edges 0..0.5 step .1
EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# commissioning (dense) -- generated first in run_e1.py so we must draw it too
COMM_X = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
COMM_T = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

# online (sparse) sensors -- this is the stream the PINN trains on
ONLINE_X = [0.25, 0.5, 0.75]
ONLINE_T = [round(0.05 * k, 2) for k in range(1, 11)]   # 0.05 .. 0.50 step .05

# evaluation
QUERY_X = np.linspace(0.02, 0.98, 97)
QUERY_TIMES = [0.1, 0.25, 0.4, 0.5]
NOMINAL = 0.95


def set_seed_like_engine(seed: int) -> np.random.Generator:
    """Match rfmdt.utils.set_seed (default_rng)."""
    return np.random.default_rng(seed)


def reproduce_online_clean(prob: Heat1DProblem):
    """Replicate run_e1.py's RNG draw order to recover the IDENTICAL noisy online data.

    run_e1.py consumes the rng in this order before the clean online sample:
      1) commissioning sample      (COMM_X x COMM_T)
      2) sparse identifiability    (ONLINE_X x COMM_T)
      3) clean online sample       (ONLINE_X x ONLINE_T)   <-- what the PINN uses
    """
    rng = set_seed_like_engine(SEED)
    _ = prob.sample(COMM_X, COMM_T, NOISE, rng)            # draw #1
    _ = prob.sample(ONLINE_X, COMM_T, NOISE, rng)          # draw #2
    samp_clean = prob.sample(ONLINE_X, ONLINE_T, NOISE, rng)  # draw #3
    return samp_clean


def metrics_on_grid(predict_fn, prob, with_uq: bool):
    """L2 / Linf over the full (QUERY_X x QUERY_TIMES) grid; optional coverage/NLPD."""
    from scipy.stats import norm
    errs, zs, nlpd_terms = [], [], []
    per_time = {}
    for t in QUERY_TIMES:
        tq = np.full_like(QUERY_X, t)
        truth = prob.field(QUERY_X, tq)
        if with_uq:
            mean, std = predict_fn(QUERY_X, tq)
            std = np.maximum(std, 1e-12)
            z = (truth - mean) / std
            zs.append(z)
            nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2)
                              + 0.5 * (truth - mean) ** 2 / std ** 2)
        else:
            mean = predict_fn(QUERY_X, tq)
        err = mean - truth
        errs.append(err)
        per_time[str(t)] = dict(L2=float(np.sqrt(np.mean(err ** 2))),
                                Linf=float(np.max(np.abs(err))))
    err_all = np.concatenate(errs)
    out = dict(L2=float(np.sqrt(np.mean(err_all ** 2))),
               Linf=float(np.max(np.abs(err_all))),
               per_time=per_time)
    if with_uq:
        z = np.concatenate(zs)
        half = norm.ppf(0.5 + NOMINAL / 2.0)
        out["coverage95"] = float(np.mean(np.abs(z) <= half))
        out["nlpd"] = float(np.mean(np.concatenate(nlpd_terms)))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--adam-iters", type=int, default=15000)
    ap.add_argument("--lbfgs-iters", type=int, default=400)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--ensemble", type=int, default=4,
                    help="ensemble members for UQ (>=1; 1 disables UQ)")
    ap.add_argument("--out", default=os.path.join(_ROOT, "results", "comparison", "pinn.json"))
    args = ap.parse_args()

    torch_threads = None
    try:
        import torch
        # Respect SLURM allocation / explicit cap; the login node reports 64 CPUs but
        # is cgroup-limited to 2, so blindly using os.cpu_count() thrashes. Prefer
        # $SLURM_CPUS_ON_NODE, then $PINN_THREADS, else a safe small default.
        n_thr = os.environ.get("SLURM_CPUS_ON_NODE") or os.environ.get("PINN_THREADS")
        n_thr = int(n_thr) if n_thr else 2
        torch.set_num_threads(max(1, n_thr))
        torch_threads = torch.get_num_threads()
    except Exception:
        pass

    prob = Heat1DProblem(kappa_true=KAPPA_TRUE, ic_coeffs=IC_COEFFS, T=T)
    samp = reproduce_online_clean(prob)
    sx, st, sy = samp["sx"], samp["st"], samp["sy"]
    print(f"[data] online sensors: {sx.size} obs "
          f"(x in {sorted(set(np.round(sx,3)))}, t in {sorted(set(np.round(st,3)))})",
          flush=True)
    # sanity: noisy data should be near clean truth (noise=0.01)
    print(f"[data] rms(noisy-clean) = {np.sqrt(np.mean((sy-samp['clean'])**2)):.4f} "
          f"(expected ~{NOISE})", flush=True)

    cfg = PINNConfig(width=args.width, depth=args.depth,
                     adam_iters=args.adam_iters, lbfgs_iters=args.lbfgs_iters,
                     kappa_init=0.05, print_every=max(args.adam_iters // 6, 1),
                     device="cpu")

    t0 = time.time()
    if args.ensemble >= 2:
        ens = PINNEnsemble(IC_COEFFS, T, cfg, n_members=args.ensemble, base_seed=SEED)
        ens.fit(sx, st, sy, verbose=True)
        kappa_hats = ens.kappa_hats()
        kappa_hat = float(np.mean(kappa_hats))
        predict_fn = lambda x, t: ens.predict(x, t, noise=NOISE)
        with_uq = True
    else:
        pinn = InversePINN(IC_COEFFS, T, cfg, seed=SEED)
        pinn.fit(sx, st, sy, verbose=True)
        kappa_hats = [pinn.kappa_value()]
        kappa_hat = pinn.kappa_value()
        predict_fn = lambda x, t: pinn.predict(x, t)
        with_uq = False
    runtime = time.time() - t0

    m = metrics_on_grid(predict_fn, prob, with_uq=with_uq)

    result = dict(
        method="inverse_pinn",
        protocol="E1_heat1d_phase6",
        seed=SEED,
        kappa_true=KAPPA_TRUE,
        kappa_hat=kappa_hat,
        kappa_hat_members=kappa_hats,
        kappa_abs_err=float(abs(kappa_hat - KAPPA_TRUE)),
        L2=m["L2"],
        Linf=m["Linf"],
        per_time=m["per_time"],
        runtime_s=float(runtime),
        n_obs=int(sx.size),
        config=dict(width=args.width, depth=args.depth,
                    adam_iters=args.adam_iters, lbfgs_iters=args.lbfgs_iters,
                    ensemble=args.ensemble, w_pde=cfg.w_pde, w_ic=cfg.w_ic,
                    w_data=cfg.w_data, torch_threads=torch_threads),
        uq_kind=("deep_ensemble_approx" if with_uq else "none_pointwise"),
    )
    if with_uq:
        result["coverage95"] = m["coverage95"]
        result["nlpd"] = m["nlpd"]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print("=" * 70)
    print("PINN BASELINE (honest)")
    print(f"  kappa_true   = {KAPPA_TRUE}")
    print(f"  kappa_hat    = {kappa_hat:.5f}  (|err|={result['kappa_abs_err']:.5f})")
    print(f"  members      = {[round(k,5) for k in kappa_hats]}")
    print(f"  L2  (grid)   = {m['L2']:.5f}")
    print(f"  Linf(grid)   = {m['Linf']:.5f}")
    if with_uq:
        print(f"  coverage95   = {m['coverage95']:.3f}   NLPD = {m['nlpd']:.4f}")
    print(f"  runtime_s    = {runtime:.1f}")
    print(f"  -> {args.out}")
    print("=" * 70)
    return result


if __name__ == "__main__":
    main()
