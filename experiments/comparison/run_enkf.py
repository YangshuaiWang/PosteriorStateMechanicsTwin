#!/usr/bin/env python
"""HONEST EnKF baseline on the E1 1D-heat benchmark (HANDOFF Phase 6, fairness).

Apples-to-apples vs our recursive-functional digital twin:
  * SAME problem: Heat1DProblem(kappa_true=0.05, ic_coeffs={1:1,2:-.5,3:.4,4:.2,5:.15}, T=.5)
  * SAME seed / draw order: set_seed(20260616) then sample comm, sparse, clean, fault
    EXACTLY as experiments/e1_heat1d/run_e1.py, so the EnKF assimilates the identical
    online sensor stream our method used.
  * SAME query grid: x=linspace(0.02,0.98,97) at times [0.1,0.25,0.4,0.5].
  * SAME metrics: L2, Linf, 95% coverage, NLPD, runtime; plus kappa_hat (joint) and
    innovation-gating fault detection on the E1 fault.

Outputs results/comparison/enkf.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

# make the verified engine importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from rfmdt.utils import set_seed                       # noqa: E402
from rfmdt.pdes import Heat1DProblem, make_blocks      # noqa: E402  (make_blocks kept for parity)
from rfmdt.baselines.enkf import EnKF, EnKFConfig      # noqa: E402


# --------------------------------------------------------------------------- #
#  E1 configuration (mirrors configs/e1_heat1d.yaml + the fairness clause)    #
# --------------------------------------------------------------------------- #
SEED = 20260616
KAPPA_TRUE = 0.05
IC = {1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15}
T = 0.5

COMM_X = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
COMM_T = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
ONLINE_X = [0.25, 0.5, 0.75]
ONLINE_T = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
NOISE = 0.01
FAULT = dict(x=0.75, t_start=0.4, bias=0.3)
GATE = 3.0

QUERY_X = np.linspace(0.02, 0.98, 97)
QUERY_T = [0.1, 0.25, 0.4, 0.5]
NOMINAL = 0.95


def regenerate_streams():
    """Reproduce the EXACT rng draw order of run_e1.py to get identical streams."""
    prob = Heat1DProblem(kappa_true=KAPPA_TRUE, ic_coeffs=IC, T=T)
    rng = set_seed(SEED)
    # order matters: comm -> sparse -> clean -> fault (same as run_e1.py)
    samp_comm = prob.sample(COMM_X, COMM_T, NOISE, rng)                      # noqa: F841
    samp_sparse = prob.sample(ONLINE_X, COMM_T, NOISE, rng)                  # noqa: F841
    samp_clean = prob.sample(ONLINE_X, ONLINE_T, NOISE, rng)
    samp_fault = prob.sample(ONLINE_X, ONLINE_T, NOISE, rng, faults=[FAULT])
    return prob, samp_clean, samp_fault


def obs_by_time(samp):
    """Group a flat sensor sample into {t: dict(x, y, R)} keyed by observation time."""
    sx, st, sy, ss = samp["sx"], samp["st"], samp["sy"], samp["ssigma"]
    times = sorted(np.unique(st).tolist())
    table = {}
    for t in times:
        m = np.isclose(st, t)
        # keep deterministic sensor ordering by x
        order = np.argsort(sx[m])
        table[float(t)] = dict(x=sx[m][order], y=sy[m][order],
                               R=(ss[m][order] ** 2))
    return times, table


def gaussian_nlpd(truth, mean, var):
    var = np.maximum(var, 1e-12)
    return float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (truth - mean) ** 2 / var))


def run_field_uq(prob, samp_clean, cfg: EnKFConfig):
    """Assimilate the clean stream and evaluate field/UQ on the query grid.

    For each query time t we run the filter through all observations with st<=t,
    then forecast the post-analysis ensemble to t. Empirical quantiles -> coverage;
    Gaussian(mean,var) -> NLPD; ensemble mean -> L2/Linf vs the analytic field.
    """
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)
    times, table = obs_by_time(samp_clean)

    all_z, all_nlpd_terms = [], []
    l2_per_t, linf_per_t = [], []
    cover_hits, cover_n = 0, 0
    band_lo_q = (1 - NOMINAL) / 2.0
    band_hi_q = 1 - band_lo_q
    kappa_hat = None
    field_snapshots = {}

    for tq in QUERY_T:
        rng = set_seed(SEED + 777)  # independent ensemble noise, fixed for reproducibility
        filt = EnKF(cfg, ic.u0, ic.x, rng)
        obs_t = [t for t in times if t <= tq + 1e-12]
        filt.assimilate(np.array(obs_t), table, gate=None)
        ens = filt.predict_field(QUERY_X, float(tq))   # (nq, N)
        mean = ens.mean(axis=1)
        var = ens.var(axis=1, ddof=1)
        truth = prob.field(QUERY_X, np.full_like(QUERY_X, tq))

        err = mean - truth
        l2_per_t.append(float(np.sqrt(np.mean(err ** 2))))
        linf_per_t.append(float(np.max(np.abs(err))))

        # coverage from ensemble quantiles (honest, non-Gaussian band)
        lo = np.quantile(ens, band_lo_q, axis=1)
        hi = np.quantile(ens, band_hi_q, axis=1)
        inside = (truth >= lo) & (truth <= hi)
        cover_hits += int(np.sum(inside))
        cover_n += inside.size

        # z-scores (Gaussian) for reliability + NLPD
        std = np.sqrt(np.maximum(var, 1e-24))
        all_z.append((truth - mean) / std)
        all_nlpd_terms.append(0.5 * np.log(2 * np.pi * var)
                              + 0.5 * (truth - mean) ** 2 / np.maximum(var, 1e-24))

        field_snapshots[str(tq)] = dict(
            x=QUERY_X.tolist(), mean=mean.tolist(),
            lo=lo.tolist(), hi=hi.tolist(), truth=truth.tolist())
        if cfg.joint_kappa:
            kappa_hat = float(np.mean(filt.kappas))

    z = np.concatenate(all_z)
    nlpd = float(np.mean(np.concatenate(all_nlpd_terms)))
    # pooled L2 over the full (x,t) query set: RMS of per-time RMS == pooled RMS
    # because every query time has the same number of x-grid points.
    L2 = float(np.sqrt(np.mean(np.square(np.array(l2_per_t)))))
    Linf = float(np.max(linf_per_t))
    coverage = cover_hits / cover_n

    return dict(
        L2=L2, Linf=Linf, coverage=coverage, nlpd=nlpd,
        l2_per_t=l2_per_t, linf_per_t=linf_per_t,
        kappa_hat=kappa_hat, field_snapshots=field_snapshots,
        z_field=z.tolist())


def run_detection(prob, samp_fault, cfg: EnKFConfig):
    """Innovation-gating fault detection on the E1 fault stream.

    Runs one filter over the full fault stream with gating on. A datum is 'faulty'
    if it is at the fault sensor (x=0.75) and t >= t_start (0.4). We report
    detection rate / false-alarm rate at the gate threshold, mirroring our method.
    """
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)
    times, table = obs_by_time(samp_fault)
    rng = set_seed(SEED + 999)
    filt = EnKF(cfg, ic.u0, ic.x, rng)
    filt.assimilate(np.array(times), table, gate=GATE)

    fx, ft = FAULT["x"], FAULT["t_start"]
    def is_fault(r):
        return (abs(r["x"] - fx) < 1e-9) and (r["t"] >= ft - 1e-12)

    TP = FP = TN = FN = 0
    z_at_fault = []
    for r in filt.run.innov:
        flagged = abs(r["z"]) > GATE
        faulty = is_fault(r)
        if faulty:
            z_at_fault.append(abs(r["z"]))
            if flagged:
                TP += 1
            else:
                FN += 1
        else:
            if flagged:
                FP += 1
            else:
                TN += 1
    n_pos = TP + FN
    n_neg = FP + TN
    return dict(
        TP=TP, FP=FP, TN=TN, FN=FN,
        detection_rate=(TP / n_pos) if n_pos else None,
        false_alarm_rate=(FP / n_neg) if n_neg else None,
        thr=GATE,
        max_z_at_fault=(float(np.max(z_at_fault)) if z_at_fault else None),
        n=len(filt.run.innov),
        innov=[dict(t=r["t"], x=r["x"], z=r["z"]) for r in filt.run.innov],
    )


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                           "results", "comparison")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    prob, samp_clean, samp_fault = regenerate_streams()

    cfg = EnKFConfig(
        nx=99, N=100, scheme="be", n_sub=4,
        joint_kappa=True, kappa0_mean=0.05, kappa0_std=0.02,
        ic_std=0.05, model_q=0.0, inflation=1.02,
        kappa_min=0.005, kappa_max=0.2,
        localize=False,
    )

    t0 = time.perf_counter()
    uq = run_field_uq(prob, samp_clean, cfg)
    det = run_detection(prob, samp_fault, cfg)
    runtime = time.perf_counter() - t0

    # quick sensitivity: how field-only (fixed kappa=true) compares (no parameter UQ)
    cfg_fixed = EnKFConfig(**{**cfg.__dict__, "joint_kappa": False, "kappa0_mean": KAPPA_TRUE})
    t1 = time.perf_counter()
    uq_fixed = run_field_uq(prob, samp_clean, cfg_fixed)
    runtime_fixed = time.perf_counter() - t1

    result = dict(
        method="EnKF (stochastic, FD method-of-lines, joint kappa)",
        config=dict(
            nx=cfg.nx, N=cfg.N, scheme=cfg.scheme, n_sub=cfg.n_sub,
            joint_kappa=cfg.joint_kappa, inflation=cfg.inflation,
            ic_std=cfg.ic_std, kappa0_std=cfg.kappa0_std,
            localize=cfg.localize,
            seed=SEED,
        ),
        metrics=dict(
            L2=uq["L2"], Linf=uq["Linf"],
            coverage95=uq["coverage"], nlpd=uq["nlpd"],
            kappa_hat=uq["kappa_hat"], kappa_true=KAPPA_TRUE,
            runtime_s=runtime,
            detection_rate=det["detection_rate"],
            false_alarm_rate=det["false_alarm_rate"],
            max_z_at_fault=det["max_z_at_fault"],
            l2_per_t=uq["l2_per_t"], linf_per_t=uq["linf_per_t"],
            query_times=QUERY_T,
        ),
        field_only_fixed_kappa=dict(
            L2=uq_fixed["L2"], Linf=uq_fixed["Linf"],
            coverage95=uq_fixed["coverage"], nlpd=uq_fixed["nlpd"],
            runtime_s=runtime_fixed,
        ),
        detection=det,
        field_snapshots=uq["field_snapshots"],
        z_field=uq["z_field"],
        cost_note=(
            "EnKF cost ~ O(N * FD_solve) per assimilation step + O(N*nx) per update; "
            "with N=%d members and nx=%d FD nodes it is a Monte-Carlo estimate of the "
            "same posterior our method computes in closed form at O(M^2), M~12. The "
            "ensemble must be re-forecast (here re-run from t0 for each query time) and "
            "needs N>>1 for stable quantiles, so wall-clock and memory are far larger."
            % (cfg.N, cfg.nx)
        ),
    )

    path = os.path.join(out_dir, "enkf.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)

    print("=" * 70)
    print("ENKF BASELINE (honest) on E1")
    print(f"  ensemble N={cfg.N}, FD nx={cfg.nx}, scheme={cfg.scheme}, joint_kappa={cfg.joint_kappa}")
    print(f"  L2={uq['L2']:.5f}  Linf={uq['Linf']:.5f}")
    print(f"  coverage95={uq['coverage']:.3f} (nominal 0.95)  NLPD={uq['nlpd']:.4f}")
    print(f"  kappa_hat={uq['kappa_hat']}  (true {KAPPA_TRUE})")
    print(f"  detection_rate={det['detection_rate']}  FAR={det['false_alarm_rate']}"
          f"  max|z|@fault={det['max_z_at_fault']}")
    print(f"  runtime={runtime:.2f}s (joint)  {runtime_fixed:.2f}s (fixed-kappa)")
    print(f"  field-only fixed-kappa: L2={uq_fixed['L2']:.5f} cover={uq_fixed['coverage']:.3f}"
          f" NLPD={uq_fixed['nlpd']:.4f}")
    print(f"  -> {path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
