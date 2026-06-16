#!/usr/bin/env python
"""Honest hyperparameter diagnostic for the ordinary-RFM baseline.

Sweeps (M, lam, x_scale, w_data) and the kappa-scan behaviour to find a
*reasonable* configuration (the task forbids sandbagging the baseline). Prints
L2/Linf on the E1 query grid plus conditioning and the kappa the misfit-scan
selects, so we can pick a defensible default and understand failure modes.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "src"))
from rfmdt.pdes import Heat1DProblem
from rfmdt.baselines.ordinary_rfm import OrdinaryRFM, OrdinaryRFMConfig

SEED = 20260616
KAPPA_CAL = 0.0508
QX = np.linspace(0.02, 0.98, 97)
QT = [0.1, 0.25, 0.4, 0.5]


def e1_sample(prob, rng):
    comm_x = [0.125,0.25,0.375,0.5,0.625,0.75,0.875]; comm_t=[0.05,0.1,0.15,0.2,0.25,0.3]
    onl_x=[0.25,0.5,0.75]; onl_t=[round(0.05*k,10) for k in range(1,11)]
    _=prob.sample(comm_x,comm_t,0.01,rng); _=prob.sample(onl_x,comm_t,0.01,rng)
    return prob.sample(onl_x,onl_t,0.01,rng)


def evalf(fit, prob):
    errs=[]
    for t in QT:
        tq=np.full_like(QX,t); m=fit.predict(QX,tq); tr=prob.field(QX,tq); errs.append(m-tr)
    e=np.concatenate(errs); return float(np.sqrt(np.mean(e**2))), float(np.max(np.abs(e)))


def main():
    prob = Heat1DProblem(kappa_true=0.05, ic_coeffs={1:1.0,2:-0.5,3:0.4,4:0.2,5:0.15}, T=0.5)
    rng = np.random.default_rng(SEED)
    samp = e1_sample(prob, rng)
    sx,st,sy,ss = samp["sx"],samp["st"],samp["sy"],samp["ssigma"]

    print(f"{'M':>4} {'lam':>8} {'xs':>4} {'ts':>4} {'wpde':>5} {'wdat':>5} "
          f"{'L2':>10} {'Linf':>10} {'cond':>9} {'srmse':>9} {'k_scan':>7} {'L2@scan':>9}")
    configs = []
    for M in [120, 200, 300]:
        for lam in [1e-6, 1e-4, 1e-2]:
            for xs, ts in [(6.0,3.0), (4.0,2.0), (8.0,4.0)]:
                for wpde, wdat in [(1.0,1.0), (5.0,1.0), (1.0,3.0)]:
                    configs.append((M,lam,xs,ts,wpde,wdat))
    for (M,lam,xs,ts,wpde,wdat) in configs:
        cfg = OrdinaryRFMConfig(M=M, x_scale=xs, t_scale=ts, lam=lam,
                                w_pde=wpde, w_data=wdat,
                                n_coll_x=60, n_coll_t=40, n_bc_t=40, n_ic_x=60, seed=SEED)
        solver = OrdinaryRFM(prob, cfg)
        fit = solver.fit_kappa(KAPPA_CAL, sx, st, sy, ss)
        l2, linf = evalf(fit, prob)
        khat, kg, km = solver.estimate_kappa(sx, st, sy, ss, (0.005,0.2), 41)
        fit_s = solver.fit_kappa(khat, sx, st, sy, ss)
        l2s, _ = evalf(fit_s, prob)
        print(f"{M:>4} {lam:>8.0e} {xs:>4.1f} {ts:>4.1f} {wpde:>5.1f} {wdat:>5.1f} "
              f"{l2:>10.3e} {linf:>10.3e} {fit.cond:>9.2e} {fit.sensor_rmse:>9.3e} "
              f"{khat:>7.4f} {l2s:>9.3e}")


if __name__ == "__main__":
    main()
