#!/usr/bin/env python
"""Multi-seed robustness for E2 (repeated-run protocol): mean +/- std of headline metrics over seeds.

Re-runs the E2 calibrate/reconstruct/monitor HEADLINE tasks over N seeds with re-drawn sensor noise
and fault realisation: T2 kappa, T1 coverage/NLPD/rel_L2, T3 drift detection + gating ratio. Skips the
expensive H3 long-horizon (40 blocks) and the T5 Monte-Carlo, which are not part of the mean+/-std
table. Writes results/e2_chip2d/multiseed.json.

Run: NSEED=10 python experiments/e2_chip2d/multiseed_e2.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _HERE)  # for run_e2 helpers

from scipy.stats import norm
from rfmdt.utils import set_seed, load_config
from rfmdt.pdes.heat2d import make_blocks_nd
from rfmdt.calibration import calibrate_scalar
from rfmdt.monitoring import detection_metrics
from run_e2 import build_problem, build_twin, grid_points

cfg = load_config(os.path.join(_ROOT, "configs", "e2_chip2d.yaml"))
edges = cfg["blocks"]["edges"]
sensor_P = np.array(cfg["sensors"]["positions"], float)
times = np.array(cfg["sensors"]["times"], float)
noise = float(cfg["sensors"]["noise"])
qts = cfg["uq"]["query_times"]
hw = norm.ppf(0.5 + float(cfg["uq"]["coverage_nominal"]) / 2)
fcfg = cfg["fault"]; fidx = int(fcfg["index"]); fxy = sensor_P[fidx]
gate = float(cfg["engine"]["gate"])
N = int(os.environ.get("NSEED", "10")); base = int(cfg["seed"])

# Build prob / twin / ic / query grid ONCE (deterministic given cfg); only the noise draw varies per seed.
prob = build_problem(cfg)
twin, M, K = build_twin(cfg)
ic = prob.ic_spec(11, 1e-3)
Pq, GX, GY, gax = grid_points(30)
trT = prob.field(Pq, 0.5)  # truth at T=0.5 is seed-independent

acc = {k: [] for k in ["kappa_hat", "coverage95", "nlpd", "rel_L2_T",
                       "detection_rate", "false_alarm_rate", "gate_ratio", "truth_in_ci"]}
print(f"E2 multi-seed (N={N}, base seed {base}) ...")
for s in range(base, base + N):
    rng = set_seed(s)
    blocks_clean = make_blocks_nd(edges, prob.sample(sensor_P, times, noise, rng))
    cal = calibrate_scalar(twin, ic, blocks_clean,
                           bounds=tuple(cfg["calibration"]["bounds"]),
                           n_grid=int(cfg["calibration"]["n_grid"]))
    kh = cal.kappa_hat
    run_clean = twin.run(ic, blocks_clean, kh, gate=None)
    zs, nlpd = [], []
    for t in qts:
        m, sd = twin.predict(run_clean, Pq, np.full(Pq.shape[0], t))
        tr = prob.field(Pq, t); sd = np.maximum(sd, 1e-12)
        zs.append((tr - m) / sd)
        nlpd.append(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * (tr - m) ** 2 / sd ** 2)
    z = np.concatenate(zs)
    mT, _ = twin.predict(run_clean, Pq, np.full(Pq.shape[0], 0.5))
    relL2 = float(np.sqrt(np.mean((mT - trT) ** 2)) / np.sqrt(np.mean(trT ** 2)))
    # T3 drift detection + gating
    fault = [dict(x=float(fxy[0]), y=float(fxy[1]), t_start=float(fcfg["t_start"]), bias=float(fcfg["bias"]))]
    blk_f = make_blocks_nd(edges, prob.sample(sensor_P, times, noise, rng, faults=fault))
    run_ung = twin.run(ic, blk_f, kh, gate=None)
    run_gat = twin.run(ic, blk_f, kh, gate=gate)
    is_fault = lambda r: (abs(r["x"] - fxy[0]) < 1e-6 and abs(r["y"] - fxy[1]) < 1e-6 and r["t"] >= fcfg["t_start"] - 1e-12)
    det = detection_metrics(run_ung.innov, is_fault, thr=gate)
    eu = float(np.max(np.abs(twin.predict(run_ung, Pq, np.full(Pq.shape[0], 0.5))[0] - trT)))
    eg = float(np.max(np.abs(twin.predict(run_gat, Pq, np.full(Pq.shape[0], 0.5))[0] - trT)))
    acc["kappa_hat"].append(kh)
    acc["coverage95"].append(float(np.mean(np.abs(z) <= hw)))
    acc["nlpd"].append(float(np.mean(np.concatenate(nlpd))))
    acc["rel_L2_T"].append(relL2)
    acc["detection_rate"].append(det["detection_rate"])
    acc["false_alarm_rate"].append(det["false_alarm_rate"])
    acc["gate_ratio"].append(eu / eg if eg > 0 else float("nan"))
    acc["truth_in_ci"].append(float(cal.ci95[0] <= prob.kappa_true <= cal.ci95[1]))
    print(f"  seed {s}: kh={kh:.4f} cov={acc['coverage95'][-1]:.3f} nlpd={acc['nlpd'][-1]:.3f} "
          f"relL2={relL2:.4f} det={det['detection_rate']}")

summary = {k: dict(mean=float(np.nanmean(v)), std=float(np.nanstd(v)), n=len(v)) for k, v in acc.items()}
out = os.path.join(_ROOT, "results", "e2_chip2d", "multiseed.json")
json.dump(dict(n_seeds=N, base_seed=base, summary=summary, raw=acc), open(out, "w"), indent=2)
print(f"E2 multi-seed (N={N}):")
for k, v in summary.items():
    print(f"  {k:18s} {v['mean']:.4f} +/- {v['std']:.4f}")
print("->", out)
