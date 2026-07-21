#!/usr/bin/env python
"""Multi-seed robustness for E1 (repeated-run protocol): mean +/- std of headline metrics over seeds.

Re-runs the E1 calibrate/assimilate/monitor pipeline over N seeds (re-drawing sensor noise and the
fault realisation) and reports mean +/- std for kappa_hat, 95% coverage, NLPD, detection rate, and the
gated/ungated field-error ratio. Writes results/e1_heat1d/multiseed.json.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from scipy.stats import norm
from rfmdt.utils import set_seed, load_config
from rfmdt.features import Heat1DExactFeatures
from rfmdt.engine import RecursiveTwin, EngineConfig
from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.calibration import calibrate_scalar
from rfmdt.monitoring import detection_metrics

cfg = load_config(os.path.join(_ROOT, "configs", "e1_heat1d.yaml"))
e = cfg["engine"]; edges = cfg["blocks"]["edges"]; comm = cfg["commissioning"]; onl = cfg["online"]
fcfg = cfg["fault"]; fx, ft = float(fcfg["x"]), float(fcfg["t_start"])
prob = Heat1DProblem(kappa_true=0.05, ic_coeffs={int(k): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()}, T=0.5)
ff = lambda t0, k: Heat1DExactFeatures(M=e["M"], kappa=k, t0=t0)
twin = RecursiveTwin(ff, EngineConfig(M=e["M"], lam=float(e["lam"]), sigma_Q=float(e["sigma_Q"]), gate=float(e["gate"])))
ic = prob.ic_spec(41, 1e-3); xg = np.linspace(0.02, 0.98, 97); qts = cfg["uq"]["query_times"]
N = int(os.environ.get("NSEED", "10")); base = int(cfg["seed"])
acc = {k: [] for k in ["kappa_hat", "coverage95", "nlpd", "detection_rate", "false_alarm_rate", "gate_ratio", "truth_in_ci"]}
for s in range(base, base + N):
    rng = set_seed(s)
    cal = calibrate_scalar(twin, ic, make_blocks(edges, prob.sample(comm["sensors_x"], comm["times"], 0.01, rng)),
                           bounds=tuple(cfg["calibration"]["bounds"]), n_grid=int(cfg["calibration"]["n_grid"]))
    kh = cal.kappa_hat
    run = twin.run(ic, make_blocks(edges, prob.sample(onl["sensors_x"], onl["times"], 0.01, rng)), kh, gate=None)
    zs, nlpd = [], []
    for t in qts:
        m, sd = twin.predict(run, xg, np.full_like(xg, t)); tr = prob.field(xg, np.full_like(xg, t)); sd = np.maximum(sd, 1e-12)
        zs.append((tr - m) / sd); nlpd.append(0.5*np.log(2*np.pi*sd**2)+0.5*(tr-m)**2/sd**2)
    z = np.concatenate(zs)
    fault = [dict(x=fx, t_start=ft, bias=float(fcfg["bias"]))]
    sf = prob.sample(onl["sensors_x"], onl["times"], 0.01, rng, faults=fault)
    run_u = twin.run(ic, make_blocks(edges, sf), kh, gate=None)
    run_g = twin.run(ic, make_blocks(edges, sf), kh, gate=float(e["gate"]))
    eu = float(np.max(np.abs(twin.predict(run_u, xg, np.full_like(xg, 0.5))[0] - prob.field(xg, np.full_like(xg, 0.5)))))
    eg = float(np.max(np.abs(twin.predict(run_g, xg, np.full_like(xg, 0.5))[0] - prob.field(xg, np.full_like(xg, 0.5)))))
    det = detection_metrics(run_u.innov, lambda r: abs(r["x"]-fx) < 1e-9 and r["t"] >= ft - 1e-12, thr=float(e["gate"]))
    acc["kappa_hat"].append(kh); acc["coverage95"].append(float(np.mean(np.abs(z) <= norm.ppf(0.975))))
    acc["nlpd"].append(float(np.mean(np.concatenate(nlpd)))); acc["detection_rate"].append(det["detection_rate"])
    acc["false_alarm_rate"].append(det["false_alarm_rate"]); acc["gate_ratio"].append(eu/eg if eg > 0 else float("nan"))
    acc["truth_in_ci"].append(float(cal.ci95[0] <= 0.05 <= cal.ci95[1]))
summary = {k: dict(mean=float(np.nanmean(v)), std=float(np.nanstd(v)), n=len(v)) for k, v in acc.items()}
out = os.path.join(_ROOT, "results", "e1_heat1d", "multiseed.json")
json.dump(dict(n_seeds=N, base_seed=base, summary=summary, raw=acc), open(out, "w"), indent=2)
print(f"E1 multi-seed (N={N}):")
for k, v in summary.items():
    print(f"  {k:18s} {v['mean']:.4f} +/- {v['std']:.4f}")
print("->", out)
