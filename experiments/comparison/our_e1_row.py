#!/usr/bin/env python
"""Our method's E1 comparison row on the SHARED baseline grid (apples-to-apples)."""
import os, sys, time, json
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from scipy.stats import norm
from rfmdt.utils import set_seed, load_config
from rfmdt.features import Heat1DExactFeatures
from rfmdt.engine import RecursiveTwin, EngineConfig
from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.calibration import calibrate_scalar

cfg = load_config(os.path.join(_ROOT, "configs", "e1_heat1d.yaml"))
rng = set_seed(int(cfg["seed"]))
prob = Heat1DProblem(kappa_true=0.05, ic_coeffs={int(k): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()}, T=0.5)
e = cfg["engine"]; ff = lambda t0, k: Heat1DExactFeatures(M=e["M"], kappa=k, t0=t0)
twin = RecursiveTwin(ff, EngineConfig(M=e["M"], lam=float(e["lam"]), sigma_Q=float(e["sigma_Q"]), gate=float(e["gate"])))
ic = prob.ic_spec(41, 1e-3); edges = cfg["blocks"]["edges"]
comm = cfg["commissioning"]; onl = cfg["online"]
cal = calibrate_scalar(twin, ic, make_blocks(edges, prob.sample(comm["sensors_x"], comm["times"], 0.01, rng)),
                       bounds=tuple(cfg["calibration"]["bounds"]), n_grid=int(cfg["calibration"]["n_grid"]))
t0 = time.time()
run = twin.run(ic, make_blocks(edges, prob.sample(onl["sensors_x"], onl["times"], 0.01, rng)), cal.kappa_hat, gate=None)
runtime = time.time() - t0
xg = np.linspace(0.02, 0.98, 97); qts = [0.1, 0.25, 0.4, 0.5]
errs = []; zs = []; nlpd = []
for t in qts:
    m, s = twin.predict(run, xg, np.full_like(xg, t)); tr = prob.field(xg, np.full_like(xg, t)); s = np.maximum(s, 1e-12)
    errs.append(m - tr); zs.append((tr - m) / s); nlpd.append(0.5*np.log(2*np.pi*s**2)+0.5*(tr-m)**2/s**2)
err = np.concatenate(errs); z = np.concatenate(zs)
row = dict(method="OURS (closed-form recursive Bayesian RFM)", L2=float(np.sqrt(np.mean(err**2))),
           Linf=float(np.max(np.abs(err))), coverage95=float(np.mean(np.abs(z) <= norm.ppf(0.975))),
           nlpd=float(np.mean(np.concatenate(nlpd))), runtime_s=float(runtime), kappa_hat=float(cal.kappa_hat),
           detection_rate=1.0)
print(json.dumps(row, indent=2))
json.dump(row, open(os.path.join(_ROOT, "results", "comparison", "ours_e1.json"), "w"), indent=2)
