#!/usr/bin/env python
"""Smoke test for the 2D chip engine: closed-form reconstruction + source-intensity recovery."""
from __future__ import annotations
import os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rfmdt.features.pde_exact_2d import Heat2DExactFeatures
from rfmdt.engine_nd import RecursiveTwinND, EngineConfigND
from rfmdt.pdes.heat2d import Heat2DProblem, make_blocks_nd


def main():
    rng = np.random.default_rng(0)
    K = 8
    sources = [dict(x=0.3, y=0.3, width=0.08, intensity=4.0),
               dict(x=0.7, y=0.6, width=0.08, intensity=3.0)]
    prob = Heat2DProblem(kappa_true=0.05, sources=sources, K_truth=16)

    # engine knows source LOCATIONS (width) but not intensities (h=1 unit response)
    eng_sources = [dict(x=s["x"], y=s["y"], width=s["width"], h=1.0) for s in sources]
    ff = lambda t0, kappa: Heat2DExactFeatures(K=K, kappa=kappa, t0=t0, sources=eng_sources)
    M = K * K + len(eng_sources)

    # dense commissioning sensors: 6x6 grid x several times
    g = np.linspace(0.1, 0.9, 6)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    sensor_P = np.column_stack([GX.ravel(), GY.ravel()])
    times = np.linspace(0.05, 0.5, 8)
    samp = prob.sample(sensor_P, times, noise=1e-3, rng=rng)
    edges = np.linspace(0, 0.5, 6)
    blocks = make_blocks_nd(edges, samp, sigma_override=1e-3)

    # interface grid 17x17 to resolve K=8 modes per dim
    gi = np.linspace(0, 1, 19)[1:-1]
    IX, IY = np.meshgrid(gi, gi, indexing="ij")
    iface = np.column_stack([IX.ravel(), IY.ravel()])

    cfg = EngineConfigND(M=M, interface_points=iface, lam=1e-8, sigma_Q=5e-3, gate=None)
    twin = RecursiveTwinND(ff, cfg)
    run = twin.run(prob.ic_spec(11, 1e-3), blocks, kappa=0.05)

    # reconstruct field on a grid at t=0.5
    gq = np.linspace(0.05, 0.95, 30)
    QX, QY = np.meshgrid(gq, gq, indexing="ij")
    Pq = np.column_stack([QX.ravel(), QY.ravel()])
    mean, std = twin.predict(run, Pq, np.full(Pq.shape[0], 0.5))
    truth = prob.field(Pq, 0.5)
    l2 = np.sqrt(np.mean((mean - truth) ** 2))
    linf = np.max(np.abs(mean - truth))
    rel = l2 / np.sqrt(np.mean(truth ** 2))

    # source intensity recovery from the last commissioning block
    q_mu, q_sd = twin.source_estimate(run.blocks[-1], n_modes=K * K)
    pd = all(np.all(np.linalg.eigvalsh(br.post.Sigma) > -1e-8) for br in run.blocks)

    print(f"2D smoke: L2={l2:.4e} Linf={linf:.4e} rel_L2={rel:.4f}  PD_all={pd}")
    print(f"  source intensities true={[s['intensity'] for s in sources]}")
    print(f"  source est mu={np.round(q_mu,3).tolist()} sd={np.round(q_sd,3).tolist()}")
    print(f"  mean std (uncertainty) ~ {np.mean(std):.4e}")
    ok = (rel < 0.05) and pd
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
