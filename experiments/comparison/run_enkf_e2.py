#!/usr/bin/env python
"""Strong EnKF baseline on the E2 2D chip thermal twin.

The baseline is intentionally strong rather than sandbagged: it uses the same sine
spectral heat model and known source locations as the truth, fixes kappa to its
true value (oracle-kappa), and recursively estimates the spectral field
coefficients plus the two source intensities with a stochastic EnKF. This tests
whether the proposed closed-form posterior is competitive with a standard
sequential Monte-Carlo assimilation route on the flagship task.
"""
from __future__ import annotations

import json
import os
import site
import sys
import time

import numpy as np
from scipy.stats import norm

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

from rfmdt.pdes.heat2d import Heat2DProblem, project_gaussians  # noqa: E402
from rfmdt.utils import load_config, set_seed  # noqa: E402


def parse_problem(cfg):
    ic = {tuple(int(i) for i in k.split(",")): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()}
    return Heat2DProblem(
        kappa_true=float(cfg["problem"]["kappa_true"]),
        ic_coeffs=ic,
        sources=[dict(s) for s in cfg["problem"]["sources"]],
        T=float(cfg["problem"]["T"]),
        K_truth=int(cfg["problem"]["K_truth"]),
    )


def sine_basis(P, K):
    P = np.atleast_2d(np.asarray(P, float))
    sx = np.sin(np.outer(P[:, 0], np.arange(1, K + 1) * np.pi))
    sy = np.sin(np.outer(P[:, 1], np.arange(1, K + 1) * np.pi))
    return (sx[:, :, None] * sy[:, None, :]).reshape(P.shape[0], K * K)


def initial_coefficients(prob, K):
    b = np.zeros(K * K)
    for (k, l), amp in prob.ic_coeffs.items():
        if k <= K and l <= K:
            b[(k - 1) * K + (l - 1)] = amp
    return b


def group_by_time(sample):
    out = {}
    for t in sorted(np.unique(sample["st"])):
        mask = np.isclose(sample["st"], t)
        out[float(t)] = {
            "P": sample["P"][mask],
            "y": sample["sy"][mask],
            "sigma": sample["ssigma"][mask],
        }
    return out


def forecast(A, Q, dt, lam, G, kappa, q_rw, rng):
    if dt <= 0:
        return A, Q
    decay = np.exp(-kappa * lam * dt)
    D = (1.0 - decay) / (kappa * lam)
    forcing = G.T @ Q
    A = decay[:, None] * A + D[:, None] * forcing
    if q_rw > 0:
        Q = Q + q_rw * np.sqrt(dt) * rng.standard_normal(Q.shape)
    return A, Q


def enkf_update(A, Q, Pobs, y, sigma, K, rng):
    N = A.shape[1]
    H = sine_basis(Pobs, K)
    Y = H @ A
    y_mean = Y.mean(axis=1)
    Ya = Y - y_mean[:, None]
    Xa = np.vstack([A - A.mean(axis=1, keepdims=True), Q - Q.mean(axis=1, keepdims=True)])
    Pxy = Xa @ Ya.T / (N - 1)
    Pyy = Ya @ Ya.T / (N - 1) + np.diag(sigma**2)
    gain = Pxy @ np.linalg.inv(Pyy)
    perturbed = y[:, None] + sigma[:, None] * rng.standard_normal((y.size, N))
    X = np.vstack([A, Q]) + gain @ (perturbed - Y)
    return X[: A.shape[0]], X[A.shape[0] :], (y - y_mean) / np.sqrt(np.maximum(np.diag(Pyy), 1e-30))


def evaluate_history(history, prob, K, query_times):
    Pq, _, _, _ = grid_points(30)
    Hq = sine_basis(Pq, K)
    z_all = []
    nlpd_terms = []
    rel_l2_T = None
    l2 = {}
    linf = {}
    coverage_hits = 0
    coverage_n = 0
    for t in query_times:
        A = history[float(t)]["A"]
        ens = Hq @ A
        mean = ens.mean(axis=1)
        var = ens.var(axis=1, ddof=1)
        truth = prob.field(Pq, float(t))
        err = mean - truth
        l2[str(t)] = float(np.sqrt(np.mean(err**2)))
        linf[str(t)] = float(np.max(np.abs(err)))
        if abs(float(t) - 0.5) < 1e-12:
            rel_l2_T = float(np.sqrt(np.mean(err**2)) / np.sqrt(np.mean(truth**2)))
        lo, hi = np.quantile(ens, [0.025, 0.975], axis=1)
        coverage_hits += int(np.sum((truth >= lo) & (truth <= hi)))
        coverage_n += truth.size
        var = np.maximum(var, 1e-12)
        z_all.append((truth - mean) / np.sqrt(var))
        nlpd_terms.append(0.5 * np.log(2 * np.pi * var) + 0.5 * (truth - mean) ** 2 / var)
    z = np.concatenate(z_all)
    return {
        "L2": l2,
        "Linf": linf,
        "rel_L2_T": rel_l2_T,
        "coverage95": float(coverage_hits / coverage_n),
        "nlpd": float(np.mean(np.concatenate(nlpd_terms))),
        "z_mean": float(np.mean(z)),
        "z_std": float(np.std(z)),
    }


def grid_points(n=30, lo=0.05, hi=0.95):
    g = np.linspace(lo, hi, n)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()]), gx, gy, g


def run_once(cfg):
    seed = int(cfg["seed"])
    rng_data = set_seed(seed)
    rng = set_seed(seed + 4242)
    prob = parse_problem(cfg)
    sensor_P = np.array(cfg["sensors"]["positions"], float)
    times = np.array(cfg["sensors"]["times"], float)
    noise = float(cfg["sensors"]["noise"])
    sample = prob.sample(sensor_P, times, noise, rng_data)
    by_time = group_by_time(sample)

    K = int(cfg["problem"]["K_truth"])
    N = 300
    q_rw = 0.04
    q_prior_mean = np.array([3.5, 2.5])
    q_prior_sd = np.array([1.0, 1.0])

    G, lam = project_gaussians(K, prob.sources)
    A0 = initial_coefficients(prob, K)
    A = A0[:, None] + 0.015 * rng.standard_normal((K * K, N))
    Q = q_prior_mean[:, None] + q_prior_sd[:, None] * rng.standard_normal((len(prob.sources), N))
    Q = np.clip(Q, 0.0, 8.0)

    history = {}
    innov = []
    t_prev = 0.0
    start = time.perf_counter()
    for t in sorted(by_time):
        A, Q = forecast(A, Q, float(t) - t_prev, lam, G, prob.kappa_true, q_rw, rng)
        rec = by_time[t]
        A, Q, z = enkf_update(A, Q, rec["P"], rec["y"], rec["sigma"], K, rng)
        Q = np.clip(Q, 0.0, 10.0)
        for zi in z:
            innov.append(float(zi))
        history[float(t)] = {"A": A.copy(), "Q": Q.copy()}
        t_prev = float(t)
    runtime = time.perf_counter() - start

    metrics = evaluate_history(history, prob, K, cfg["uq"]["query_times"])
    q_mean = Q.mean(axis=1)
    q_sd = Q.std(axis=1, ddof=1)
    metrics.update(
        {
            "runtime_s": float(runtime),
            "kappa_used": float(prob.kappa_true),
            "source_true": [float(s["intensity"]) for s in prob.sources],
            "source_est": q_mean.tolist(),
            "source_sd": q_sd.tolist(),
            "innovation_mean": float(np.mean(innov)),
            "innovation_std": float(np.std(innov)),
            "ensemble_size": N,
            "spectral_K": K,
            "state_dim": int(K * K + len(prob.sources)),
            "q_prior_mean": q_prior_mean.tolist(),
            "q_prior_sd": q_prior_sd.tolist(),
            "q_random_walk": q_rw,
        }
    )
    return metrics


def main():
    cfg = load_config(os.path.join(_ROOT, "configs", "e2_chip2d.yaml"))
    out = os.path.join(_ROOT, "results", "comparison")
    os.makedirs(out, exist_ok=True)
    metrics = run_once(cfg)
    payload = {
        "method": "oracle-kappa spectral EnKF for E2",
        "description": (
            "Strong sequential baseline: known source locations, kappa fixed at truth, "
            "stochastic EnKF over spectral heat coefficients plus source intensities."
        ),
        "metrics": metrics,
    }
    path = os.path.join(out, "enkf_e2.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("=" * 72)
    print("E2 ORACLE-KAPPA SPECTRAL ENKF")
    print(f"  rel_L2@T={metrics['rel_L2_T']:.4f}  coverage95={metrics['coverage95']:.3f}  NLPD={metrics['nlpd']:.3f}")
    print(f"  sources est={metrics['source_est']} sd={metrics['source_sd']} true={metrics['source_true']}")
    print(f"  innovation mean/std={metrics['innovation_mean']:+.3f}/{metrics['innovation_std']:.3f}")
    print(f"  runtime={metrics['runtime_s']:.3f}s  N={metrics['ensemble_size']} state_dim={metrics['state_dim']}")
    print(f"  -> {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
