#!/usr/bin/env python
"""E5: non-box L-shaped-domain heat assimilation with numerical eigenmodes.

This experiment addresses the key CMAME generality concern: the PDE-exact feature
route is not restricted to analytic sine/cosine bases on boxes. We assemble a
Dirichlet finite-difference Laplacian on an L-shaped domain, compute numerical
eigenmodes, and use those modes as a discrete operator-adapted feature basis.

The experiment is deliberately modest: one global block on a non-box domain, with
online rank-one sensor updates and profile-likelihood calibration of kappa.
"""
from __future__ import annotations

import argparse
import os
import site
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import norm

from rfmdt.assimilation import WLSAssembler, rank1_update
from rfmdt.utils import config_hash, load_config, set_seed, write_metrics
from rfmdt.figure_style import OKABE_ITO, add_colorbar, clean_axis, label_panels, save_figure


def build_lshape(n_side: int, cut: float):
    """Interior grid points in [0,1]^2 with the upper-right square removed."""
    g = np.linspace(0.0, 1.0, n_side + 2)[1:-1]
    pts = []
    ij_to_idx = {}
    for i, x in enumerate(g):
        for j, y in enumerate(g):
            if not (x > cut and y > cut):
                ij_to_idx[(i, j)] = len(pts)
                pts.append((x, y, i, j))
    P = np.array([(x, y) for x, y, _, _ in pts], dtype=float)
    return g, P, ij_to_idx, pts


def laplacian_dirichlet(n_side: int, cut: float):
    g, P, ij_to_idx, pts = build_lshape(n_side, cut)
    dx = 1.0 / (n_side + 1)
    rows, cols, data = [], [], []
    for row, (_, _, i, j) in enumerate(pts):
        rows.append(row)
        cols.append(row)
        data.append(4.0 / dx**2)
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nb = (i + di, j + dj)
            if nb in ij_to_idx:
                rows.append(row)
                cols.append(ij_to_idx[nb])
                data.append(-1.0 / dx**2)
            # missing neighbours are Dirichlet boundary values, contributing zero RHS.
    A = coo_matrix((data, (rows, cols)), shape=(len(pts), len(pts))).tocsr()
    return g, P, A


def truth_field(V_truth, lam_truth, coeffs, kappa, t):
    coeff = np.zeros(V_truth.shape[1])
    coeff[: len(coeffs)] = coeffs
    decay = np.exp(-kappa * lam_truth * t)
    return V_truth @ (coeff * decay)


def feature_matrix(V, lam, kappa, t, idx=None):
    Phi = V * np.exp(-kappa * lam * t)[None, :]
    if idx is not None:
        Phi = Phi[np.asarray(idx, dtype=int)]
    return Phi


def solve_and_score(V, lam, kappa, u0, ic_sigma, lam_ridge, sensor_idx, sensor_t, sensor_y, sensor_sigma):
    M = V.shape[1]
    asm = WLSAssembler(M)
    asm.add(V, u0, ic_sigma, tag="ic")
    asm.add_tikhonov(lam_ridge)
    post = asm.solve()
    loglik = 0.0
    innov = []
    for order_i in np.argsort(sensor_t):
        idx = int(sensor_idx[order_i])
        t = float(sensor_t[order_i])
        a = feature_matrix(V, lam, kappa, t, idx=[idx]).ravel()
        res = rank1_update(post, a, float(sensor_y[order_i]), float(sensor_sigma[order_i]), gate=None)
        loglik += res.log_pred
        innov.append({"idx": idx, "t": t, "z": res.z, "nu": res.nu, "s2": res.s2})
    return post, float(loglik), innov


def profile_calibrate(V, lam, u0, ic_sigma, lam_ridge, sensor_idx, sensor_t, sensor_y, sensor_sigma, bounds, n_grid):
    lo, hi = bounds

    def ll_at(kappa):
        _, ll, _ = solve_and_score(V, lam, float(kappa), u0, ic_sigma, lam_ridge, sensor_idx, sensor_t, sensor_y, sensor_sigma)
        return ll

    grid = np.linspace(lo, hi, n_grid)
    ll_grid = np.array([ll_at(k) for k in grid])
    j = int(np.argmax(ll_grid))
    a = grid[max(j - 1, 0)]
    b = grid[min(j + 1, len(grid) - 1)]
    opt = minimize_scalar(lambda k: -ll_at(k), bounds=(a, b), method="bounded", options={"xatol": 1e-6})
    k_hat = float(opt.x)
    ll_max = float(-opt.fun)
    fine = np.linspace(lo, hi, 501)
    ll_fine = np.array([ll_at(k) for k in fine])
    thr = ll_max - 1.9207
    above = ll_fine >= thr
    if np.any(above):
        inds = np.where(above)[0]
        ci = (float(fine[inds[0]]), float(fine[inds[-1]]))
    else:
        ci = (k_hat, k_hat)
    return {
        "kappa_hat": k_hat,
        "loglik_max": ll_max,
        "ci95": ci,
        "grid": grid,
        "ll_grid": ll_grid,
        "fine": fine,
        "ll_fine": ll_fine,
    }


def field_scores(post, V, lam, kappa, V_truth, lam_truth, coeffs, kappa_true, query_times, nominal):
    zs = []
    nlpd = []
    rel = {}
    last = None
    for t in query_times:
        Phi = feature_matrix(V, lam, kappa, float(t))
        mean, var = post.predict(Phi)
        truth = truth_field(V_truth, lam_truth, coeffs, kappa_true, float(t))
        var = np.maximum(var, 1e-12)
        z = (truth - mean) / np.sqrt(var)
        zs.append(z)
        nlpd.append(0.5 * np.log(2 * np.pi * var) + 0.5 * (truth - mean) ** 2 / var)
        rel[str(t)] = float(np.sqrt(np.mean((mean - truth) ** 2)) / np.sqrt(np.mean(truth**2)))
        last = (float(t), truth, mean, np.sqrt(var))
    z_all = np.concatenate(zs)
    return {
        "coverage95": float(np.mean(np.abs(z_all) <= norm.ppf(0.5 + nominal / 2.0))),
        "nlpd": float(np.mean(np.concatenate(nlpd))),
        "rel_L2": rel,
        "last": last,
    }


def mixture_field_scores(cal, V, lam, u0, ic_sigma, lam_ridge, sensor_idx, sensor_t, sensor_y, sensor_sigma,
                         V_truth, lam_truth, coeffs, kappa_true, query_times, nominal):
    fine = np.asarray(cal["fine"], dtype=float)
    ll = np.asarray(cal["ll_fine"], dtype=float)
    mask = ll > cal["loglik_max"] - 8.0
    step = max(1, int(np.sum(mask)) // 80)
    ks = fine[mask][::step]
    lls = ll[mask][::step]
    weights = np.exp(lls - np.max(lls))
    weights = weights / np.sum(weights)

    truth_all = np.concatenate([truth_field(V_truth, lam_truth, coeffs, kappa_true, float(t)) for t in query_times])
    means = []
    variances = []
    last_components = None
    for kappa in ks:
        post, _, _ = solve_and_score(V, lam, float(kappa), u0, ic_sigma, lam_ridge,
                                     sensor_idx, sensor_t, sensor_y, sensor_sigma)
        m_parts = []
        v_parts = []
        last = None
        for t in query_times:
            Phi = feature_matrix(V, lam, float(kappa), float(t))
            mean, var = post.predict(Phi)
            m_parts.append(mean)
            v_parts.append(var)
            last = (float(t), mean, var)
        means.append(np.concatenate(m_parts))
        variances.append(np.concatenate(v_parts))
        last_components = last

    means = np.asarray(means)
    variances = np.asarray(variances)
    mix_mean = np.sum(weights[:, None] * means, axis=0)
    mix_second = np.sum(weights[:, None] * (variances + means**2), axis=0)
    mix_var = np.maximum(mix_second - mix_mean**2, 1e-12)
    z = (truth_all - mix_mean) / np.sqrt(mix_var)
    rel = float(np.sqrt(np.mean((mix_mean - truth_all) ** 2)) / np.sqrt(np.mean(truth_all**2)))
    nlpd = float(np.mean(0.5 * np.log(2 * np.pi * mix_var) + 0.5 * (truth_all - mix_mean) ** 2 / mix_var))

    n_nodes = V.shape[0]
    t_last = float(query_times[-1])
    start = (len(query_times) - 1) * n_nodes
    stop = len(query_times) * n_nodes
    truth_last = truth_field(V_truth, lam_truth, coeffs, kappa_true, t_last)
    mean_last = mix_mean[start:stop]
    std_last = np.sqrt(mix_var[start:stop])
    return {
        "coverage95": float(np.mean(np.abs(z) <= norm.ppf(0.5 + nominal / 2.0))),
        "nlpd": nlpd,
        "rel_L2_pooled": rel,
        "rel_L2_final": float(np.sqrt(np.mean((mean_last - truth_last) ** 2)) / np.sqrt(np.mean(truth_last**2))),
        "n_kappa_support": int(ks.size),
        "kappa_support": [float(ks[0]), float(ks[-1])],
        "last": (t_last, truth_last, mean_last, std_last),
    }


def to_grid(values, P, g, cut):
    Z = np.full((g.size, g.size), np.nan)
    lookup = {round(float(v), 12): i for i, v in enumerate(g)}
    for val, (x, y) in zip(values, P):
        Z[lookup[round(float(x), 12)], lookup[round(float(y), 12)]] = val
    return Z


def fig_calibration(figdir, cal, kappa_true):
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot(cal["fine"], cal["ll_fine"], "-", lw=1.4, color=OKABE_ITO["blue"])
    ax.plot(cal["grid"], cal["ll_grid"], "o", ms=3, alpha=0.55, color=OKABE_ITO["blue"])
    ax.axvline(cal["kappa_hat"], color=OKABE_ITO["vermillion"], ls="--", label=fr"$\hat\alpha$={cal['kappa_hat']:.4f}")
    ax.axvline(kappa_true, color="k", ls=":", label=fr"$\alpha_{{\mathrm{{true}}}}$={kappa_true}")
    ax.axvspan(cal["ci95"][0], cal["ci95"][1], color=OKABE_ITO["vermillion"], alpha=0.15, label="95% CI")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("prequential log-likelihood")
    clean_axis(ax, grid=True)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, figdir, "F1_lshape_calibration.png")
    plt.close(fig)


def fig_field(figdir, g, P, truth, mean, std, sensor_P, t_final):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    for ax, values, title, cmap in [
        (axes[0], truth, "truth", "inferno"),
        (axes[1], mean, "posterior mean", "inferno"),
        (axes[2], std, "posterior std", "viridis"),
    ]:
        im = ax.imshow(to_grid(values, P, g, None).T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap)
        ax.scatter(sensor_P[:, 0], sensor_P[:, 1], s=9, c=OKABE_ITO["sky"], edgecolors="k", linewidths=0.25)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        add_colorbar(fig, im, ax, r"$u$" if title != "posterior std" else r"std$(u)$")
    label_panels(axes)
    fig.tight_layout()
    save_figure(fig, figdir, "F2_lshape_field.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    rng = set_seed(seed)

    out = os.path.join(_ROOT, cfg.get("output_dir", "results/e5_lshape_eigen"))
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    t0 = time.time()
    n_side = int(cfg["domain"]["n_side"])
    cut = float(cfg["domain"]["cut"])
    g, P, A = laplacian_dirichlet(n_side, cut)
    n_truth = int(cfg["problem"]["n_truth_modes"])
    M = int(cfg["engine"]["M"])
    n_eigs = max(n_truth, M)
    lam_all, V_all = eigsh(A, k=n_eigs, which="SM")
    order = np.argsort(lam_all)
    lam_all = lam_all[order]
    V_all = V_all[:, order]
    # Fix signs for reproducibility.
    for j in range(V_all.shape[1]):
        if V_all[np.argmax(np.abs(V_all[:, j])), j] < 0:
            V_all[:, j] *= -1.0
    V_truth, lam_truth = V_all[:, :n_truth], lam_all[:n_truth]
    V, lam = V_all[:, :M], lam_all[:M]

    kappa_true = float(cfg["problem"]["kappa_true"])
    coeffs = np.array(cfg["problem"]["truth_coeffs"], dtype=float)
    u0 = truth_field(V_truth, lam_truth, coeffs, kappa_true, 0.0)

    sensor_count = int(cfg["sensors"]["n_sensors"])
    sensor_idx = np.sort(rng.choice(P.shape[0], size=sensor_count, replace=False))
    times = np.array(cfg["sensors"]["times"], dtype=float)
    ss, tt = np.meshgrid(sensor_idx, times, indexing="ij")
    flat_idx = ss.ravel().astype(int)
    flat_t = tt.ravel().astype(float)
    clean = np.array([truth_field(V_truth, lam_truth, coeffs, kappa_true, t)[idx] for idx, t in zip(flat_idx, flat_t)])
    noise = float(cfg["sensors"]["noise"])
    y = clean + noise * rng.standard_normal(clean.shape)
    sigma = np.full_like(y, noise)

    cal = profile_calibrate(
        V,
        lam,
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        flat_idx,
        flat_t,
        y,
        sigma,
        tuple(cfg["calibration"]["bounds"]),
        int(cfg["calibration"]["n_grid"]),
    )
    post, loglik, innov = solve_and_score(
        V,
        lam,
        cal["kappa_hat"],
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        flat_idx,
        flat_t,
        y,
        sigma,
    )
    fixed_scores = field_scores(
        post,
        V,
        lam,
        cal["kappa_hat"],
        V_truth,
        lam_truth,
        coeffs,
        kappa_true,
        cfg["uq"]["query_times"],
        float(cfg["uq"]["coverage_nominal"]),
    )
    fixed_scores.pop("last", None)
    mixture_scores = mixture_field_scores(
        cal,
        V,
        lam,
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        flat_idx,
        flat_t,
        y,
        sigma,
        V_truth,
        lam_truth,
        coeffs,
        kappa_true,
        cfg["uq"]["query_times"],
        float(cfg["uq"]["coverage_nominal"]),
    )
    t_final, truth_final, mean_final, std_final = mixture_scores.pop("last")
    sensor_P = P[sensor_idx]
    fig_calibration(figdir, cal, kappa_true)
    fig_field(figdir, g, P, truth_final, mean_final, std_final, sensor_P, t_final)

    z = np.array([r["z"] for r in innov])
    metrics = {
        "name": cfg["name"],
        "domain": {
            "type": "L-shaped finite-difference Dirichlet domain",
            "n_side": n_side,
            "cut": cut,
            "n_nodes": int(P.shape[0]),
        },
        "operator_basis": {
            "M": M,
            "n_truth_modes": n_truth,
            "first_eigenvalues": lam[:8].tolist(),
            "condition_number": float(post.condition_number()),
        },
        "calibration": {
            "kappa_true": kappa_true,
            "kappa_hat": float(cal["kappa_hat"]),
            "ci95": [float(cal["ci95"][0]), float(cal["ci95"][1])],
            "truth_in_ci": bool(cal["ci95"][0] <= kappa_true <= cal["ci95"][1]),
            "loglik": float(loglik),
        },
        "field": {
            "fixed_kappa": {
                **fixed_scores,
                "rel_L2_final": fixed_scores["rel_L2"][str(t_final)],
            },
            "kappa_marginalized": mixture_scores,
        },
        "innovation": {
            "mean": float(np.mean(z)),
            "std": float(np.std(z)),
            "n": int(z.size),
        },
        "sensors": {
            "n_sensors": sensor_count,
            "n_observations": int(y.size),
            "noise": noise,
        },
        "runtime_s": float(time.time() - t0),
    }
    path = write_metrics(
        os.path.join(out, "metrics.json"),
        metrics,
        config=cfg,
        seed=seed,
        config_hash=config_hash(cfg),
    )
    print("=" * 72)
    print("E5 L-SHAPED NUMERICAL EIGENBASIS")
    print(f"  nodes={P.shape[0]}  M={M}  truth_modes={n_truth}")
    print(f"  kappa_hat={cal['kappa_hat']:.5f} CI95={tuple(round(v, 5) for v in cal['ci95'])} truth_in_CI={metrics['calibration']['truth_in_ci']}")
    print(f"  fixed: rel_L2_final={metrics['field']['fixed_kappa']['rel_L2_final']:.4e} coverage95={metrics['field']['fixed_kappa']['coverage95']:.3f} NLPD={metrics['field']['fixed_kappa']['nlpd']:.3f}")
    print(f"  kappa-marginalized: rel_L2_final={metrics['field']['kappa_marginalized']['rel_L2_final']:.4e} coverage95={metrics['field']['kappa_marginalized']['coverage95']:.3f} NLPD={metrics['field']['kappa_marginalized']['nlpd']:.3f}")
    print(f"  innovation mean/std={metrics['innovation']['mean']:+.3f}/{metrics['innovation']['std']:.3f} cond={metrics['operator_basis']['condition_number']:.3e}")
    print(f"  metrics -> {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
