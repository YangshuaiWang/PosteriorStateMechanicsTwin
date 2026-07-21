#!/usr/bin/env python
"""E9: weakly nonlinear FEM-modal mechanics benchmark.

The spatial basis is the same plane-stress cantilever FEM modal basis used in
E6, but the modal coordinates follow a damped cubic/coupled nonlinear
oscillator. The experiment evaluates the local Gauss--Newton/Laplace QR update
from Proposition 4 against a misspecified linear modal posterior.
"""
from __future__ import annotations

import argparse
import os
import site
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import norm

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT / "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rfmdt.features.fem_elasticity import build_cantilever_basis
from rfmdt.figure_style import OKABE_ITO, clean_axis, label_panels, save_figure
from rfmdt.utils import config_hash, load_config, set_seed, write_metrics


def pad(raw, n):
    out = np.zeros(n, dtype=float)
    raw = np.asarray(raw, dtype=float)
    out[: min(n, raw.size)] = raw[: min(n, raw.size)]
    return out


def make_sensor_nodes(nodes, rng, n_sensors):
    x = nodes[:, 0]
    y = nodes[:, 1]
    L = float(np.max(x))
    H = float(np.max(y))
    mask = (x > 0.25 * L) & ((np.isclose(y, H)) | (np.isclose(y, 0.0)) | (x > 0.78 * L))
    candidates = np.where(mask)[0]
    if candidates.size < n_sensors:
        candidates = np.where(x > 0.20 * L)[0]
    return np.sort(rng.choice(candidates, size=n_sensors, replace=False))


def nonlinear_q(times, c0, v0, eigvals, cfg):
    times = np.asarray(times, dtype=float)
    if times.size == 0:
        return np.empty((0, len(c0)))
    order = np.argsort(times)
    sorted_times = times[order]
    n = len(c0)
    omega = np.sqrt(float(cfg["material"]["young_true"]) * np.asarray(eigvals[:n], dtype=float))
    zeta = float(cfg["problem"]["damping_ratio"])
    cubic = pad(cfg["problem"]["cubic_stiffness"], n)
    coupling = float(cfg["problem"]["coupling_stiffness"])

    def rhs(_, state):
        q = state[:n]
        qd = state[n:]
        q2 = float(np.dot(q, q))
        force = -(omega**2) * q - 2.0 * zeta * omega * qd - cubic * q**3 - coupling * q * q2
        return np.concatenate([qd, force])

    y0 = np.concatenate([np.asarray(c0, dtype=float), np.asarray(v0, dtype=float)])
    if sorted_times[0] == 0.0:
        t_eval = sorted_times
        t_span = (0.0, float(sorted_times[-1]))
    else:
        t_eval = np.concatenate([[0.0], sorted_times])
        t_span = (0.0, float(sorted_times[-1]))
    sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval, method="DOP853", rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    q_sorted = sol.y[:n].T
    if sorted_times[0] != 0.0:
        q_sorted = q_sorted[1:]
    q = np.empty_like(q_sorted)
    q[order] = q_sorted
    return q


def nonlinear_observation(c0, v0, basis, rows, times, cfg):
    unique_t, inv = np.unique(np.asarray(times, dtype=float), return_inverse=True)
    q = nonlinear_q(unique_t, c0, v0, basis.eigvals, cfg)
    return np.sum(basis.modes[np.asarray(rows, dtype=int), : len(c0)] * q[inv], axis=1)


def nonlinear_field(c0, v0, basis, query_times, cfg):
    q = nonlinear_q(query_times, c0, v0, basis.eigvals, cfg)
    return np.vstack([basis.modes[:, : len(c0)] @ qt for qt in q])


def nonlinear_jacobian(c0, v0, basis, rows, times, cfg, step):
    base = nonlinear_observation(c0, v0, basis, rows, times, cfg)
    J = np.zeros((base.size, c0.size), dtype=float)
    for j in range(c0.size):
        h = max(float(step), abs(float(c0[j])) * 2.0e-3)
        cp = c0.copy()
        cm = c0.copy()
        cp[j] += h
        cm[j] -= h
        J[:, j] = (nonlinear_observation(cp, v0, basis, rows, times, cfg) -
                   nonlinear_observation(cm, v0, basis, rows, times, cfg)) / (2.0 * h)
    return base, J


def nonlinear_field_jacobian(c0, v0, basis, query_times, cfg, step):
    base = nonlinear_field(c0, v0, basis, query_times, cfg)
    J = np.zeros((base.size, c0.size), dtype=float)
    for j in range(c0.size):
        h = max(float(step), abs(float(c0[j])) * 2.0e-3)
        cp = c0.copy()
        cm = c0.copy()
        cp[j] += h
        cm[j] -= h
        fp = nonlinear_field(cp, v0, basis, query_times, cfg)
        fm = nonlinear_field(cm, v0, basis, query_times, cfg)
        J[:, j] = ((fp - fm) / (2.0 * h)).ravel()
    return base, J


def linear_design(basis, rows, times, damping_ratio, young=1.0):
    rows = np.asarray(rows, dtype=int)
    times = np.asarray(times, dtype=float)
    omega = np.sqrt(float(young) * basis.eigvals[: basis.n_modes])
    amp = np.exp(-float(damping_ratio) * omega[None, :] * times[:, None]) * np.cos(omega[None, :] * times[:, None])
    return basis.modes[rows, : basis.n_modes] * amp


def gaussian_solve(A, y, sigma, prior_sigma):
    Aw = A / float(sigma)
    yw = y / float(sigma)
    Ap = np.eye(A.shape[1]) / float(prior_sigma)
    yp = np.zeros(A.shape[1])
    X = np.vstack([Aw, Ap])
    z = np.concatenate([yw, yp])
    mu = np.linalg.lstsq(X, z, rcond=None)[0]
    precision = X.T @ X
    Sigma = np.linalg.inv(precision)
    return mu, Sigma


def gauss_newton_posterior(c_init, v0, basis, rows, times, y, sigma, cfg):
    c = np.asarray(c_init, dtype=float).copy()
    prior_sigma = float(cfg["inference"]["prior_sigma"])
    step = float(cfg["inference"]["finite_difference_step"])
    damping = float(cfg["inference"].get("damping", 1.0))
    history = []
    Sigma = np.eye(c.size) * prior_sigma**2
    for _ in range(int(cfg["inference"]["max_gn_iter"])):
        h, J = nonlinear_jacobian(c, v0, basis, rows, times, cfg, step)
        shifted = y - h + J @ c
        c_new, Sigma = gaussian_solve(J, shifted, sigma, prior_sigma)
        c = (1.0 - damping) * c + damping * c_new
        rmse = float(np.sqrt(np.mean((nonlinear_observation(c, v0, basis, rows, times, cfg) - y) ** 2)))
        history.append({"rmse": rmse, "step_norm": float(np.linalg.norm(c_new - c))})
    return c, Sigma, history


def field_metrics(mean, J, Sigma, truth, nominal):
    pred = mean.ravel()
    truth_flat = truth.ravel()
    var = np.maximum(np.sum((J @ Sigma) * J, axis=1), 1e-12)
    z = (truth_flat - pred) / np.sqrt(var)
    losses = 0.5 * np.log(2.0 * np.pi * var) + 0.5 * (truth_flat - pred) ** 2 / var
    return {
        "rel_L2": float(np.linalg.norm(pred - truth_flat) / np.linalg.norm(truth_flat)),
        "coverage95": float(np.mean(np.abs(z) <= norm.ppf(0.5 + float(nominal) / 2.0))),
        "nlpd": float(np.mean(losses)),
        "mean_abs_z": float(np.mean(np.abs(z))),
        "max_abs_z": float(np.max(np.abs(z))),
    }


def plot_results(figdir, basis, cfg, c_true, c_lin, c_gn, sensor_nodes):
    times = np.linspace(0.0, float(cfg["figures"]["trace_time_max"]), 180)
    v0 = pad(cfg["problem"]["modal_velocities"], len(c_true))
    true_field = nonlinear_field(c_true, v0, basis, times, cfg)
    gn_field = nonlinear_field(c_gn, v0, basis, times, cfg)
    A_tip = linear_design(basis, np.repeat([basis.free_rows_for_nodes([sensor_nodes[-1]], cfg["sensors"]["component"])[0]], times.size), times, cfg["problem"]["damping_ratio"])
    lin_tip = A_tip @ c_lin
    tip_row = basis.free_rows_for_nodes([sensor_nodes[-1]], cfg["sensors"]["component"])[0]
    true_tip = true_field[:, tip_row]
    gn_tip = gn_field[:, tip_row]
    query_times = np.asarray(cfg["uq"]["query_times"], dtype=float)
    truth_q = nonlinear_field(c_true, v0, basis, query_times, cfg)
    gn_q = nonlinear_field(c_gn, v0, basis, query_times, cfg)
    lin_q = np.vstack([linear_design(basis, np.arange(basis.n_free), np.full(basis.n_free, t), cfg["problem"]["damping_ratio"]) @ c_lin for t in query_times])
    rel_gn = np.linalg.norm(gn_q - truth_q, axis=1) / np.linalg.norm(truth_q, axis=1)
    rel_lin = np.linalg.norm(lin_q - truth_q, axis=1) / np.linalg.norm(truth_q, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(7.48, 2.7))
    axes[0].plot(times, true_tip, color="0.05", lw=1.2, label="nonlinear truth")
    axes[0].plot(times, gn_tip, color=OKABE_ITO["blue"], lw=1.1, label="local nonlinear posterior")
    axes[0].plot(times, lin_tip, color=OKABE_ITO["vermillion"], lw=1.0, ls="--", label="linear modal posterior")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("tip displacement")
    clean_axis(axes[0], grid=True)
    axes[0].legend()
    axes[1].plot(query_times, rel_lin, "o--", color=OKABE_ITO["vermillion"], label="linear")
    axes[1].plot(query_times, rel_gn, "o-", color=OKABE_ITO["blue"], label="local nonlinear")
    axes[1].set_xlabel("query time")
    axes[1].set_ylabel("relative field $L_2$")
    clean_axis(axes[1], grid=True)
    axes[1].legend()
    label_panels(axes)
    fig.tight_layout(w_pad=0.55)
    paths = save_figure(fig, figdir, "F1_nonlinear_modal.png")
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(_ROOT / "configs" / "e9_nonlinear_modal.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = set_seed(int(cfg["seed"]))
    out = _ROOT / cfg["output_dir"]
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    n_modes = int(cfg["problem"]["modes"])
    basis_full = build_cantilever_basis(
        int(cfg["mesh"]["nx"]), int(cfg["mesh"]["ny"]), float(cfg["mesh"]["length"]), float(cfg["mesh"]["height"]),
        float(cfg["material"]["nu"]), n_modes, float(cfg["material"].get("thickness", 1.0)), float(cfg["material"].get("density", 1.0))
    )
    # Keep only the requested modal coordinates but preserve the full field rows.
    basis = basis_full
    c_true = pad(cfg["problem"]["modal_coeffs"], n_modes)
    v0 = pad(cfg["problem"]["modal_velocities"], n_modes)
    sensor_nodes = make_sensor_nodes(basis.nodes, rng, int(cfg["sensors"]["n_sensors"]))
    sensor_rows = basis.free_rows_for_nodes(sensor_nodes, cfg["sensors"]["component"])
    idx, tt = np.meshgrid(sensor_rows, np.asarray(cfg["sensors"]["commissioning_times"], dtype=float), indexing="ij")
    rows = idx.ravel().astype(int)
    times = tt.ravel().astype(float)
    clean = nonlinear_observation(c_true, v0, basis, rows, times, cfg)
    noise = float(cfg["sensors"]["noise"])
    y = clean + noise * rng.standard_normal(clean.shape)

    A_lin = linear_design(basis, rows, times, cfg["problem"]["damping_ratio"])
    c_lin, S_lin = gaussian_solve(A_lin, y, noise, float(cfg["inference"]["prior_sigma"]))
    c_gn, S_gn, gn_history = gauss_newton_posterior(c_lin, v0, basis, rows, times, y, noise, cfg)

    query_times = np.asarray(cfg["uq"]["query_times"], dtype=float)
    truth = nonlinear_field(c_true, v0, basis, query_times, cfg)
    lin_mean = np.vstack([
        linear_design(basis, np.arange(basis.n_free), np.full(basis.n_free, t), cfg["problem"]["damping_ratio"]) @ c_lin
        for t in query_times
    ])
    lin_J = np.vstack([
        linear_design(basis, np.arange(basis.n_free), np.full(basis.n_free, t), cfg["problem"]["damping_ratio"])
        for t in query_times
    ])
    gn_mean, gn_J = nonlinear_field_jacobian(
        c_gn, v0, basis, query_times, cfg, float(cfg["inference"]["finite_difference_step"])
    )
    lin_scores = field_metrics(lin_mean, lin_J, S_lin, truth, cfg["uq"]["coverage_nominal"])
    gn_scores = field_metrics(gn_mean, gn_J, S_gn, truth, cfg["uq"]["coverage_nominal"])

    lin_resid = y - A_lin @ c_lin
    gn_resid = y - nonlinear_observation(c_gn, v0, basis, rows, times, cfg)
    fig_paths = plot_results(figdir, basis, cfg, c_true, c_lin, c_gn, sensor_nodes)

    metrics = {
        "name": cfg["name"],
        "mesh": {"nodes": int(basis.nodes.shape[0]), "triangles": int(basis.elements.shape[0]), "free_dofs": int(basis.n_free), "modes": int(n_modes)},
        "nonlinear_parameters": {
            "damping_ratio": float(cfg["problem"]["damping_ratio"]),
            "cubic_stiffness": [float(v) for v in cfg["problem"]["cubic_stiffness"]],
            "coupling_stiffness": float(cfg["problem"]["coupling_stiffness"]),
        },
        "coefficients": {
            "truth": c_true.tolist(),
            "linear_posterior": c_lin.tolist(),
            "local_nonlinear_posterior": c_gn.tolist(),
            "linear_error": float(np.linalg.norm(c_lin - c_true) / np.linalg.norm(c_true)),
            "local_nonlinear_error": float(np.linalg.norm(c_gn - c_true) / np.linalg.norm(c_true)),
        },
        "commissioning": {
            "observations": int(y.size),
            "noise": noise,
            "linear_rmse": float(np.sqrt(np.mean(lin_resid**2))),
            "local_nonlinear_rmse": float(np.sqrt(np.mean(gn_resid**2))),
            "gn_history": gn_history,
        },
        "field": {
            "linear_modal": lin_scores,
            "local_nonlinear": gn_scores,
            "rel_L2_improvement_factor": float(lin_scores["rel_L2"] / gn_scores["rel_L2"]),
        },
        "figures": list(map(str, fig_paths)),
        "runtime_s": float(time.time() - t0),
    }
    path = write_metrics(out / "metrics.json", metrics, config=cfg, seed=int(cfg["seed"]), config_hash=config_hash(cfg))
    print("=" * 72)
    print("E9 WEAKLY NONLINEAR FEM-MODAL MECHANICS")
    print(f"  observations={y.size} free_dofs={basis.n_free} modes={n_modes}")
    print(f"  commissioning RMSE linear/nonlinear={metrics['commissioning']['linear_rmse']:.4e}/{metrics['commissioning']['local_nonlinear_rmse']:.4e}")
    print(f"  field rel_L2 linear/nonlinear={lin_scores['rel_L2']:.4e}/{gn_scores['rel_L2']:.4e}")
    print(f"  coverage linear/nonlinear={lin_scores['coverage95']:.3f}/{gn_scores['coverage95']:.3f}")
    print(f"  metrics -> {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
