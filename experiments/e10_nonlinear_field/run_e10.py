#!/usr/bin/env python
"""E10: finite-deformation nonlinear field-mechanics benchmark.

The benchmark uses a clamped 2D truss-lattice finite element model with
geometric nonlinearity. Sparse noisy displacement readouts calibrate an
effective axial stiffness; held-out full-field displacements compare a
small-displacement linear truss posterior with a nonlinear equilibrium
posterior. The case is intentionally lightweight but exercises a nonlinear
finite-element field solve rather than a modal ODE.
"""
from __future__ import annotations

import argparse
import os
import site
import sys
import time
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import norm

from rfmdt.figure_style import OKABE_ITO, clean_axis, label_panels, save_figure
from rfmdt.utils import config_hash, load_config, set_seed, write_metrics


def lattice_mesh(nx: int, ny: int, length: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, float(length), int(nx) + 1)
    ys = np.linspace(0.0, float(height), int(ny) + 1)
    nodes = np.array([(x, y) for x in xs for y in ys], dtype=float)

    def nid(i: int, j: int) -> int:
        return i * (int(ny) + 1) + j

    bars: list[tuple[int, int]] = []
    for i in range(int(nx)):
        for j in range(int(ny) + 1):
            bars.append((nid(i, j), nid(i + 1, j)))
    for i in range(int(nx) + 1):
        for j in range(int(ny)):
            bars.append((nid(i, j), nid(i, j + 1)))
    for i in range(int(nx)):
        for j in range(int(ny)):
            bars.append((nid(i, j), nid(i + 1, j + 1)))
            bars.append((nid(i, j + 1), nid(i + 1, j)))
    return nodes, np.asarray(bars, dtype=int)


def free_and_fixed_dofs(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = np.where(np.isclose(nodes[:, 0], np.min(nodes[:, 0])))[0]
    fixed = np.sort(np.concatenate([2 * left, 2 * left + 1]))
    all_dofs = np.arange(2 * nodes.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    return free, fixed


def free_row_map(free: np.ndarray) -> dict[int, int]:
    return {int(d): i for i, d in enumerate(np.asarray(free, dtype=int))}


def tip_load_vector(nodes: np.ndarray, force: float) -> np.ndarray:
    load = np.zeros(2 * nodes.shape[0], dtype=float)
    right = np.where(np.isclose(nodes[:, 0], np.max(nodes[:, 0])))[0]
    y = nodes[right, 1]
    weights = 0.7 + 0.6 * (y - np.min(y)) / max(float(np.ptp(y)), 1e-12)
    weights = weights / np.sum(weights)
    load[2 * right + 1] = float(force) * weights
    return load


def bar_softening_pattern(nodes: np.ndarray, bars: np.ndarray, cfg: dict | None) -> np.ndarray:
    scale = np.ones(np.asarray(bars).shape[0], dtype=float)
    if not cfg:
        return scale
    center = np.asarray(cfg.get("softening_center", [0.0, 0.0]), dtype=float)
    radius = float(cfg.get("softening_radius", 0.0))
    ratio = float(cfg.get("local_softening_ratio", 1.0))
    if radius <= 0.0 or ratio >= 1.0:
        return scale
    mids = 0.5 * (nodes[np.asarray(bars)[:, 0]] + nodes[np.asarray(bars)[:, 1]])
    mask = np.linalg.norm(mids - center[None, :], axis=1) <= radius
    scale[mask] = ratio
    return scale


def linear_stiffness(
    nodes: np.ndarray,
    bars: np.ndarray,
    young: float,
    area: float,
    bar_scale: np.ndarray | None = None,
) -> coo_matrix:
    ndof = 2 * nodes.shape[0]
    if bar_scale is None:
        bar_scale = np.ones(np.asarray(bars).shape[0], dtype=float)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for eidx, (i, j) in enumerate(np.asarray(bars, dtype=int)):
        d0 = nodes[j] - nodes[i]
        L0 = float(np.linalg.norm(d0))
        n = d0 / L0
        k2 = float(bar_scale[eidx]) * float(young) * float(area) / L0 * np.outer(n, n)
        dofs = np.array([2 * i, 2 * i + 1, 2 * j, 2 * j + 1], dtype=int)
        ke = np.block([[k2, -k2], [-k2, k2]])
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.extend(rr.ravel().tolist())
        cols.extend(cc.ravel().tolist())
        vals.extend(ke.ravel().tolist())
    return coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()


def solve_linear_field(
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    load: np.ndarray,
    young: float,
    area: float,
    bar_scale: np.ndarray | None = None,
) -> np.ndarray:
    K = linear_stiffness(nodes, bars, young, area, bar_scale)
    u = np.zeros(2 * nodes.shape[0], dtype=float)
    u[free] = spsolve(K[free, :][:, free].tocsr(), load[free])
    return u


def nonlinear_residual_tangent(
    u_free: np.ndarray,
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    load: np.ndarray,
    young: float,
    area: float,
    bar_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if bar_scale is None:
        bar_scale = np.ones(np.asarray(bars).shape[0], dtype=float)
    u = np.zeros(2 * nodes.shape[0], dtype=float)
    u[free] = u_free
    x = nodes + u.reshape(-1, 2)
    fint = np.zeros_like(u)
    ndof = u.size
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for eidx, (i, j) in enumerate(np.asarray(bars, dtype=int)):
        d0 = nodes[j] - nodes[i]
        L0 = float(np.linalg.norm(d0))
        d = x[j] - x[i]
        l = max(float(np.linalg.norm(d)), 1e-12)
        n = d / l
        k = float(bar_scale[eidx]) * float(young) * float(area) / L0
        axial = k * (l - L0)
        force = axial * n
        fint[2 * i:2 * i + 2] -= force
        fint[2 * j:2 * j + 2] += force
        kd = k * (np.outer(n, n) + (l - L0) / l * (np.eye(2) - np.outer(n, n)))
        ke = np.block([[kd, -kd], [-kd, kd]])
        dofs = np.array([2 * i, 2 * i + 1, 2 * j, 2 * j + 1], dtype=int)
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.extend(rr.ravel().tolist())
        cols.extend(cc.ravel().tolist())
        vals.extend(ke.ravel().tolist())
    Kt = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return fint[free] - load[free], Kt[free, :][:, free].toarray()


def solve_nonlinear_field(
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    load: np.ndarray,
    young: float,
    area: float,
    solver_cfg: dict,
    initial: np.ndarray | None = None,
    bar_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    if initial is None:
        u_free = solve_linear_field(nodes, bars, free, load, young, area, bar_scale)[free]
    else:
        u_free = np.asarray(initial, dtype=float).copy()
    max_iter = int(solver_cfg.get("max_iter", 50))
    tol = float(solver_cfg.get("tol", 1e-10))
    use_ls = bool(solver_cfg.get("line_search", True))
    converged = False
    residual_norm = np.inf
    for it in range(max_iter):
        res, Kt = nonlinear_residual_tangent(u_free, nodes, bars, free, load, young, area, bar_scale)
        residual_norm = float(np.linalg.norm(res))
        if residual_norm <= tol * max(1.0, float(np.linalg.norm(load[free]))):
            converged = True
            break
        step = np.linalg.solve(Kt + 1e-10 * np.eye(Kt.shape[0]), -res)
        alpha = 1.0
        if use_ls:
            base = residual_norm
            for _ in range(12):
                trial = u_free + alpha * step
                r_trial, _ = nonlinear_residual_tangent(trial, nodes, bars, free, load, young, area, bar_scale)
                if float(np.linalg.norm(r_trial)) < (1.0 - 1e-4 * alpha) * base:
                    break
                alpha *= 0.5
        u_free += alpha * step
    u = np.zeros(2 * nodes.shape[0], dtype=float)
    u[free] = u_free
    return u, {"converged": bool(converged), "iterations": int(it + 1), "residual_norm": residual_norm}


def choose_sensor_rows(nodes: np.ndarray, free: np.ndarray, n_nodes: int, components: list[str], rng) -> np.ndarray:
    x = nodes[:, 0]
    y = nodes[:, 1]
    candidates = np.where((x > 0.22 * np.max(x)) & ((x > 0.65 * np.max(x)) | np.isclose(y, 0.0) | np.isclose(y, np.max(y))))[0]
    chosen = np.sort(rng.choice(candidates, size=int(n_nodes), replace=False))
    comp_map = {"ux": 0, "uy": 1}
    pos = free_row_map(free)
    rows: list[int] = []
    for node in chosen:
        for comp in components:
            dof = 2 * int(node) + comp_map[str(comp)]
            if dof in pos:
                rows.append(dof)
    return np.asarray(rows, dtype=int)


def solve_load_path(
    model: str,
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    loads: list[np.ndarray],
    young: float,
    area: float,
    solver_cfg: dict,
    bar_scale: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[dict]]:
    fields: list[np.ndarray] = []
    infos: list[dict] = []
    previous: np.ndarray | None = None
    for load in loads:
        if model == "linear":
            u = solve_linear_field(nodes, bars, free, load, young, area, bar_scale)
            info = {"converged": True, "iterations": 1, "residual_norm": 0.0}
        elif model == "nonlinear":
            u, info = solve_nonlinear_field(nodes, bars, free, load, young, area, solver_cfg, previous, bar_scale)
            previous = u[free]
        else:
            raise ValueError(f"unknown model {model}")
        fields.append(u)
        infos.append(info)
    return fields, infos


def observations_from_fields(fields: list[np.ndarray], sensor_rows: np.ndarray, noise: float, rng) -> tuple[np.ndarray, np.ndarray]:
    clean = np.concatenate([u[sensor_rows] for u in fields])
    y = clean + float(noise) * rng.standard_normal(clean.shape)
    return y, clean


def loglik_for_young(
    model: str,
    young: float,
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    loads: list[np.ndarray],
    sensor_rows: np.ndarray,
    y: np.ndarray,
    noise: float,
    area: float,
    solver_cfg: dict,
) -> float:
    fields, infos = solve_load_path(model, nodes, bars, free, loads, young, area, solver_cfg)
    if not all(info["converged"] for info in infos):
        return -np.inf
    pred = np.concatenate([u[sensor_rows] for u in fields])
    resid = y - pred
    var = float(noise) ** 2
    return float(np.sum(-0.5 * np.log(2.0 * np.pi * var) - 0.5 * resid**2 / var))


def profile_young(
    model: str,
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    loads: list[np.ndarray],
    sensor_rows: np.ndarray,
    y: np.ndarray,
    noise: float,
    area: float,
    solver_cfg: dict,
    bounds: list[float],
    n_grid: int,
    fine_grid: int,
) -> dict:
    lo, hi = map(float, bounds)
    cache: dict[float, float] = {}

    def ll_at(value: float) -> float:
        key = round(float(value), 10)
        if key not in cache:
            cache[key] = loglik_for_young(
                model, float(value), nodes, bars, free, loads, sensor_rows, y, noise, area, solver_cfg
            )
        return cache[key]

    grid = np.linspace(lo, hi, int(n_grid))
    ll_grid = np.array([ll_at(float(v)) for v in grid])
    j = int(np.nanargmax(ll_grid))
    young_hat = float(grid[j])
    fine = np.linspace(lo, hi, int(fine_grid))
    ll_fine = np.array([ll_at(float(v)) for v in fine])
    k = int(np.nanargmax(ll_fine))
    young_hat = float(fine[k])
    ll_max = float(ll_fine[k])
    threshold = ll_max - 1.9207
    ok = np.where(ll_fine >= threshold)[0]
    ci = (young_hat, young_hat) if ok.size == 0 else (float(fine[ok[0]]), float(fine[ok[-1]]))
    return {
        "young_hat": young_hat,
        "ci95": ci,
        "loglik_max": ll_max,
        "grid": grid,
        "ll_grid": ll_grid,
        "fine": fine,
        "ll_fine": ll_fine,
    }


def mixture_scores(
    model: str,
    cal: dict,
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    query_loads: list[np.ndarray],
    truth_fields: list[np.ndarray],
    area: float,
    solver_cfg: dict,
    uq_cfg: dict,
) -> dict:
    fine = np.asarray(cal["fine"], dtype=float)
    ll = np.asarray(cal["ll_fine"], dtype=float)
    mask = np.isfinite(ll) & (ll > float(cal["loglik_max"]) - float(uq_cfg["support_delta_loglik"]))
    support = fine[mask]
    support_ll = ll[mask]
    if support.size == 0:
        support = np.array([float(cal["young_hat"])])
        support_ll = np.array([float(cal["loglik_max"])])
    max_support = int(uq_cfg.get("max_support_points", 90))
    if support.size > max_support:
        idx = np.linspace(0, support.size - 1, max_support).round().astype(int)
        support = support[idx]
        support_ll = support_ll[idx]
    weights = np.exp(support_ll - np.max(support_ll))
    weights /= np.sum(weights)

    samples: list[np.ndarray] = []
    for young in support:
        fields, _ = solve_load_path(model, nodes, bars, free, query_loads, float(young), area, solver_cfg)
        samples.append(np.concatenate([u[free] for u in fields]))
    arr = np.asarray(samples)
    truth = np.concatenate([u[free] for u in truth_fields])
    mean = np.sum(weights[:, None] * arr, axis=0)
    second = np.sum(weights[:, None] * arr**2, axis=0)
    var = np.maximum(second - mean**2 + float(uq_cfg["model_floor"]) ** 2, 1e-14)
    z = (truth - mean) / np.sqrt(var)
    q = norm.ppf(0.5 + float(uq_cfg["coverage_nominal"]) / 2.0)

    rel_by_load = []
    n = free.size
    for k in range(len(query_loads)):
        sl = slice(k * n, (k + 1) * n)
        rel_by_load.append(float(np.linalg.norm(mean[sl] - truth[sl]) / np.linalg.norm(truth[sl])))
    return {
        "young_hat": float(cal["young_hat"]),
        "ci95": [float(cal["ci95"][0]), float(cal["ci95"][1])],
        "loglik_max": float(cal["loglik_max"]),
        "coverage95": float(np.mean(np.abs(z) <= q)),
        "nlpd": float(np.mean(0.5 * np.log(2.0 * np.pi * var) + 0.5 * (truth - mean) ** 2 / var)),
        "rel_L2_by_load": rel_by_load,
        "rel_L2_pooled": float(np.linalg.norm(mean - truth) / np.linalg.norm(truth)),
        "rel_L2_final": float(rel_by_load[-1]),
        "max_abs_z": float(np.max(np.abs(z))),
        "support": [float(support[0]), float(support[-1])],
        "support_points": int(support.size),
        "mean": mean,
        "std": np.sqrt(var),
    }


def tip_uy(nodes: np.ndarray, field: np.ndarray) -> float:
    right = np.where(np.isclose(nodes[:, 0], np.max(nodes[:, 0])))[0]
    top = right[np.argmax(nodes[right, 1])]
    return float(field[2 * int(top) + 1])


def plot_deformed_lattice(ax, nodes, bars, field, sensor_rows, scale, color, label):
    xy = nodes + float(scale) * field.reshape(-1, 2)
    for i, j in bars:
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=color, lw=0.55, alpha=0.55)
    sensor_nodes = np.unique(np.asarray(sensor_rows, dtype=int) // 2)
    ax.scatter(xy[sensor_nodes, 0], xy[sensor_nodes, 1], s=8, c=OKABE_ITO["orange"], edgecolors="k", linewidths=0.25, zorder=5)
    ax.plot([], [], color=color, lw=1.2, label=label)


def make_figure(
    outdir: Path,
    nodes: np.ndarray,
    bars: np.ndarray,
    free: np.ndarray,
    sensor_rows: np.ndarray,
    commissioning_factors: list[float],
    query_factors: list[float],
    truth_train: list[np.ndarray],
    truth_query: list[np.ndarray],
    linear_query: list[np.ndarray],
    nonlinear_query: list[np.ndarray],
    lin_scores: dict,
    nonlin_scores: dict,
    cfg: dict,
) -> tuple[str, str]:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    ax = axes[0]
    train_tip = [tip_uy(nodes, u) for u in truth_train]
    truth_tip = [tip_uy(nodes, u) for u in truth_query]
    lin_tip = [tip_uy(nodes, u) for u in linear_query]
    nonlin_tip = [tip_uy(nodes, u) for u in nonlinear_query]
    ax.plot(commissioning_factors, train_tip, "o", ms=3.0, color="0.35", label="commissioning truth")
    ax.plot(query_factors, truth_tip, "o-", lw=1.1, color="0.05", label="held-out truth")
    ax.plot(query_factors, nonlin_tip, "s-", lw=1.1, color=OKABE_ITO["blue"], label="nonlinear posterior")
    ax.plot(query_factors, lin_tip, "^--", lw=1.0, color=OKABE_ITO["vermillion"], label="linear posterior")
    ax.set_xlabel("Tip-load factor")
    ax.set_ylabel("Tip vertical displacement")
    clean_axis(ax, grid=True)
    ax.legend(loc="lower left", fontsize=6.0, handlelength=1.6)

    ax = axes[1]
    final_truth = truth_query[-1].copy()
    final_nonlin = np.zeros_like(final_truth)
    final_nonlin[free] = nonlin_scores["mean"][-free.size:]
    plot_deformed_lattice(ax, nodes, bars, final_truth, sensor_rows, cfg["figures"]["deformation_scale"], "0.70", "truth")
    plot_deformed_lattice(ax, nodes, bars, final_nonlin, sensor_rows, cfg["figures"]["deformation_scale"], OKABE_ITO["blue"], "nonlinear mean")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Final held-out deformation")
    ax.legend(loc="lower left", fontsize=6.0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = axes[2]
    ax.plot(query_factors, lin_scores["rel_L2_by_load"], "^--", lw=1.0, color=OKABE_ITO["vermillion"], label="linear")
    ax.plot(query_factors, nonlin_scores["rel_L2_by_load"], "s-", lw=1.1, color=OKABE_ITO["blue"], label="nonlinear")
    ax.set_xlabel("Held-out load factor")
    ax.set_ylabel(r"Relative field $L_2$")
    clean_axis(ax, grid=True)
    ax.legend(loc="upper left", fontsize=6.0)
    label_panels(axes, labels=["(A)", "(B)", "(C)"])
    return save_figure(fig, outdir / "figures", "F1_nonlinear_field.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(_ROOT) / "configs" / "e10_nonlinear_field.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = set_seed(int(cfg["seed"]))
    t0 = time.time()

    nodes, bars = lattice_mesh(**cfg["mesh"])
    free, _ = free_and_fixed_dofs(nodes)
    area = float(cfg["material"]["area"])
    young_true = float(cfg["material"]["young_true"])
    base_force = float(cfg["loads"]["base_tip_force"])
    train_factors = [float(v) for v in cfg["loads"]["commissioning_factors"]]
    query_factors = [float(v) for v in cfg["loads"]["query_factors"]]
    train_loads = [tip_load_vector(nodes, base_force * f) for f in train_factors]
    query_loads = [tip_load_vector(nodes, base_force * f) for f in query_factors]
    sensor_rows = choose_sensor_rows(nodes, free, int(cfg["sensors"]["n_nodes"]), list(cfg["sensors"]["components"]), rng)
    noise = float(cfg["sensors"]["noise"])
    truth_bar_scale = bar_softening_pattern(nodes, bars, cfg.get("truth_model"))

    truth_train, train_infos = solve_load_path(
        "nonlinear", nodes, bars, free, train_loads, young_true, area, cfg["solver"], truth_bar_scale
    )
    truth_query, query_infos = solve_load_path(
        "nonlinear", nodes, bars, free, query_loads, young_true, area, cfg["solver"], truth_bar_scale
    )
    y, clean = observations_from_fields(truth_train, sensor_rows, noise, rng)

    cal_lin = profile_young(
        "linear", nodes, bars, free, train_loads, sensor_rows, y, noise, area, cfg["solver"],
        cfg["calibration"]["bounds"], int(cfg["calibration"]["n_grid"]), int(cfg["calibration"].get("fine_grid", 121))
    )
    cal_nonlin = profile_young(
        "nonlinear", nodes, bars, free, train_loads, sensor_rows, y, noise, area, cfg["solver"],
        cfg["calibration"]["bounds"], int(cfg["calibration"]["n_grid"]), int(cfg["calibration"].get("fine_grid", 121))
    )
    lin_scores = mixture_scores("linear", cal_lin, nodes, bars, free, query_loads, truth_query, area, cfg["solver"], cfg["uq"])
    nonlin_scores = mixture_scores("nonlinear", cal_nonlin, nodes, bars, free, query_loads, truth_query, area, cfg["solver"], cfg["uq"])
    linear_query, _ = solve_load_path("linear", nodes, bars, free, query_loads, lin_scores["young_hat"], area, cfg["solver"])
    nonlinear_query, _ = solve_load_path("nonlinear", nodes, bars, free, query_loads, nonlin_scores["young_hat"], area, cfg["solver"])
    fig_paths = make_figure(
        Path(cfg["output_dir"]), nodes, bars, free, sensor_rows, train_factors, query_factors,
        truth_train, truth_query, linear_query, nonlinear_query, lin_scores, nonlin_scores, cfg
    )

    metrics = {
        "name": cfg["name"],
        "seed": int(cfg["seed"]),
        "config_hash": config_hash(cfg),
        "mesh": {
            "nodes": int(nodes.shape[0]),
            "bars": int(bars.shape[0]),
            "free_dofs": int(free.size),
            "sensor_rows": int(sensor_rows.size),
        },
        "truth": {
            "young_true": young_true,
            "base_tip_force": base_force,
            "locally_softened_bars": int(np.sum(truth_bar_scale < 1.0)),
            "local_softening_ratio": float(np.min(truth_bar_scale)),
            "commissioning_factors": train_factors,
            "query_factors": query_factors,
            "max_tip_displacement": float(min(tip_uy(nodes, u) for u in truth_query)),
            "solver_converged": bool(all(i["converged"] for i in train_infos + query_infos)),
            "max_newton_iterations": int(max(i["iterations"] for i in train_infos + query_infos)),
        },
        "commissioning": {
            "observations": int(y.size),
            "noise": noise,
            "linear_rmse": float(np.sqrt(np.mean((np.concatenate([u[sensor_rows] for u in solve_load_path('linear', nodes, bars, free, train_loads, lin_scores['young_hat'], area, cfg['solver'])[0]]) - y) ** 2))),
            "nonlinear_rmse": float(np.sqrt(np.mean((np.concatenate([u[sensor_rows] for u in solve_load_path('nonlinear', nodes, bars, free, train_loads, nonlin_scores['young_hat'], area, cfg['solver'])[0]]) - y) ** 2))),
        },
        "field": {
            "linear_small_displacement": {k: v for k, v in lin_scores.items() if k not in {"mean", "std"}},
            "nonlinear_equilibrium": {k: v for k, v in nonlin_scores.items() if k not in {"mean", "std"}},
        },
        "figure_paths": list(fig_paths),
        "runtime_s": float(time.time() - t0),
    }
    write_metrics(Path(cfg["output_dir"]) / "metrics.json", metrics)
    print("E10 NONLINEAR FIELD-MECHANICS BENCHMARK")
    print(f"  observations={y.size} free_dofs={free.size} bars={bars.shape[0]}")
    print(f"  Ehat linear/nonlinear={lin_scores['young_hat']:.4f}/{nonlin_scores['young_hat']:.4f}")
    print(f"  field rel_L2 linear/nonlinear={lin_scores['rel_L2_pooled']:.4e}/{nonlin_scores['rel_L2_pooled']:.4e}")
    print(f"  coverage linear/nonlinear={lin_scores['coverage95']:.3f}/{nonlin_scores['coverage95']:.3f}")
    print(f"  NLPD linear/nonlinear={lin_scores['nlpd']:.2f}/{nonlin_scores['nlpd']:.2f}")
    print(f"  metrics -> {Path(cfg['output_dir']) / 'metrics.json'}")


if __name__ == "__main__":
    main()
