#!/usr/bin/env python
"""E11: finite-deformation StVK continuum FEM benchmark.

This case complements the E10 truss-lattice stress test with a small but genuine
continuum finite-element mechanics problem. The truth solves a total-Lagrangian
Saint-Venant--Kirchhoff triangular-mesh equilibrium problem with a local
unmodelled stiffness softening. Sparse displacement readouts calibrate a uniform
Young-modulus scale. Held-out full-field scores compare a small-strain linear
elastic model with a nonlinear continuum equilibrium model.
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
from matplotlib.collections import LineCollection
from scipy.sparse.linalg import spsolve
from scipy.stats import norm

from rfmdt.features.fem_elasticity import assemble_plane_stress, structured_cantilever_mesh
from rfmdt.figure_style import OKABE_ITO, clean_axis, label_panels, save_figure
from rfmdt.utils import config_hash, load_config, set_seed, write_metrics


def free_and_fixed_dofs(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = np.where(np.isclose(nodes[:, 0], np.min(nodes[:, 0])))[0]
    fixed = np.sort(np.concatenate([2 * left, 2 * left + 1]))
    all_dofs = np.arange(2 * nodes.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    return free, fixed


def triangle_gradients(xy: np.ndarray) -> tuple[np.ndarray, float]:
    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]
    area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(float(area2))
    if area <= 0.0:
        raise ValueError("degenerate triangle")
    b = np.array([y2 - y3, y3 - y1, y1 - y2], dtype=float)
    c = np.array([x3 - x2, x1 - x3, x2 - x1], dtype=float)
    grads = np.column_stack([b, c]) / (2.0 * area2)
    return grads, area


def preprocess_elements(nodes: np.ndarray, elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    grads = []
    areas = []
    for elem in elements:
        g, a = triangle_gradients(nodes[elem])
        grads.append(g)
        areas.append(a)
    return np.asarray(grads), np.asarray(areas)


def element_softening(nodes: np.ndarray, elements: np.ndarray, cfg: dict | None) -> np.ndarray:
    scale = np.ones(elements.shape[0], dtype=float)
    if not cfg:
        return scale
    center = np.asarray(cfg.get("softening_center", [0.0, 0.0]), dtype=float)
    radius = float(cfg.get("softening_radius", 0.0))
    ratio = float(cfg.get("local_softening_ratio", 1.0))
    if radius <= 0.0 or ratio >= 1.0:
        return scale
    centroids = nodes[elements].mean(axis=1)
    mask = np.linalg.norm(centroids - center[None, :], axis=1) <= radius
    scale[mask] = ratio
    return scale


def right_edge_load(nodes: np.ndarray, force: float) -> np.ndarray:
    load = np.zeros(2 * nodes.shape[0], dtype=float)
    right = np.where(np.isclose(nodes[:, 0], np.max(nodes[:, 0])))[0]
    y = nodes[right, 1]
    weights = 0.7 + 0.6 * (y - np.min(y)) / max(float(np.ptp(y)), 1e-12)
    weights = weights / np.sum(weights)
    load[2 * right + 1] = float(force) * weights
    return load


def lame_from_young(young: float, nu: float) -> tuple[float, float]:
    # Plane-strain StVK constants; the linear baseline uses plane stress, making
    # the comparison conservative rather than identical.
    lam = float(young) * float(nu) / ((1.0 + float(nu)) * (1.0 - 2.0 * float(nu)))
    mu = float(young) / (2.0 * (1.0 + float(nu)))
    return lam, mu


def nonlinear_residual_full(
    u_full: np.ndarray,
    nodes: np.ndarray,
    elements: np.ndarray,
    grads: np.ndarray,
    areas: np.ndarray,
    load: np.ndarray,
    young: float,
    nu: float,
    thickness: float,
    element_scale: np.ndarray,
) -> np.ndarray:
    u_nodes = u_full.reshape(-1, 2)
    fint = np.zeros_like(u_full)
    I = np.eye(2)
    for eidx, elem in enumerate(elements):
        lam, mu = lame_from_young(float(young) * float(element_scale[eidx]), nu)
        Ue = u_nodes[elem]
        grad_u = Ue.T @ grads[eidx]
        F = I + grad_u
        green = 0.5 * (F.T @ F - I)
        S = lam * np.trace(green) * I + 2.0 * mu * green
        P = F @ S
        nodal = float(thickness) * float(areas[eidx]) * (P @ grads[eidx].T).T
        for a, node in enumerate(elem):
            fint[2 * node:2 * node + 2] += nodal[a]
    return fint - load


def numerical_tangent(residual_fn, u_free: np.ndarray, step: float) -> np.ndarray:
    base = residual_fn(u_free)
    n = u_free.size
    K = np.empty((n, n), dtype=float)
    for j in range(n):
        h = float(step) * max(1.0, abs(float(u_free[j])))
        up = u_free.copy()
        um = u_free.copy()
        up[j] += h
        um[j] -= h
        K[:, j] = (residual_fn(up) - residual_fn(um)) / (2.0 * h)
    return K


def solve_linear_field(
    nodes: np.ndarray,
    elements: np.ndarray,
    free: np.ndarray,
    load: np.ndarray,
    young: float,
    nu: float,
    thickness: float,
    element_scale: np.ndarray | None = None,
) -> np.ndarray:
    K_full, _ = assemble_plane_stress(nodes, elements, nu, thickness=thickness, density=1.0, element_stiffness=element_scale)
    u = np.zeros(2 * nodes.shape[0], dtype=float)
    K = (float(young) * K_full)[free, :][:, free].tocsr()
    u[free] = spsolve(K, load[free])
    return u


def solve_nonlinear_field(
    nodes: np.ndarray,
    elements: np.ndarray,
    grads: np.ndarray,
    areas: np.ndarray,
    free: np.ndarray,
    load: np.ndarray,
    young: float,
    nu: float,
    thickness: float,
    solver_cfg: dict,
    element_scale: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    if element_scale is None:
        element_scale = np.ones(elements.shape[0], dtype=float)
    if initial is None:
        u = solve_linear_field(nodes, elements, free, load, young, nu, thickness, element_scale)
        u_free = u[free]
    else:
        u_free = np.asarray(initial, dtype=float).copy()
    load_free = load[free]

    def residual_free(v: np.ndarray) -> np.ndarray:
        full = np.zeros(2 * nodes.shape[0], dtype=float)
        full[free] = v
        return nonlinear_residual_full(
            full, nodes, elements, grads, areas, load, young, nu, thickness, element_scale
        )[free]

    max_iter = int(solver_cfg.get("max_iter", 35))
    tol = float(solver_cfg.get("tol", 1e-10))
    step = float(solver_cfg.get("fd_step", 1e-6))
    converged = False
    res_norm = np.inf
    for it in range(max_iter):
        res = residual_free(u_free)
        res_norm = float(np.linalg.norm(res))
        if res_norm <= tol * max(1.0, float(np.linalg.norm(load_free))):
            converged = True
            break
        K = numerical_tangent(residual_free, u_free, step)
        du = np.linalg.solve(K + 1e-10 * np.eye(K.shape[0]), -res)
        alpha = 1.0
        if bool(solver_cfg.get("line_search", True)):
            for _ in range(12):
                trial = u_free + alpha * du
                if float(np.linalg.norm(residual_free(trial))) < (1.0 - 1e-4 * alpha) * res_norm:
                    break
                alpha *= 0.5
        u_free += alpha * du
    full = np.zeros(2 * nodes.shape[0], dtype=float)
    full[free] = u_free
    return full, {"converged": bool(converged), "iterations": int(it + 1), "residual_norm": res_norm}


def solve_load_path(
    model: str,
    nodes: np.ndarray,
    elements: np.ndarray,
    grads: np.ndarray,
    areas: np.ndarray,
    free: np.ndarray,
    loads: list[np.ndarray],
    young: float,
    nu: float,
    thickness: float,
    solver_cfg: dict,
    element_scale: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[dict]]:
    fields: list[np.ndarray] = []
    infos: list[dict] = []
    previous: np.ndarray | None = None
    for load in loads:
        if model == "linear":
            u = solve_linear_field(nodes, elements, free, load, young, nu, thickness, element_scale)
            info = {"converged": True, "iterations": 1, "residual_norm": 0.0}
        elif model == "nonlinear":
            u, info = solve_nonlinear_field(
                nodes, elements, grads, areas, free, load, young, nu, thickness, solver_cfg, element_scale, previous
            )
            previous = u[free]
        else:
            raise ValueError(f"unknown model {model}")
        fields.append(u)
        infos.append(info)
    return fields, infos


def choose_sensor_rows(nodes: np.ndarray, free: np.ndarray, n_nodes: int, components: list[str], rng) -> np.ndarray:
    x = nodes[:, 0]
    y = nodes[:, 1]
    candidates = np.where((x > 0.25 * np.max(x)) & ((x > 0.62 * np.max(x)) | np.isclose(y, 0.0) | np.isclose(y, np.max(y))))[0]
    chosen = np.sort(rng.choice(candidates, size=int(n_nodes), replace=False))
    comp_map = {"ux": 0, "uy": 1}
    free_set = set(int(v) for v in free)
    rows: list[int] = []
    for node in chosen:
        for comp in components:
            dof = 2 * int(node) + comp_map[str(comp)]
            if dof in free_set:
                rows.append(dof)
    return np.asarray(rows, dtype=int)


def observations(fields: list[np.ndarray], sensor_rows: np.ndarray, noise: float, rng) -> tuple[np.ndarray, np.ndarray]:
    clean = np.concatenate([u[sensor_rows] for u in fields])
    return clean + float(noise) * rng.standard_normal(clean.shape), clean


def loglik_for_young(
    model: str,
    young: float,
    nodes: np.ndarray,
    elements: np.ndarray,
    grads: np.ndarray,
    areas: np.ndarray,
    free: np.ndarray,
    loads: list[np.ndarray],
    sensor_rows: np.ndarray,
    y: np.ndarray,
    noise: float,
    nu: float,
    thickness: float,
    solver_cfg: dict,
) -> float:
    fields, infos = solve_load_path(
        model, nodes, elements, grads, areas, free, loads, young, nu, thickness, solver_cfg
    )
    if not all(info["converged"] for info in infos):
        return -np.inf
    pred = np.concatenate([u[sensor_rows] for u in fields])
    var = float(noise) ** 2
    resid = y - pred
    return float(np.sum(-0.5 * np.log(2.0 * np.pi * var) - 0.5 * resid**2 / var))


def profile_young(
    model: str,
    nodes: np.ndarray,
    elements: np.ndarray,
    grads: np.ndarray,
    areas: np.ndarray,
    free: np.ndarray,
    loads: list[np.ndarray],
    sensor_rows: np.ndarray,
    y: np.ndarray,
    noise: float,
    nu: float,
    thickness: float,
    solver_cfg: dict,
    bounds: list[float],
    n_grid: int,
) -> dict:
    lo, hi = map(float, bounds)
    grid = np.linspace(lo, hi, int(n_grid))
    ll = np.array([
        loglik_for_young(model, float(v), nodes, elements, grads, areas, free, loads, sensor_rows, y, noise, nu, thickness, solver_cfg)
        for v in grid
    ])
    idx = int(np.nanargmax(ll))
    young_hat = float(grid[idx])
    ll_max = float(ll[idx])
    threshold = ll_max - 1.9207
    ok = np.where(ll >= threshold)[0]
    ci = (young_hat, young_hat) if ok.size == 0 else (float(grid[ok[0]]), float(grid[ok[-1]]))
    return {"young_hat": young_hat, "ci95": ci, "grid": grid, "ll_grid": ll, "loglik_max": ll_max}


def mixture_scores(
    model: str,
    cal: dict,
    nodes: np.ndarray,
    elements: np.ndarray,
    grads: np.ndarray,
    areas: np.ndarray,
    free: np.ndarray,
    query_loads: list[np.ndarray],
    truth_fields: list[np.ndarray],
    nu: float,
    thickness: float,
    solver_cfg: dict,
    uq_cfg: dict,
) -> dict:
    grid = np.asarray(cal["grid"], dtype=float)
    ll = np.asarray(cal["ll_grid"], dtype=float)
    mask = np.isfinite(ll) & (ll > float(cal["loglik_max"]) - float(uq_cfg["support_delta_loglik"]))
    support = grid[mask]
    support_ll = ll[mask]
    if support.size == 0:
        support = np.array([float(cal["young_hat"])])
        support_ll = np.array([float(cal["loglik_max"])])
    if support.size > int(uq_cfg["max_support_points"]):
        idx = np.linspace(0, support.size - 1, int(uq_cfg["max_support_points"])).round().astype(int)
        support = support[idx]
        support_ll = support_ll[idx]
    weights = np.exp(support_ll - np.max(support_ll))
    weights = weights / np.sum(weights)

    samples = []
    for young in support:
        fields, _ = solve_load_path(
            model, nodes, elements, grads, areas, free, query_loads, float(young), nu, thickness, solver_cfg
        )
        samples.append(np.concatenate([u[free] for u in fields]))
    arr = np.asarray(samples)
    truth = np.concatenate([u[free] for u in truth_fields])
    mean = np.sum(weights[:, None] * arr, axis=0)
    second = np.sum(weights[:, None] * arr**2, axis=0)
    var = np.maximum(second - mean**2 + float(uq_cfg["model_floor"]) ** 2, 1e-14)
    z = (truth - mean) / np.sqrt(var)
    q = norm.ppf(0.5 + float(uq_cfg["coverage_nominal"]) / 2.0)
    n = free.size
    rel_by_load = []
    for k in range(len(query_loads)):
        sl = slice(k * n, (k + 1) * n)
        rel_by_load.append(float(np.linalg.norm(mean[sl] - truth[sl]) / np.linalg.norm(truth[sl])))
    return {
        "young_hat": float(cal["young_hat"]),
        "ci95": [float(cal["ci95"][0]), float(cal["ci95"][1])],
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


def mesh_edges(elements: np.ndarray) -> np.ndarray:
    edges = set()
    for tri in elements:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.add(tuple(sorted((int(a), int(b)))))
    return np.asarray(sorted(edges), dtype=int)


def draw_mesh(
    ax,
    nodes: np.ndarray,
    elements: np.ndarray,
    field: np.ndarray,
    sensor_rows: np.ndarray,
    scale: float,
    color: str,
    label: str,
    *,
    lw: float = 0.62,
    alpha: float = 0.75,
    linestyle: str = "-",
    zorder: int = 2,
    show_sensors: bool = False,
) -> None:
    xy = nodes + float(scale) * field.reshape(-1, 2)
    edges = mesh_edges(elements)
    segs = np.stack([xy[edges[:, 0]], xy[edges[:, 1]]], axis=1)
    ax.add_collection(
        LineCollection(
            segs,
            colors=color,
            linewidths=lw,
            alpha=alpha,
            linestyles=linestyle,
            zorder=zorder,
        )
    )
    if show_sensors:
        sensor_nodes = np.unique(np.asarray(sensor_rows, dtype=int) // 2)
        ax.scatter(
            xy[sensor_nodes, 0],
            xy[sensor_nodes, 1],
            s=10,
            c=OKABE_ITO["orange"],
            edgecolors="0.05",
            linewidths=0.30,
            zorder=6,
        )
    ax.plot([], [], color=color, lw=max(1.15, lw + 0.45), ls=linestyle, alpha=alpha, label=label)


def _add_arrow_axes(ax):
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    arrowprops = {
        "arrowstyle": "-|>",
        "color": "0.05",
        "lw": 0.65,
        "mutation_scale": 6.5,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    ax.annotate(
        "",
        xy=(1.02, 0.0),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )
    ax.annotate(
        "",
        xy=(0.0, 1.02),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )


def make_figure(
    outdir: Path,
    nodes: np.ndarray,
    elements: np.ndarray,
    free: np.ndarray,
    sensor_rows: np.ndarray,
    train_factors: list[float],
    query_factors: list[float],
    truth_train: list[np.ndarray],
    truth_query: list[np.ndarray],
    linear_query: list[np.ndarray],
    nonlinear_query: list[np.ndarray],
    lin_scores: dict,
    nonlin_scores: dict,
    cfg: dict,
) -> tuple[str, str]:
    fig_text_size = 8
    f12_style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "font.size": fig_text_size,
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{txfonts}",
        "axes.labelsize": fig_text_size,
        "axes.titlesize": fig_text_size,
        "xtick.labelsize": fig_text_size,
        "ytick.labelsize": fig_text_size,
        "legend.fontsize": fig_text_size,
    }
    with plt.rc_context(f12_style):
        fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), constrained_layout=True)
        ax = axes[0]
        ax.plot(train_factors, [tip_uy(nodes, u) for u in truth_train], "o", ms=2.8, color="0.35", label="commissioning truth")
        ax.plot(query_factors, [tip_uy(nodes, u) for u in truth_query], "o-", lw=1.05, color="0.05", label="held-out truth")
        ax.plot(query_factors, [tip_uy(nodes, u) for u in nonlinear_query], "s-", ms=3.0, lw=1.1, color=OKABE_ITO["blue"], label="nonlinear continuum")
        ax.plot(query_factors, [tip_uy(nodes, u) for u in linear_query], "^--", ms=3.0, lw=1.0, color=OKABE_ITO["vermillion"], label="linear strain")
        ax.set_xlabel("tip-load factor")
        ax.set_ylabel("tip vertical displacement")
        ax.set_title("load response")
        ax.locator_params(axis="x", nbins=5)
        ax.locator_params(axis="y", nbins=5)
        clean_axis(ax, grid=False)
        _add_arrow_axes(ax)
        ax.legend(
            loc="lower left",
            frameon=False,
            handlelength=1.2,
            handletextpad=0.35,
            labelspacing=0.12,
            borderaxespad=0.08,
        )

        ax = axes[1]
        full_mean = np.zeros(2 * nodes.shape[0], dtype=float)
        full_mean[free] = nonlin_scores["mean"][-free.size:]
        draw_mesh(
            ax,
            nodes,
            elements,
            full_mean,
            sensor_rows,
            cfg["figures"]["deformation_scale"],
            "0.05",
            "nonlinear mean",
            lw=0.66,
            alpha=0.62,
            zorder=2,
            show_sensors=True,
        )
        draw_mesh(
            ax,
            nodes,
            elements,
            truth_query[-1],
            sensor_rows,
            cfg["figures"]["deformation_scale"],
            "#5F7F99",
            "truth",
            lw=0.78,
            alpha=0.94,
            linestyle=(0, (2.0, 1.35)),
            zorder=4,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("continuum field")
        ax.legend(
            loc="lower left",
            frameon=False,
            handlelength=1.25,
            handletextpad=0.35,
            labelspacing=0.16,
            borderaxespad=0.08,
        )
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax = axes[2]
        ax.plot(query_factors, lin_scores["rel_L2_by_load"], "^--", ms=3.0, lw=1.0, color=OKABE_ITO["vermillion"], label="linear strain")
        ax.plot(query_factors, nonlin_scores["rel_L2_by_load"], "s-", ms=3.0, lw=1.1, color=OKABE_ITO["blue"], label="nonlinear")
        ax.set_xlabel("held-out load factor")
        ax.set_ylabel(r"relative field $L_2$")
        ax.set_title("field error")
        rel_values = np.concatenate([
            np.asarray(lin_scores["rel_L2_by_load"], dtype=float),
            np.asarray(nonlin_scores["rel_L2_by_load"], dtype=float),
        ])
        ax.set_ylim(0.0, float(np.nanmax(rel_values)) * 1.28)
        ax.locator_params(axis="x", nbins=5)
        ax.locator_params(axis="y", nbins=5)
        clean_axis(ax, grid=False)
        _add_arrow_axes(ax)
        ax.legend(
            loc="upper right",
            frameon=False,
            handlelength=1.25,
            handletextpad=0.35,
            labelspacing=0.16,
            borderaxespad=0.10,
        )
        return save_figure(fig, outdir / "figures", "F1_nonlinear_continuum.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(_ROOT) / "configs" / "e11_nonlinear_continuum.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = set_seed(int(cfg["seed"]))
    t0 = time.time()

    nodes, elements = structured_cantilever_mesh(**cfg["mesh"])
    grads, areas = preprocess_elements(nodes, elements)
    free, _ = free_and_fixed_dofs(nodes)
    nu = float(cfg["material"]["nu"])
    thickness = float(cfg["material"]["thickness"])
    young_true = float(cfg["material"]["young_true"])
    element_scale_truth = element_softening(nodes, elements, cfg.get("truth_model"))
    base_force = float(cfg["loads"]["base_tip_force"])
    train_factors = [float(v) for v in cfg["loads"]["commissioning_factors"]]
    query_factors = [float(v) for v in cfg["loads"]["query_factors"]]
    train_loads = [right_edge_load(nodes, base_force * f) for f in train_factors]
    query_loads = [right_edge_load(nodes, base_force * f) for f in query_factors]
    sensor_rows = choose_sensor_rows(nodes, free, int(cfg["sensors"]["n_nodes"]), list(cfg["sensors"]["components"]), rng)
    noise = float(cfg["sensors"]["noise"])

    truth_train, train_infos = solve_load_path(
        "nonlinear", nodes, elements, grads, areas, free, train_loads, young_true, nu, thickness, cfg["solver"], element_scale_truth
    )
    truth_query, query_infos = solve_load_path(
        "nonlinear", nodes, elements, grads, areas, free, query_loads, young_true, nu, thickness, cfg["solver"], element_scale_truth
    )
    y, clean = observations(truth_train, sensor_rows, noise, rng)

    cal_lin = profile_young(
        "linear", nodes, elements, grads, areas, free, train_loads, sensor_rows, y, noise, nu, thickness,
        cfg["solver"], cfg["calibration"]["bounds"], int(cfg["calibration"]["grid"])
    )
    cal_nonlin = profile_young(
        "nonlinear", nodes, elements, grads, areas, free, train_loads, sensor_rows, y, noise, nu, thickness,
        cfg["solver"], cfg["calibration"]["bounds"], int(cfg["calibration"]["grid"])
    )
    linear_train, _ = solve_load_path(
        "linear", nodes, elements, grads, areas, free, train_loads, cal_lin["young_hat"], nu, thickness, cfg["solver"]
    )
    nonlinear_train, _ = solve_load_path(
        "nonlinear", nodes, elements, grads, areas, free, train_loads, cal_nonlin["young_hat"], nu, thickness, cfg["solver"]
    )
    linear_comm_rmse = float(np.sqrt(np.mean((np.concatenate([u[sensor_rows] for u in linear_train]) - y) ** 2)))
    nonlinear_comm_rmse = float(np.sqrt(np.mean((np.concatenate([u[sensor_rows] for u in nonlinear_train]) - y) ** 2)))
    uq_eval = dict(cfg["uq"])
    uq_eval["model_floor"] = max(
        float(cfg["uq"]["model_floor"]),
        float(cfg["uq"].get("floor_from_commissioning_scale", 1.0)) * nonlinear_comm_rmse,
    )

    lin_scores = mixture_scores(
        "linear", cal_lin, nodes, elements, grads, areas, free, query_loads, truth_query, nu, thickness, cfg["solver"], uq_eval
    )
    nonlin_scores = mixture_scores(
        "nonlinear", cal_nonlin, nodes, elements, grads, areas, free, query_loads, truth_query, nu, thickness, cfg["solver"], uq_eval
    )
    linear_query, _ = solve_load_path(
        "linear", nodes, elements, grads, areas, free, query_loads, lin_scores["young_hat"], nu, thickness, cfg["solver"]
    )
    nonlinear_query, _ = solve_load_path(
        "nonlinear", nodes, elements, grads, areas, free, query_loads, nonlin_scores["young_hat"], nu, thickness, cfg["solver"]
    )
    fig_paths = make_figure(
        Path(cfg["output_dir"]), nodes, elements, free, sensor_rows, train_factors, query_factors,
        truth_train, truth_query, linear_query, nonlinear_query, lin_scores, nonlin_scores, cfg
    )

    metrics = {
        "name": cfg["name"],
        "seed": int(cfg["seed"]),
        "config_hash": config_hash(cfg),
        "mesh": {
            "nodes": int(nodes.shape[0]),
            "triangles": int(elements.shape[0]),
            "free_dofs": int(free.size),
            "sensor_rows": int(sensor_rows.size),
        },
        "truth": {
            "young_true": young_true,
            "nu": nu,
            "base_tip_force": base_force,
            "locally_softened_triangles": int(np.sum(element_scale_truth < 1.0)),
            "local_softening_ratio": float(np.min(element_scale_truth)),
            "commissioning_factors": train_factors,
            "query_factors": query_factors,
            "max_tip_displacement": float(min(tip_uy(nodes, u) for u in truth_query)),
            "solver_converged": bool(all(info["converged"] for info in train_infos + query_infos)),
            "max_newton_iterations": int(max(info["iterations"] for info in train_infos + query_infos)),
        },
        "commissioning": {
            "observations": int(y.size),
            "noise": noise,
            "linear_rmse": linear_comm_rmse,
            "nonlinear_rmse": nonlinear_comm_rmse,
            "field_model_floor_used": float(uq_eval["model_floor"]),
        },
        "field": {
            "linear_small_strain": {k: v for k, v in lin_scores.items() if k not in {"mean", "std"}},
            "nonlinear_continuum": {k: v for k, v in nonlin_scores.items() if k not in {"mean", "std"}},
        },
        "figure_paths": list(fig_paths),
        "runtime_s": float(time.time() - t0),
    }
    write_metrics(Path(cfg["output_dir"]) / "metrics.json", metrics)
    print("E11 FINITE-DEFORMATION CONTINUUM FEM")
    print(f"  observations={y.size} free_dofs={free.size} triangles={elements.shape[0]}")
    print(f"  Ehat linear/nonlinear={lin_scores['young_hat']:.4f}/{nonlin_scores['young_hat']:.4f}")
    print(f"  field rel_L2 linear/nonlinear={lin_scores['rel_L2_pooled']:.4e}/{nonlin_scores['rel_L2_pooled']:.4e}")
    print(f"  coverage linear/nonlinear={lin_scores['coverage95']:.3f}/{nonlin_scores['coverage95']:.3f}")
    print(f"  NLPD linear/nonlinear={lin_scores['nlpd']:.2f}/{nonlin_scores['nlpd']:.2f}")
    print(f"  metrics -> {Path(cfg['output_dir']) / 'metrics.json'}")


if __name__ == "__main__":
    main()
