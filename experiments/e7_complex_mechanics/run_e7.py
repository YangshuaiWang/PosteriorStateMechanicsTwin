#!/usr/bin/env python
"""E7: high-fidelity perforated-plate FEM mechanics twin.

This experiment upgrades the mechanics evidence beyond the regular cantilever
in E6. It uses a clamped perforated plate, a substantially finer triangular
finite-element mesh, sparse two-component displacement sensors, and a local
post-commissioning stiffness loss near the hole ligament. The healthy twin uses
the lowest FEM modes; the damaged data are generated from a separate locally
weakened FEM operator and are scored by the same standardised innovation.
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
from matplotlib.patches import Ellipse
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from rfmdt.assimilation import GaussianPosterior, WLSAssembler, rank1_update
from rfmdt.features.fem_elasticity import (
    ElasticFEMBasis,
    build_elastic_basis_from_mesh,
    structured_plate_with_holes_mesh,
)
from rfmdt.figure_style import OKABE_ITO, add_colorbar, clean_axis, label_panels, save_figure
from rfmdt.utils import config_hash, load_config, reliability_report, set_seed, write_metrics


def pad_coeffs(raw, n):
    coeffs = np.zeros(n, dtype=float)
    raw = np.asarray(raw, dtype=float)
    coeffs[: min(n, raw.size)] = raw[: min(n, raw.size)]
    return coeffs


def slice_basis(basis: ElasticFEMBasis, n_modes: int) -> ElasticFEMBasis:
    return ElasticFEMBasis(
        nodes=basis.nodes,
        elements=basis.elements,
        free_dofs=basis.free_dofs,
        fixed_dofs=basis.fixed_dofs,
        K_unit=basis.K_unit,
        M=basis.M,
        eigvals=basis.eigvals[:n_modes].copy(),
        modes=basis.modes[:, :n_modes].copy(),
    )


def modal_displacement(modes, eigvals, coeffs, young, t):
    omega = np.sqrt(np.maximum(float(young) * eigvals, 0.0))
    return modes @ (coeffs * np.cos(omega * float(t)))


def modal_velocity(modes, eigvals, coeffs, young, t):
    omega = np.sqrt(np.maximum(float(young) * eigvals, 0.0))
    return modes @ (-coeffs * omega * np.sin(omega * float(t)))


def continued_displacement(modes, eigvals, q0, qdot0, young, tau):
    omega = np.sqrt(np.maximum(float(young) * eigvals, 1e-300))
    q = q0 * np.cos(omega * float(tau)) + (qdot0 / omega) * np.sin(omega * float(tau))
    return modes @ q


def build_damage_response(healthy_basis, damaged_basis, coeffs, young, damage_time):
    u_damage = modal_displacement(healthy_basis.modes, healthy_basis.eigvals, coeffs, young, damage_time)
    v_damage = modal_velocity(healthy_basis.modes, healthy_basis.eigvals, coeffs, young, damage_time)
    q0 = damaged_basis.modes.T @ (damaged_basis.M @ u_damage)
    qdot0 = damaged_basis.modes.T @ (damaged_basis.M @ v_damage)

    def response(t):
        if float(t) <= float(damage_time):
            return modal_displacement(healthy_basis.modes, healthy_basis.eigvals, coeffs, young, float(t))
        return continued_displacement(
            damaged_basis.modes,
            damaged_basis.eigvals,
            q0,
            qdot0,
            young,
            float(t) - float(damage_time),
        )

    return response


def element_centroids(nodes, elements):
    return nodes[elements].mean(axis=1)


def damage_multipliers(nodes, elements, cfg):
    dmg = cfg["damage"]
    center = np.asarray(dmg["center"], dtype=float)
    rx = float(dmg["rx"])
    ry = float(dmg["ry"])
    cent = element_centroids(nodes, elements)
    score = ((cent[:, 0] - center[0]) / rx) ** 2 + ((cent[:, 1] - center[1]) / ry) ** 2
    damaged = score <= 1.0
    multipliers = np.ones(elements.shape[0], dtype=float)
    multipliers[damaged] = float(dmg["stiffness_ratio"])
    return multipliers, damaged


def make_sensor_nodes(nodes, holes, rng, n_sensors, damage=None):
    x = nodes[:, 0]
    y = nodes[:, 1]
    L = float(np.max(x))
    H = float(np.max(y))
    boundary = (x > 0.22 * L) & ((y < 0.08 * H) | (y > 0.92 * H) | (x > 0.82 * L))
    near_holes = np.zeros(nodes.shape[0], dtype=bool)
    for hole in holes:
        cx = float(hole["cx"])
        cy = float(hole["cy"])
        r = float(hole.get("radius", max(float(hole.get("rx", 0.0)), float(hole.get("ry", 0.0)))))
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        near_holes |= (dist > 1.05 * r) & (dist < 2.70 * r) & (x > 0.12 * L)
    interior = (x > 0.35 * L) & (x < 0.80 * L) & (y > 0.20 * H) & (y < 0.80 * H)
    candidates = np.where(boundary | near_holes | interior)[0]
    if candidates.size < n_sensors:
        candidates = np.where(x > 0.18 * L)[0]
    anchors = []
    if damage is not None:
        center = np.asarray(damage["center"], dtype=float)
        rx = float(damage["rx"])
        ry = float(damage["ry"])
        score = ((x - center[0]) / rx) ** 2 + ((y - center[1]) / ry) ** 2
        eligible = np.where((x > 0.12 * L) & np.isfinite(score))[0]
        anchors = eligible[np.argsort(score[eligible])[: max(6, int(n_sensors) // 4)]].tolist()
    anchors = list(dict.fromkeys(int(a) for a in anchors))
    remaining = np.setdiff1d(candidates, np.asarray(anchors, dtype=int), assume_unique=False)
    n_random = max(0, int(n_sensors) - len(anchors))
    chosen_random = rng.choice(remaining, size=n_random, replace=False).tolist()
    return np.sort(np.asarray(anchors + chosen_random, dtype=int))


def rows_for_sensor_nodes(basis, sensor_nodes, components):
    comp_index = {"ux": 0, "uy": 1}
    free_pos = {int(dof): i for i, dof in enumerate(basis.free_dofs)}
    rows = []
    row_nodes = []
    row_components = []
    for node in np.asarray(sensor_nodes, dtype=int):
        for comp in components:
            dof = 2 * int(node) + comp_index[str(comp)]
            if dof in free_pos:
                rows.append(free_pos[dof])
                row_nodes.append(int(node))
                row_components.append(str(comp))
    return np.asarray(rows, dtype=int), np.asarray(row_nodes, dtype=int), np.asarray(row_components)


def collect_sensor_data(response, times, sensor_rows, row_nodes, noise, rng):
    rows = []
    nodes = []
    ts = []
    clean = []
    for t in np.asarray(times, dtype=float):
        u = response(float(t))
        rows.extend(sensor_rows.tolist())
        nodes.extend(row_nodes.tolist())
        ts.extend([float(t)] * sensor_rows.size)
        clean.extend(u[sensor_rows].tolist())
    clean = np.asarray(clean, dtype=float)
    y = clean + float(noise) * rng.standard_normal(clean.shape)
    sigma = np.full(clean.shape, float(noise))
    return (
        np.asarray(rows, dtype=int),
        np.asarray(ts, dtype=float),
        y,
        sigma,
        clean,
        np.asarray(nodes, dtype=int),
    )


def solve_and_score(basis, young, u0, ic_sigma, lam_ridge, sensor_rows, sensor_t, sensor_y, sensor_sigma, gate=None):
    asm = WLSAssembler(basis.n_modes)
    asm.add(basis.feature_matrix(young, 0.0), u0, ic_sigma, tag="initial_displacement")
    asm.add_tikhonov(lam_ridge)
    post = asm.solve()
    loglik = 0.0
    updates = []
    for i in np.argsort(sensor_t):
        row = int(sensor_rows[i])
        t = float(sensor_t[i])
        a = basis.feature_rows([row], young, t).ravel()
        res = rank1_update(post, a, float(sensor_y[i]), float(sensor_sigma[i]), gate=gate)
        loglik += res.log_pred
        updates.append({"row": row, "t": t, "z": res.z, "nu": res.nu, "s2": res.s2, "accepted": res.accepted})
    return post, float(loglik), updates


def profile_young(basis, u0, ic_sigma, lam_ridge, sensor_rows, sensor_t, sensor_y, sensor_sigma, cfg):
    lo, hi = map(float, cfg["calibration"]["bounds"])
    n_grid = int(cfg["calibration"]["n_grid"])
    n_fine = int(cfg["calibration"].get("n_fine", 401))

    def ll_at(young):
        _, ll, _ = solve_and_score(
            basis, float(young), u0, ic_sigma, lam_ridge, sensor_rows, sensor_t, sensor_y, sensor_sigma
        )
        return ll

    grid = np.linspace(lo, hi, n_grid)
    ll_grid = np.array([ll_at(v) for v in grid])
    j = int(np.argmax(ll_grid))
    a = float(grid[max(0, j - 1)])
    b = float(grid[min(grid.size - 1, j + 1)])
    if a == b:
        young_hat = float(grid[j])
        ll_max = float(ll_grid[j])
    else:
        opt = minimize_scalar(lambda v: -ll_at(v), bounds=(a, b), method="bounded", options={"xatol": 1e-6})
        young_hat = float(opt.x)
        ll_max = float(-opt.fun)
    fine = np.linspace(lo, hi, n_fine)
    ll_fine = np.array([ll_at(v) for v in fine])
    threshold = ll_max - 1.9207
    ok = np.where(ll_fine >= threshold)[0]
    ci = (young_hat, young_hat) if ok.size == 0 else (float(fine[ok[0]]), float(fine[ok[-1]]))
    return {
        "young_hat": young_hat,
        "loglik_max": ll_max,
        "ci95": ci,
        "grid": grid,
        "ll_grid": ll_grid,
        "fine": fine,
        "ll_fine": ll_fine,
    }


def field_scores(post, basis, young_hat, truth_response, query_times, nominal):
    zs = []
    sds = []
    losses = []
    rel_by_time = {}
    final = None
    for t in query_times:
        Phi = basis.feature_matrix(young_hat, float(t))
        mean, var = post.predict(Phi)
        truth = truth_response(float(t))
        var = np.maximum(var, 1e-12)
        z = (truth - mean) / np.sqrt(var)
        zs.append(z)
        sds.append(np.sqrt(var))
        losses.append(0.5 * np.log(2.0 * np.pi * var) + 0.5 * (truth - mean) ** 2 / var)
        rel_by_time[str(t)] = float(np.linalg.norm(mean - truth) / np.linalg.norm(truth))
        final = (float(t), truth, mean, np.sqrt(var))
    z_all = np.concatenate(zs)
    return {
        "coverage95": float(np.mean(np.abs(z_all) <= norm.ppf(0.5 + nominal / 2.0))),
        "reliability": reliability_report(z_all, np.concatenate(sds)),
        "nlpd": float(np.mean(np.concatenate(losses))),
        "rel_L2": rel_by_time,
        "rel_L2_final": float(rel_by_time[str(query_times[-1])]),
        "last": final,
    }


def mixture_field_scores(cal, basis, u0, ic_sigma, lam_ridge, rows, ts, y, sigma, truth_response, query_times, nominal):
    fine = np.asarray(cal["fine"], dtype=float)
    ll = np.asarray(cal["ll_fine"], dtype=float)
    mask = ll > float(cal["loglik_max"]) - 8.0
    support = fine[mask]
    support_ll = ll[mask]
    if support.size > 70:
        step = int(np.ceil(support.size / 70))
        support = support[::step]
        support_ll = support_ll[::step]
    weights = np.exp(support_ll - np.max(support_ll))
    weights = weights / np.sum(weights)
    all_truth = np.concatenate([truth_response(float(t)) for t in query_times])
    means = []
    variances = []
    for young in support:
        post, _, _ = solve_and_score(basis, float(young), u0, ic_sigma, lam_ridge, rows, ts, y, sigma)
        parts_m = []
        parts_v = []
        for t in query_times:
            mean, var = post.predict(basis.feature_matrix(float(young), float(t)))
            parts_m.append(mean)
            parts_v.append(var)
        means.append(np.concatenate(parts_m))
        variances.append(np.concatenate(parts_v))
    means = np.asarray(means)
    variances = np.asarray(variances)
    mix_mean = np.sum(weights[:, None] * means, axis=0)
    mix_second = np.sum(weights[:, None] * (variances + means**2), axis=0)
    mix_var = np.maximum(mix_second - mix_mean**2, 1e-12)
    z = (all_truth - mix_mean) / np.sqrt(mix_var)
    start = (len(query_times) - 1) * basis.n_free
    stop = len(query_times) * basis.n_free
    return {
        "coverage95": float(np.mean(np.abs(z) <= norm.ppf(0.5 + nominal / 2.0))),
        "reliability": reliability_report(z, np.sqrt(mix_var)),
        "nlpd": float(np.mean(0.5 * np.log(2.0 * np.pi * mix_var) + 0.5 * (all_truth - mix_mean) ** 2 / mix_var)),
        "rel_L2_pooled": float(np.linalg.norm(mix_mean - all_truth) / np.linalg.norm(all_truth)),
        "rel_L2_final": float(np.linalg.norm(mix_mean[start:stop] - all_truth[start:stop]) / np.linalg.norm(all_truth[start:stop])),
        "young_support": [float(support[0]), float(support[-1])],
        "n_young_support": int(support.size),
        "last": (float(query_times[-1]), all_truth[start:stop], mix_mean[start:stop], np.sqrt(mix_var[start:stop])),
    }


def clone_posterior(post):
    R = None if post.R is None else post.R.copy()
    return GaussianPosterior(mu=post.mu.copy(), Sigma=post.Sigma.copy(), R=R)


def damage_monitoring(basis, young_hat, healthy_post, rows, ts, y, sigma, row_nodes, cfg):
    post = clone_posterior(healthy_post)
    mon = cfg["monitoring"]
    damage_time = float(cfg["damage"]["time"])
    gate = float(mon["gate"])
    updates = []
    ordered = np.argsort(ts)
    for i in ordered:
        row = int(rows[i])
        t_i = float(ts[i])
        a = basis.feature_rows([row], young_hat, t_i).ravel()
        update_model = t_i < damage_time
        res = rank1_update(post, a, float(y[i]), float(sigma[i]), gate=gate, in_place=update_model)
        updates.append(
            {
                "row": row,
                "node": int(row_nodes[i]),
                "t": t_i,
                "z": res.z,
                "nu": res.nu,
                "s2": res.s2,
                "accepted": res.accepted,
            }
        )
    t = np.array([u["t"] for u in updates])
    z = np.array([u["z"] for u in updates])
    nodes = np.array([u["node"] for u in updates], dtype=int)
    accepted = np.array([u["accepted"] for u in updates], dtype=bool)
    pre = t < damage_time
    post_damage = t >= damage_time
    detected = np.abs(z) > gate
    post_times = np.unique(t[post_damage])
    burst_detected = np.array([np.any(detected[(t == tt) & post_damage]) for tt in post_times], dtype=bool)
    if np.any(burst_detected):
        first_detection_time = float(post_times[int(np.argmax(burst_detected))])
        first_detection_delay = float(first_detection_time - damage_time)
    else:
        first_detection_time = None
        first_detection_delay = None
    loc_mask = (t >= damage_time) & (t <= damage_time + float(mon["localization_window"]))
    unique_nodes = np.unique(nodes[loc_mask])
    if unique_nodes.size:
        scores = np.array([np.mean(np.abs(z[loc_mask & (nodes == node)])) for node in unique_nodes])
        best_node = int(unique_nodes[int(np.argmax(scores))])
        best_score = float(np.max(scores))
    else:
        scores = np.array([], dtype=float)
        best_node = int(nodes[int(np.argmax(np.abs(z)))])
        best_score = float(np.max(np.abs(z)))
    center = np.asarray(cfg["damage"]["center"], dtype=float)
    best_xy = basis.nodes[best_node]
    plate_diag = float(np.linalg.norm(np.ptp(basis.nodes, axis=0)))
    loc_dist = float(np.linalg.norm(best_xy - center))
    return {
        "times": t,
        "z": z,
        "row_nodes": nodes,
        "accepted": accepted,
        "damage_time": damage_time,
        "false_alarm_rate": float(np.mean(detected[pre])) if np.any(pre) else 0.0,
        "detection_rate": float(np.mean(detected[post_damage])) if np.any(post_damage) else 0.0,
        "event_time_detection_rate": float(np.mean(burst_detected)) if burst_detected.size else 0.0,
        "first_detection_time": first_detection_time,
        "first_detection_delay": first_detection_delay,
        "max_abs_z_pre": float(np.max(np.abs(z[pre]))) if np.any(pre) else 0.0,
        "max_abs_z_post": float(np.max(np.abs(z[post_damage]))) if np.any(post_damage) else 0.0,
        "accepted_fraction_post": float(np.mean(accepted[post_damage])) if np.any(post_damage) else 0.0,
        "best_localization_node": best_node,
        "best_localization_score": best_score,
        "localization_distance": loc_dist,
        "localization_distance_normalized": float(loc_dist / plate_diag),
    }


def expand_to_full(basis, reduced):
    full = np.full(2 * basis.nodes.shape[0], np.nan)
    full[basis.free_dofs] = reduced
    return full.reshape((-1, 2))


def setup_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times"],
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{txfonts}",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )


def _add_arrow_axes(ax):
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    arrowprops = {
        "arrowstyle": "-|>",
        "color": "0.05",
        "lw": 0.70,
        "mutation_scale": 7.0,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    ax.annotate(
        "",
        xy=(1.018, 0.0),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )
    ax.annotate(
        "",
        xy=(0.0, 1.018),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=arrowprops,
        annotation_clip=False,
    )


def plot_calibration(figdir, cal, young_true):
    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    ax.plot(cal["fine"], cal["ll_fine"], lw=1.4, color="#0072B2")
    ax.plot(cal["grid"], cal["ll_grid"], "o", ms=3.0, color="#0072B2", alpha=0.45)
    ax.axvline(cal["young_hat"], color="#D55E00", ls="--", lw=1.0, label=fr"$\hat E={cal['young_hat']:.3f}$")
    ax.axvline(young_true, color="0.1", ls=":", lw=1.1, label=fr"$E_{{\mathrm{{true}}}}$={young_true:g}")
    ax.axvspan(cal["ci95"][0], cal["ci95"][1], color="#D55E00", alpha=0.16, label="95% CI")
    ax.set_xlabel(r"$E$ (Young-modulus multiplier)")
    ax.set_ylabel("prequential log-likelihood")
    clean_axis(ax, grid=True)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, figdir, "F1_complex_calibration.png")
    plt.close(fig)


def plot_field(figdir, basis, truth, mean, std, sensor_nodes, scale):
    disp_truth = expand_to_full(basis, truth)
    disp_mean = expand_to_full(basis, mean)
    std_full = expand_to_full(basis, np.column_stack([std[0::2], std[1::2]]).ravel())
    mag_truth = np.linalg.norm(disp_truth, axis=1)
    mag_mean = np.linalg.norm(disp_mean, axis=1)
    std_mag = np.linalg.norm(std_full, axis=1)
    panels = [
        (mag_truth, disp_truth, "truth", r"$|u|$"),
        (mag_mean, disp_mean, "posterior mean", r"$|u|$"),
        (std_mag, np.zeros_like(disp_mean), "posterior std", r"std$(|u|)$"),
    ]
    x = basis.nodes[:, 0]
    y = basis.nodes[:, 1]
    fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.55))
    for ax, (val, disp, title, cbar_label) in zip(axes, panels):
        xd = x + scale * np.nan_to_num(disp[:, 0])
        yd = y + scale * np.nan_to_num(disp[:, 1])
        im = ax.tripcolor(xd, yd, basis.elements, val, shading="gouraud", cmap="viridis")
        ax.triplot(xd, yd, basis.elements, color="k", lw=0.10, alpha=0.18)
        ax.scatter(x[sensor_nodes], y[sensor_nodes], s=7, c="#56B4E9", edgecolors="k", linewidths=0.20)
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        add_colorbar(fig, im, ax, cbar_label, fraction=0.050, pad=0.02)
    label_panels(axes)
    fig.tight_layout(w_pad=0.25)
    save_figure(fig, figdir, "F2_complex_field.png")
    plt.close(fig)


def plot_monitoring(figdir, basis, monitor, cfg):
    fig_text_size = 11
    a15_style = {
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
    previous_rc = plt.rcParams.copy()
    plt.rcParams.update(a15_style)
    t = monitor["times"]
    z = monitor["z"]
    nodes = monitor["row_nodes"]
    damage_time = float(monitor["damage_time"])
    loc_window = float(cfg["monitoring"]["localization_window"])
    loc_mask = (t >= damage_time) & (t <= damage_time + loc_window)
    unique_nodes = np.unique(nodes[loc_mask])
    scores = np.zeros(unique_nodes.size, dtype=float)
    for i, node in enumerate(unique_nodes):
        scores[i] = np.mean(np.abs(z[loc_mask & (nodes == node)]))
    x = basis.nodes[:, 0]
    y = basis.nodes[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.85), gridspec_kw={"width_ratios": [1.08, 1.12]}, constrained_layout=True)
    fig.set_constrained_layout_pads(wspace=0.12)
    ax = axes[0]
    sc = ax.scatter(t, z, s=8.2, c=np.abs(z), cmap="magma", edgecolors="none")
    ax.axhline(3.0, color="0.15", ls="--", lw=0.95, label=r"$\pm 3$ gate")
    ax.axhline(-3.0, color="0.15", ls="--", lw=0.95)
    y_data_low = min(-3.6, float(np.nanmin(z)) - 0.5)
    y_data_high = max(3.6, float(np.nanmax(z)) + 0.5)
    ax.vlines(damage_time, y_data_low, y_data_high, color=OKABE_ITO["vermillion"], ls=":", lw=1.05, label="damage time")
    if t.size:
        t_span = max(float(np.nanmax(t) - np.nanmin(t)), 1e-6)
        ax.set_xlim(float(np.nanmin(t)) - 0.03 * t_span, float(np.nanmax(t)) + 0.03 * t_span)
    ax.set_ylim(y_data_low, y_data_high + 2.4)
    ax.locator_params(axis="x", nbins=5)
    ax.locator_params(axis="y", nbins=5)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"standardised innovation $z$")
    clean_axis(ax, grid=False)
    _add_arrow_axes(ax)
    ax.legend(
        loc="upper left",
        frameon=False,
        handlelength=1.45,
        handletextpad=0.45,
        labelspacing=0.25,
        borderaxespad=0.15,
    )
    cb = add_colorbar(fig, sc, ax, r"$|z|$", fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=fig_text_size, length=2.5, width=0.5)
    cb.set_label(r"$|z|$", fontsize=fig_text_size)
    ax = axes[1]
    ax.triplot(x, y, basis.elements, color="0.80", lw=0.12)
    ax.set_title(r"spatial aggregate $\overline{|z|}$")
    sc2 = None
    if unique_nodes.size:
        sc2 = ax.scatter(x[unique_nodes], y[unique_nodes], c=scores, s=22, cmap="magma", edgecolors="k", linewidths=0.25)
        divider = make_axes_locatable(ax)
        cax2 = divider.append_axes("bottom", size="7%", pad=0.36)
        cb2 = fig.colorbar(sc2, cax=cax2, orientation="horizontal")
        cb2.ax.tick_params(labelsize=fig_text_size, length=2.5, width=0.5)
    best = int(monitor["best_localization_node"])
    ax.scatter([x[best]], [y[best]], marker="x", s=42, c=OKABE_ITO["green"], linewidths=1.35)
    dmg = cfg["damage"]
    patch = Ellipse(
        xy=tuple(dmg["center"]),
        width=2.0 * float(dmg["rx"]),
        height=2.0 * float(dmg["ry"]),
        facecolor="none",
        edgecolor=OKABE_ITO["vermillion"],
        lw=1.2,
        ls="--",
    )
    ax.add_patch(patch)
    ax.set_aspect("equal", adjustable="box", anchor=(0.5, 0.73))
    x_span = float(np.nanmax(x) - np.nanmin(x))
    y_span = float(np.nanmax(y) - np.nanmin(y))
    ax.set_xlim(float(np.nanmin(x)) - 0.015 * x_span, float(np.nanmax(x)) + 0.015 * x_span)
    ax.set_ylim(float(np.nanmin(y)) - 0.015 * y_span, float(np.nanmax(y)) + 0.015 * y_span)
    ax.set_xlabel(r"$x$", labelpad=1.0)
    ax.set_ylabel(r"$y$")
    ax.locator_params(axis="x", nbins=5)
    ax.locator_params(axis="y", nbins=4)
    clean_axis(ax, grid=False)
    save_figure(fig, figdir, "F3_complex_monitoring.png")
    plt.close(fig)
    plt.rcParams.update(previous_rc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = set_seed(int(cfg["seed"]))
    setup_plot_style()
    out = os.path.join(_ROOT, cfg.get("output_dir", "results/e7_complex_mechanics"))
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)
    t0 = time.time()

    mesh_cfg = cfg["mesh"]
    holes = mesh_cfg["holes"]
    nodes, elements = structured_plate_with_holes_mesh(
        int(mesh_cfg["nx"]),
        int(mesh_cfg["ny"]),
        float(mesh_cfg["length"]),
        float(mesh_cfg["height"]),
        holes,
    )
    truth_modes = int(cfg["engine"]["truth_modes"])
    full_healthy = build_elastic_basis_from_mesh(
        nodes,
        elements,
        nu=float(cfg["material"]["nu"]),
        n_modes=truth_modes,
        thickness=float(cfg["material"].get("thickness", 1.0)),
        density=float(cfg["material"].get("density", 1.0)),
    )
    basis = slice_basis(full_healthy, int(cfg["engine"]["M"]))
    damage_scale, damaged_elements = damage_multipliers(nodes, elements, cfg)
    full_damaged = build_elastic_basis_from_mesh(
        nodes,
        elements,
        nu=float(cfg["material"]["nu"]),
        n_modes=truth_modes,
        thickness=float(cfg["material"].get("thickness", 1.0)),
        density=float(cfg["material"].get("density", 1.0)),
        element_stiffness=damage_scale,
    )

    coeffs_truth = pad_coeffs(cfg["problem"]["modal_coeffs"], truth_modes)
    young_true = float(cfg["material"]["young_true"])
    healthy_response = lambda t: modal_displacement(full_healthy.modes, full_healthy.eigvals, coeffs_truth, young_true, t)
    damaged_response = build_damage_response(
        full_healthy, full_damaged, coeffs_truth, young_true, float(cfg["damage"]["time"])
    )
    u0_exact = healthy_response(0.0)
    # See the note in run_e6.py: the initial-condition rows are declared with
    # standard deviation ic_sigma, so the supplied state estimate must carry it.
    u0 = u0_exact + rng.normal(0.0, float(cfg["engine"]["ic_sigma"]), u0_exact.shape)

    components = cfg["sensors"].get("components", [cfg["sensors"].get("component", "uy")])
    sensor_nodes = make_sensor_nodes(nodes, holes, rng, int(cfg["sensors"]["n_sensors"]), cfg["damage"])
    sensor_rows, row_nodes, row_components = rows_for_sensor_nodes(basis, sensor_nodes, components)
    rows, ts, y, sigma, _, obs_nodes = collect_sensor_data(
        healthy_response,
        cfg["sensors"]["commissioning_times"],
        sensor_rows,
        row_nodes,
        float(cfg["sensors"]["noise"]),
        rng,
    )

    cal = profile_young(
        basis,
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        rows,
        ts,
        y,
        sigma,
        cfg,
    )
    post, loglik, updates = solve_and_score(
        basis,
        cal["young_hat"],
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        rows,
        ts,
        y,
        sigma,
    )
    fixed = field_scores(
        post,
        basis,
        cal["young_hat"],
        healthy_response,
        cfg["uq"]["query_times"],
        float(cfg["uq"]["coverage_nominal"]),
    )
    fixed.pop("last", None)
    mixture = mixture_field_scores(
        cal,
        basis,
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        rows,
        ts,
        y,
        sigma,
        healthy_response,
        cfg["uq"]["query_times"],
        float(cfg["uq"]["coverage_nominal"]),
    )
    t_final, truth_final, mean_final, std_final = mixture.pop("last")

    mon_rows, mon_ts, mon_y, mon_sigma, _, mon_nodes = collect_sensor_data(
        damaged_response,
        cfg["monitoring"]["times"],
        sensor_rows,
        row_nodes,
        float(cfg["sensors"]["noise"]),
        rng,
    )
    monitor = damage_monitoring(
        basis,
        cal["young_hat"],
        post,
        mon_rows,
        mon_ts,
        mon_y,
        mon_sigma,
        mon_nodes,
        cfg,
    )

    plot_calibration(figdir, cal, young_true)
    plot_field(figdir, basis, truth_final, mean_final, std_final, sensor_nodes, float(cfg["figures"]["deformation_scale"]))
    plot_monitoring(figdir, basis, monitor, cfg)

    z = np.array([u["z"] for u in updates])
    metrics = {
        "name": cfg["name"],
        "mesh": {
            "nodes": int(nodes.shape[0]),
            "elements": int(elements.shape[0]),
            "free_dofs": int(basis.n_free),
            "modes": int(basis.n_modes),
            "truth_modes": int(truth_modes),
            "hole_count": int(len(holes)),
            "damaged_elements": int(np.sum(damaged_elements)),
        },
        "calibration": {
            "young_true": young_true,
            "young_hat": float(cal["young_hat"]),
            "ci95": [float(cal["ci95"][0]), float(cal["ci95"][1])],
            "truth_in_ci": bool(cal["ci95"][0] <= young_true <= cal["ci95"][1]),
            "loglik": float(loglik),
        },
        "field": {
            "fixed_young": fixed,
            "young_marginalized": mixture,
        },
        "innovation": {
            "mean": float(np.mean(z)),
            "std": float(np.std(z)),
            "n": int(z.size),
        },
        "monitoring": {
            "damage_time": float(monitor["damage_time"]),
            "stiffness_ratio": float(cfg["damage"]["stiffness_ratio"]),
            "detection_rate": float(monitor["detection_rate"]),
            "event_time_detection_rate": float(monitor["event_time_detection_rate"]),
            "first_detection_delay": monitor["first_detection_delay"],
            "false_alarm_rate": float(monitor["false_alarm_rate"]),
            "max_abs_z_pre": float(monitor["max_abs_z_pre"]),
            "max_abs_z_post": float(monitor["max_abs_z_post"]),
            "accepted_fraction_post": float(monitor["accepted_fraction_post"]),
            "localization_distance": float(monitor["localization_distance"]),
            "localization_distance_normalized": float(monitor["localization_distance_normalized"]),
            "best_localization_score": float(monitor["best_localization_score"]),
        },
        "conditioning": {
            "posterior_condition": float(post.condition_number()),
            "first_eigenvalues": basis.eigvals[:8].tolist(),
        },
        "sensors": {
            "n_nodes": int(sensor_nodes.size),
            "n_dofs": int(sensor_rows.size),
            "components": list(map(str, components)),
            "n_commissioning_observations": int(y.size),
            "noise": float(cfg["sensors"]["noise"]),
        },
        "runtime_s": float(time.time() - t0),
    }
    path = write_metrics(os.path.join(out, "metrics.json"), metrics, config=cfg, seed=int(cfg["seed"]), config_hash=config_hash(cfg))
    print("=" * 72)
    print("E7 COMPLEX FEM MECHANICS DIGITAL TWIN")
    print(
        f"  nodes={nodes.shape[0]} elements={elements.shape[0]} free_dofs={basis.n_free} "
        f"modes={basis.n_modes}/{truth_modes}"
    )
    print(
        f"  E_hat={cal['young_hat']:.5f} CI95={tuple(round(v, 5) for v in cal['ci95'])} "
        f"truth_in_CI={metrics['calibration']['truth_in_ci']}"
    )
    print(
        f"  E-marginalized: rel_L2_final={mixture['rel_L2_final']:.4e} "
        f"coverage95={mixture['coverage95']:.3f} NLPD={mixture['nlpd']:.3f}"
    )
    print(
        f"  local damage: detect={monitor['detection_rate']:.3f} FAR={monitor['false_alarm_rate']:.3f} "
        f"time-detect={monitor['event_time_detection_rate']:.3f} "
        f"max|z|post={monitor['max_abs_z_post']:.1f} loc_dist={monitor['localization_distance']:.3f}"
    )
    print(f"  innovation mean/std={metrics['innovation']['mean']:+.3f}/{metrics['innovation']['std']:.3f}")
    print(f"  damaged elements={int(np.sum(damaged_elements))} metrics -> {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
