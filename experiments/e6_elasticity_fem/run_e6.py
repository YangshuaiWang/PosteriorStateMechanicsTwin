#!/usr/bin/env python
"""E6: FEM linear-elastic cantilever twin with operator-adapted modes.

This experiment is the CMAME-facing mechanics/FEM upgrade. It uses a plane-stress
triangular finite-element cantilever, takes its lowest vibration modes as an
operator-adapted feature basis, calibrates an effective Young's modulus from
sparse displacement sensors, reports full-field displacement UQ, and detects a
global stiffness-loss event through the same standardised innovation statistic.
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
from scipy.stats import norm

from rfmdt.assimilation import WLSAssembler, rank1_update
from rfmdt.features.fem_elasticity import build_cantilever_basis, modal_displacement
from rfmdt.figure_style import OKABE_ITO, add_colorbar, clean_axis, label_panels, save_figure
from rfmdt.utils import config_hash, load_config, reliability_report, set_seed, write_metrics


def pad_coeffs(raw, n):
    c = np.zeros(n, dtype=float)
    raw = np.asarray(raw, dtype=float)
    c[: min(n, raw.size)] = raw[: min(n, raw.size)]
    return c


def make_sensor_nodes(nodes, rng, n_sensors):
    """Choose free-side/top/bottom nodes so sparse sensors see bending modes."""
    x = nodes[:, 0]
    y = nodes[:, 1]
    L = float(np.max(x))
    H = float(np.max(y))
    mask = (x > 0.28 * L) & ((np.isclose(y, H)) | (np.isclose(y, 0.0)) | (x > 0.76 * L))
    candidates = np.where(mask)[0]
    if candidates.size < n_sensors:
        candidates = np.where(x > 0.20 * L)[0]
    chosen = np.sort(rng.choice(candidates, size=n_sensors, replace=False))
    return chosen


def collect_sensor_data(basis, coeffs, young, times, sensor_rows, noise, rng, damage=None):
    idx, tt = np.meshgrid(sensor_rows, np.asarray(times, dtype=float), indexing="ij")
    flat_rows = idx.ravel().astype(int)
    flat_t = tt.ravel().astype(float)
    clean = []
    for row, t in zip(flat_rows, flat_t):
        if damage is None:
            u = modal_displacement(basis.modes, basis.eigvals, coeffs, young, float(t))
        else:
            u = modal_displacement(
                basis.modes,
                basis.eigvals,
                coeffs,
                young,
                float(t),
                damage_ratio=float(damage["ratio"]),
                damage_time=float(damage["time"]),
            )
        clean.append(float(u[row]))
    clean = np.asarray(clean)
    y = clean + float(noise) * rng.standard_normal(clean.shape)
    sigma = np.full_like(y, float(noise))
    return flat_rows, flat_t, y, sigma, clean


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


def profile_young(basis, u0, ic_sigma, lam_ridge, sensor_rows, sensor_t, sensor_y, sensor_sigma, bounds, n_grid):
    lo, hi = map(float, bounds)

    def ll_at(young):
        _, ll, _ = solve_and_score(
            basis, float(young), u0, ic_sigma, lam_ridge, sensor_rows, sensor_t, sensor_y, sensor_sigma
        )
        return ll

    grid = np.linspace(lo, hi, int(n_grid))
    ll_grid = np.array([ll_at(v) for v in grid])
    j = int(np.argmax(ll_grid))
    a = grid[max(0, j - 1)]
    b = grid[min(grid.size - 1, j + 1)]
    opt = minimize_scalar(lambda v: -ll_at(v), bounds=(a, b), method="bounded", options={"xatol": 1e-6})
    young_hat = float(opt.x)
    ll_max = float(-opt.fun)
    fine = np.linspace(lo, hi, 601)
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


def field_scores(post, basis, young_hat, coeffs, young_true, query_times, nominal):
    zs = []
    sds = []
    losses = []
    rel_by_time = {}
    final = None
    for t in query_times:
        Phi = basis.feature_matrix(young_hat, float(t))
        mean, var = post.predict(Phi)
        truth = modal_displacement(basis.modes, basis.eigvals, coeffs, young_true, float(t))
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


def mixture_field_scores(cal, basis, u0, ic_sigma, lam_ridge, rows, ts, y, sigma, coeffs, young_true, query_times, nominal):
    fine = np.asarray(cal["fine"], dtype=float)
    ll = np.asarray(cal["ll_fine"], dtype=float)
    mask = ll > float(cal["loglik_max"]) - 8.0
    support = fine[mask]
    support_ll = ll[mask]
    if support.size > 80:
        step = int(np.ceil(support.size / 80))
        support = support[::step]
        support_ll = support_ll[::step]
    weights = np.exp(support_ll - np.max(support_ll))
    weights = weights / np.sum(weights)

    all_truth = np.concatenate(
        [modal_displacement(basis.modes, basis.eigvals, coeffs, young_true, float(t)) for t in query_times]
    )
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
    mean_last = mix_mean[start:stop]
    std_last = np.sqrt(mix_var[start:stop])
    truth_last = all_truth[start:stop]
    return {
        "coverage95": float(np.mean(np.abs(z) <= norm.ppf(0.5 + nominal / 2.0))),
        "reliability": reliability_report(z, np.sqrt(mix_var)),
        "nlpd": float(np.mean(0.5 * np.log(2.0 * np.pi * mix_var) + 0.5 * (all_truth - mix_mean) ** 2 / mix_var)),
        "rel_L2_pooled": float(np.linalg.norm(mix_mean - all_truth) / np.linalg.norm(all_truth)),
        "rel_L2_final": float(np.linalg.norm(mean_last - truth_last) / np.linalg.norm(truth_last)),
        "young_support": [float(support[0]), float(support[-1])],
        "n_young_support": int(support.size),
        "last": (float(query_times[-1]), truth_last, mean_last, std_last),
    }


def damage_monitoring(basis, young_hat, u0, ic_sigma, lam_ridge, coeffs, young_true, sensor_rows, cfg, rng):
    noise = float(cfg["sensors"]["noise"])
    mon = cfg["monitoring"]
    times = np.asarray(mon["times"], dtype=float)
    damage = {"time": float(mon["damage_time"]), "ratio": float(mon["damage_ratio"])}
    rows, ts, y, sigma, _ = collect_sensor_data(basis, coeffs, young_true, times, sensor_rows, noise, rng, damage=damage)
    post, _, _ = solve_and_score(
        basis,
        young_hat,
        u0,
        ic_sigma,
        lam_ridge,
        np.array([], dtype=int),
        np.array([], dtype=float),
        np.array([], dtype=float),
        np.array([], dtype=float),
        gate=float(mon["gate"]),
    )
    updates = []
    for i in np.argsort(ts):
        row = int(rows[i])
        t_i = float(ts[i])
        a = basis.feature_rows([row], young_hat, t_i).ravel()
        # Before a model-departure time, normal data may update the posterior. After
        # the event, we score/gate against the frozen healthy twin so suspicious
        # data do not silently re-train the reference model.
        update_model = t_i < damage["time"]
        res = rank1_update(
            post,
            a,
            float(y[i]),
            float(sigma[i]),
            gate=float(mon["gate"]),
            in_place=update_model,
        )
        updates.append({"row": row, "t": t_i, "z": res.z, "nu": res.nu, "s2": res.s2, "accepted": res.accepted})
    z = np.array([u["z"] for u in updates])
    t = np.array([u["t"] for u in updates])
    accepted = np.array([u["accepted"] for u in updates], dtype=bool)
    pre = t < damage["time"]
    post_damage = t >= damage["time"]
    detected = np.abs(z) > float(mon["gate"])
    return {
        "times": t,
        "z": z,
        "accepted": accepted,
        "damage_time": damage["time"],
        "damage_ratio": damage["ratio"],
        "false_alarm_rate": float(np.mean(detected[pre])) if np.any(pre) else 0.0,
        "detection_rate": float(np.mean(detected[post_damage])) if np.any(post_damage) else 0.0,
        "max_abs_z_pre": float(np.max(np.abs(z[pre]))) if np.any(pre) else 0.0,
        "max_abs_z_post": float(np.max(np.abs(z[post_damage]))) if np.any(post_damage) else 0.0,
        "accepted_fraction_post": float(np.mean(accepted[post_damage])) if np.any(post_damage) else 0.0,
    }


def expand_to_full(basis, reduced):
    full = np.full(2 * basis.nodes.shape[0], np.nan)
    full[basis.free_dofs] = reduced
    return full.reshape((-1, 2))


def plot_calibration(figdir, cal, young_true):
    fig, ax = plt.subplots(figsize=(3.54, 2.65))
    ax.plot(cal["fine"], cal["ll_fine"], lw=1.35, color=OKABE_ITO["blue"])
    ax.plot(cal["grid"], cal["ll_grid"], "o", ms=3.0, color=OKABE_ITO["blue"], alpha=0.45)
    ax.axvline(cal["young_hat"], color=OKABE_ITO["vermillion"], ls="--", lw=1.0, label=fr"$\hat E={cal['young_hat']:.3f}$")
    ax.axvline(young_true, color="0.1", ls=":", lw=1.0, label=fr"$E_{{\mathrm{{true}}}}$={young_true:g}")
    ax.axvspan(cal["ci95"][0], cal["ci95"][1], color=OKABE_ITO["vermillion"], alpha=0.16, label="95% CI")
    ax.set_xlabel(r"$E$ (Young-modulus multiplier)")
    ax.set_ylabel("prequential log-likelihood")
    clean_axis(ax, grid=True)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, figdir, "F1_elasticity_calibration.png")
    plt.close(fig)


def plot_field(figdir, basis, truth, mean, std, sensor_nodes, scale):
    disp_truth = expand_to_full(basis, truth)
    disp_mean = expand_to_full(basis, mean)
    std_full = expand_to_full(basis, np.column_stack([std[0::2], std[1::2]]).ravel())
    mag_truth = np.linalg.norm(disp_truth, axis=1)
    mag_mean = np.linalg.norm(disp_mean, axis=1)
    std_mag = np.linalg.norm(std_full, axis=1)
    tri = basis.elements
    x = basis.nodes[:, 0]
    y = basis.nodes[:, 1]
    panels = [
        (mag_truth, disp_truth, "truth", r"$|u|$"),
        (mag_mean, disp_mean, "posterior mean", r"$|u|$"),
        (std_mag, np.zeros_like(disp_mean), "posterior std", r"std$(|u|)$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.45))
    for ax, (val, disp, title, cbar_label) in zip(axes, panels):
        xd = x + scale * np.nan_to_num(disp[:, 0])
        yd = y + scale * np.nan_to_num(disp[:, 1])
        im = ax.tripcolor(xd, yd, tri, val, shading="gouraud", cmap="viridis")
        ax.triplot(xd, yd, tri, color="0.15", lw=0.12, alpha=0.22)
        ax.scatter(x[sensor_nodes], y[sensor_nodes], s=10, c=OKABE_ITO["sky"], edgecolors="k", linewidths=0.22)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        add_colorbar(fig, im, ax, cbar_label, fraction=0.050, pad=0.02)
    label_panels(axes)
    fig.tight_layout(w_pad=0.25)
    save_figure(fig, figdir, "F2_elasticity_field.png")
    plt.close(fig)


def plot_monitoring(figdir, monitor):
    fig, ax = plt.subplots(figsize=(3.54, 2.35))
    t = monitor["times"]
    z = monitor["z"]
    sc = ax.scatter(t, z, s=13, c=np.abs(z), cmap="magma", edgecolors="none")
    ax.axhline(3, color="0.15", ls="--", lw=0.8)
    ax.axhline(-3, color="0.15", ls="--", lw=0.8)
    ax.axvline(monitor["damage_time"], color=OKABE_ITO["vermillion"], ls=":", lw=1.1, label="stiffness loss")
    ax.set_xlabel("time")
    ax.set_ylabel(r"standardised innovation $z$")
    clean_axis(ax, grid=True)
    add_colorbar(fig, sc, ax, r"$|z|$", fraction=0.045, pad=0.03)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, figdir, "F3_elasticity_monitoring.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = set_seed(int(cfg["seed"]))
    out = os.path.join(_ROOT, cfg.get("output_dir", "results/e6_elasticity_fem"))
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    t0 = time.time()
    basis = build_cantilever_basis(
        nx=int(cfg["mesh"]["nx"]),
        ny=int(cfg["mesh"]["ny"]),
        length=float(cfg["mesh"]["length"]),
        height=float(cfg["mesh"]["height"]),
        nu=float(cfg["material"]["nu"]),
        n_modes=int(cfg["engine"]["M"]),
        thickness=float(cfg["material"].get("thickness", 1.0)),
        density=float(cfg["material"].get("density", 1.0)),
    )
    coeffs = pad_coeffs(cfg["problem"]["modal_coeffs"], basis.n_modes)
    young_true = float(cfg["material"]["young_true"])
    u0_exact = modal_displacement(basis.modes, basis.eigvals, coeffs, young_true, 0.0)
    # The initial-displacement rows are declared with standard deviation ic_sigma,
    # so the twin must be given a state estimate that actually carries that error.
    # Feeding the exact initial state while claiming ic_sigma uncertainty would make
    # the posterior conservative by construction and saturate the coverage count.
    u0 = u0_exact + rng.normal(0.0, float(cfg["engine"]["ic_sigma"]), u0_exact.shape)

    sensor_nodes = make_sensor_nodes(basis.nodes, rng, int(cfg["sensors"]["n_sensors"]))
    sensor_rows = basis.free_rows_for_nodes(sensor_nodes, component=cfg["sensors"].get("component", "uy"))
    rows, ts, y, sigma, _ = collect_sensor_data(
        basis,
        coeffs,
        young_true,
        cfg["sensors"]["commissioning_times"],
        sensor_rows,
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
        cfg["calibration"]["bounds"],
        int(cfg["calibration"]["n_grid"]),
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
        coeffs,
        young_true,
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
        coeffs,
        young_true,
        cfg["uq"]["query_times"],
        float(cfg["uq"]["coverage_nominal"]),
    )
    t_final, truth_final, mean_final, std_final = mixture.pop("last")
    monitor = damage_monitoring(
        basis,
        cal["young_hat"],
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        coeffs,
        young_true,
        sensor_rows,
        cfg,
        rng,
    )

    plot_calibration(figdir, cal, young_true)
    plot_field(figdir, basis, truth_final, mean_final, std_final, sensor_nodes, float(cfg["figures"]["deformation_scale"]))
    plot_monitoring(figdir, monitor)

    z = np.array([u["z"] for u in updates])
    metrics = {
        "name": cfg["name"],
        "mesh": {
            "nodes": int(basis.nodes.shape[0]),
            "elements": int(basis.elements.shape[0]),
            "free_dofs": int(basis.n_free),
            "modes": int(basis.n_modes),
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
            "damage_ratio": float(monitor["damage_ratio"]),
            "detection_rate": float(monitor["detection_rate"]),
            "false_alarm_rate": float(monitor["false_alarm_rate"]),
            "max_abs_z_pre": float(monitor["max_abs_z_pre"]),
            "max_abs_z_post": float(monitor["max_abs_z_post"]),
            "accepted_fraction_post": float(monitor["accepted_fraction_post"]),
        },
        "conditioning": {
            "modal_design_condition": float(post.condition_number()),
            "first_eigenvalues": basis.eigvals[:8].tolist(),
        },
        "sensors": {
            "n_sensors": int(sensor_nodes.size),
            "component": cfg["sensors"].get("component", "uy"),
            "n_commissioning_observations": int(y.size),
            "noise": float(cfg["sensors"]["noise"]),
        },
        "runtime_s": float(time.time() - t0),
    }
    path = write_metrics(os.path.join(out, "metrics.json"), metrics, config=cfg, seed=int(cfg["seed"]), config_hash=config_hash(cfg))
    print("=" * 72)
    print("E6 FEM ELASTICITY DIGITAL TWIN")
    print(f"  nodes={basis.nodes.shape[0]} elements={basis.elements.shape[0]} free_dofs={basis.n_free} modes={basis.n_modes}")
    print(f"  E_hat={cal['young_hat']:.5f} CI95={tuple(round(v, 5) for v in cal['ci95'])} truth_in_CI={metrics['calibration']['truth_in_ci']}")
    print(f"  fixed: rel_L2_final={fixed['rel_L2_final']:.4e} coverage95={fixed['coverage95']:.3f} NLPD={fixed['nlpd']:.3f}")
    print(f"  E-marginalized: rel_L2_final={mixture['rel_L2_final']:.4e} coverage95={mixture['coverage95']:.3f} NLPD={mixture['nlpd']:.3f}")
    print(f"  damage: detect={monitor['detection_rate']:.3f} FAR={monitor['false_alarm_rate']:.3f} max|z|post={monitor['max_abs_z_post']:.1f}")
    print(f"  innovation mean/std={metrics['innovation']['mean']:+.3f}/{metrics['innovation']['std']:.3f}")
    print(f"  metrics -> {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
