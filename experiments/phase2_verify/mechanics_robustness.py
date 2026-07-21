#!/usr/bin/env python
"""Mechanics robustness checks for the finite-element mechanics cases.

The paper's headline mechanics examples are single seeded because the figures
must match one run. This script repeats the same mechanics workflows across
independent sensor/noise realisations and simple stress settings (noise scale
and sensor sparsity) while reusing the same FEM modal bases. It is intentionally
small enough to run as a submission artifact, not a separate campaign.
"""
from __future__ import annotations

import copy
import importlib.util
import os
import site
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rfmdt.features.elasticity3d import build_elastic3d_basis_from_mesh, structured_cuboid_tet_mesh
from rfmdt.features.fem_elasticity import build_cantilever_basis, build_elastic_basis_from_mesh, structured_plate_with_holes_mesh
from rfmdt.figure_style import OKABE_ITO, clean_axis, save_figure
from rfmdt.utils import config_hash, load_config, set_seed, write_metrics


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


e6 = _load_script(_ROOT / "experiments" / "e6_elasticity_fem" / "run_e6.py", "e6_mod")
e7 = _load_script(_ROOT / "experiments" / "e7_complex_mechanics" / "run_e7.py", "e7_mod")
e8 = _load_script(_ROOT / "experiments" / "e8_elasticity3d" / "run_e8.py", "e8_mod")


def _summ(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, "n": int(arr.size)}


def _case_summary(rows):
    keys = [
        "young_hat",
        "rel_L2_final",
        "coverage95",
        "nlpd",
        "innovation_std",
        "detection_rate",
        "event_time_detection_rate",
        "false_alarm_rate",
        "max_abs_z_post",
    ]
    return {k: _summ([r[k] for r in rows if r.get(k) is not None]) for k in keys}


def _e6_precompute(cfg):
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
    coeffs = e6.pad_coeffs(cfg["problem"]["modal_coeffs"], basis.n_modes)
    young_true = float(cfg["material"]["young_true"])
    u0 = e6.modal_displacement(basis.modes, basis.eigvals, coeffs, young_true, 0.0)
    return basis, coeffs, young_true, u0


def run_e6_once(pre, cfg, seed, sensor_fraction=1.0, noise_scale=1.0):
    basis, coeffs, young_true, u0_exact = pre
    rng = set_seed(int(seed))
    # Per-realisation initial-state estimate carrying its declared ic_sigma error.
    u0 = u0_exact + rng.normal(0.0, float(cfg["engine"]["ic_sigma"]), u0_exact.shape)
    n_sensors = max(4, int(round(int(cfg["sensors"]["n_sensors"]) * float(sensor_fraction))))
    sensor_nodes = e6.make_sensor_nodes(basis.nodes, rng, n_sensors)
    sensor_rows = basis.free_rows_for_nodes(sensor_nodes, component=cfg["sensors"].get("component", "uy"))
    noise = float(cfg["sensors"]["noise"]) * float(noise_scale)
    rows, ts, y, sigma, _ = e6.collect_sensor_data(
        basis, coeffs, young_true, cfg["sensors"]["commissioning_times"], sensor_rows, noise, rng
    )
    cal = e6.profile_young(
        basis, u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma,
        cfg["calibration"]["bounds"], int(cfg["calibration"]["n_grid"])
    )
    post, _, updates = e6.solve_and_score(
        basis, cal["young_hat"], u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma
    )
    field = e6.mixture_field_scores(
        cal, basis, u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma,
        coeffs, young_true, cfg["uq"]["query_times"], float(cfg["uq"]["coverage_nominal"])
    )
    field.pop("last", None)
    mon_cfg = copy.deepcopy(cfg)
    mon_cfg["sensors"]["noise"] = noise
    monitor = e6.damage_monitoring(
        basis, cal["young_hat"], u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]),
        coeffs, young_true, sensor_rows, mon_cfg, rng
    )
    z = np.array([u["z"] for u in updates])
    return {
        "case": "E6",
        "seed": int(seed),
        "sensor_fraction": float(sensor_fraction),
        "noise_scale": float(noise_scale),
        "n_sensor_nodes": int(sensor_nodes.size),
        "young_hat": float(cal["young_hat"]),
        "rel_L2_final": float(field["rel_L2_final"]),
        "coverage95": float(field["coverage95"]),
        "nlpd": float(field["nlpd"]),
        "innovation_std": float(np.std(z)),
        "detection_rate": float(monitor["detection_rate"]),
        "event_time_detection_rate": None,
        "false_alarm_rate": float(monitor["false_alarm_rate"]),
        "max_abs_z_post": float(monitor["max_abs_z_post"]),
    }


def _e7_precompute(cfg):
    nodes, elements = structured_plate_with_holes_mesh(
        int(cfg["mesh"]["nx"]), int(cfg["mesh"]["ny"]), float(cfg["mesh"]["length"]), float(cfg["mesh"]["height"]),
        cfg["mesh"]["holes"]
    )
    truth_modes = int(cfg["engine"]["truth_modes"])
    full_healthy = build_elastic_basis_from_mesh(
        nodes, elements, nu=float(cfg["material"]["nu"]), n_modes=truth_modes,
        thickness=float(cfg["material"].get("thickness", 1.0)), density=float(cfg["material"].get("density", 1.0))
    )
    basis = e7.slice_basis(full_healthy, int(cfg["engine"]["M"]))
    damage_scale, _ = e7.damage_multipliers(nodes, elements, cfg)
    full_damaged = build_elastic_basis_from_mesh(
        nodes, elements, nu=float(cfg["material"]["nu"]), n_modes=truth_modes,
        thickness=float(cfg["material"].get("thickness", 1.0)), density=float(cfg["material"].get("density", 1.0)),
        element_stiffness=damage_scale
    )
    coeffs_truth = e7.pad_coeffs(cfg["problem"]["modal_coeffs"], truth_modes)
    young_true = float(cfg["material"]["young_true"])
    healthy_response = lambda t: e7.modal_displacement(full_healthy.modes, full_healthy.eigvals, coeffs_truth, young_true, t)
    damaged_response = e7.build_damage_response(full_healthy, full_damaged, coeffs_truth, young_true, float(cfg["damage"]["time"]))
    u0 = healthy_response(0.0)
    return nodes, basis, young_true, healthy_response, damaged_response, u0


def run_e7_once(pre, cfg, seed, sensor_fraction=1.0, noise_scale=1.0):
    nodes, basis, young_true, healthy_response, damaged_response, u0_exact = pre
    rng = set_seed(int(seed))
    # Per-realisation initial-state estimate carrying its declared ic_sigma error
    # (consistent with run_e6/e7/e8).
    u0 = u0_exact + rng.normal(0.0, float(cfg["engine"]["ic_sigma"]), u0_exact.shape)
    n_sensors = max(8, int(round(int(cfg["sensors"]["n_sensors"]) * float(sensor_fraction))))
    sensor_nodes = e7.make_sensor_nodes(nodes, cfg["mesh"]["holes"], rng, n_sensors, cfg["damage"])
    sensor_rows, row_nodes, _ = e7.rows_for_sensor_nodes(basis, sensor_nodes, cfg["sensors"].get("components", ["ux", "uy"]))
    noise = float(cfg["sensors"]["noise"]) * float(noise_scale)
    rows, ts, y, sigma, _, obs_nodes = e7.collect_sensor_data(
        healthy_response, cfg["sensors"]["commissioning_times"], sensor_rows, row_nodes, noise, rng
    )
    local_cfg = copy.deepcopy(cfg)
    local_cfg["sensors"]["noise"] = noise
    cal = e7.profile_young(basis, u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma, local_cfg)
    post, _, updates = e7.solve_and_score(
        basis, cal["young_hat"], u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma
    )
    field = e7.mixture_field_scores(
        cal, basis, u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma,
        healthy_response, cfg["uq"]["query_times"], float(cfg["uq"]["coverage_nominal"])
    )
    field.pop("last", None)
    mon_rows, mon_ts, mon_y, mon_sigma, _, mon_nodes = e7.collect_sensor_data(
        damaged_response, cfg["monitoring"]["times"], sensor_rows, row_nodes, noise, rng
    )
    monitor = e7.damage_monitoring(basis, cal["young_hat"], post, mon_rows, mon_ts, mon_y, mon_sigma, mon_nodes, local_cfg)
    z = np.array([u["z"] for u in updates])
    return {
        "case": "E7",
        "seed": int(seed),
        "sensor_fraction": float(sensor_fraction),
        "noise_scale": float(noise_scale),
        "n_sensor_nodes": int(sensor_nodes.size),
        "young_hat": float(cal["young_hat"]),
        "rel_L2_final": float(field["rel_L2_final"]),
        "coverage95": float(field["coverage95"]),
        "nlpd": float(field["nlpd"]),
        "innovation_std": float(np.std(z)),
        "detection_rate": float(monitor["detection_rate"]),
        "event_time_detection_rate": float(monitor["event_time_detection_rate"]),
        "false_alarm_rate": float(monitor["false_alarm_rate"]),
        "max_abs_z_post": float(monitor["max_abs_z_post"]),
    }


def _e8_precompute(cfg):
    nodes, elements = structured_cuboid_tet_mesh(
        int(cfg["mesh"]["nx"]), int(cfg["mesh"]["ny"]), int(cfg["mesh"]["nz"]),
        float(cfg["mesh"]["length"]), float(cfg["mesh"]["height"]), float(cfg["mesh"]["width"])
    )
    truth_modes = int(cfg["engine"]["truth_modes"])
    full_healthy = build_elastic3d_basis_from_mesh(
        nodes, elements, nu=float(cfg["material"]["nu"]), n_modes=truth_modes,
        density=float(cfg["material"].get("density", 1.0))
    )
    basis = e8.slice_basis(full_healthy, int(cfg["engine"]["M"]))
    damage_scale, _ = e8.damage_multipliers(nodes, elements, cfg)
    full_damaged = build_elastic3d_basis_from_mesh(
        nodes, elements, nu=float(cfg["material"]["nu"]), n_modes=truth_modes,
        density=float(cfg["material"].get("density", 1.0)), element_stiffness=damage_scale
    )
    coeffs_truth = e8.pad_coeffs(cfg["problem"]["modal_coeffs"], truth_modes)
    young_true = float(cfg["material"]["young_true"])
    healthy_response = lambda t: e8.modal_displacement3d(full_healthy.modes, full_healthy.eigvals, coeffs_truth, young_true, t)
    damaged_response = e8.build_damage_response(full_healthy, full_damaged, coeffs_truth, young_true, float(cfg["damage"]["time"]))
    u0 = healthy_response(0.0)
    return nodes, basis, young_true, healthy_response, damaged_response, u0


def run_e8_once(pre, cfg, seed, sensor_fraction=1.0, noise_scale=1.0):
    nodes, basis, young_true, healthy_response, damaged_response, u0_exact = pre
    rng = set_seed(int(seed))
    # Per-realisation initial-state estimate carrying its declared ic_sigma error
    # (consistent with run_e6/e7/e8).
    u0 = u0_exact + rng.normal(0.0, float(cfg["engine"]["ic_sigma"]), u0_exact.shape)
    n_sensors = max(10, int(round(int(cfg["sensors"]["n_sensors"]) * float(sensor_fraction))))
    sensor_nodes = e8.make_sensor_nodes(nodes, rng, n_sensors, cfg["damage"])
    sensor_rows, row_nodes, _ = basis.free_rows_for_nodes(sensor_nodes, cfg["sensors"].get("components", ["uy", "uz"]))
    noise = float(cfg["sensors"]["noise"]) * float(noise_scale)
    rows, ts, y, sigma, _, obs_nodes = e8.collect_sensor_data(
        healthy_response, cfg["sensors"]["commissioning_times"], sensor_rows, row_nodes, noise, rng
    )
    local_cfg = copy.deepcopy(cfg)
    local_cfg["sensors"]["noise"] = noise
    cal = e8.profile_young(basis, u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma, local_cfg)
    post, _, updates = e8.solve_and_score(
        basis, cal["young_hat"], u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma
    )
    field = e8.mixture_field_scores(
        cal, basis, u0, float(cfg["engine"]["ic_sigma"]), float(cfg["engine"]["lam"]), rows, ts, y, sigma,
        healthy_response, cfg["uq"]["query_times"], float(cfg["uq"]["coverage_nominal"])
    )
    field.pop("last", None)
    mon_rows, mon_ts, mon_y, mon_sigma, _, mon_nodes = e8.collect_sensor_data(
        damaged_response, cfg["monitoring"]["times"], sensor_rows, row_nodes, noise, rng
    )
    monitor = e8.damage_monitoring(basis, cal["young_hat"], post, mon_rows, mon_ts, mon_y, mon_sigma, mon_nodes, local_cfg)
    z = np.array([u["z"] for u in updates])
    return {
        "case": "E8",
        "seed": int(seed),
        "sensor_fraction": float(sensor_fraction),
        "noise_scale": float(noise_scale),
        "n_sensor_nodes": int(sensor_nodes.size),
        "young_hat": float(cal["young_hat"]),
        "rel_L2_final": float(field["rel_L2_final"]),
        "coverage95": float(field["coverage95"]),
        "nlpd": float(field["nlpd"]),
        "innovation_std": float(np.std(z)),
        "detection_rate": float(monitor["detection_rate"]),
        "event_time_detection_rate": float(monitor["event_time_detection_rate"]),
        "false_alarm_rate": float(monitor["false_alarm_rate"]),
        "max_abs_z_post": float(monitor["max_abs_z_post"]),
    }


def plot_summary(figdir: Path, nominal_rows, stress_rows):
    cases = ["E6", "E7", "E8"]
    display_labels = ["Linear\ncantilever", "Perforated\nplate", "3D\ncantilever"]
    metrics = [
        ("rel_L2_final", "final rel. $L_2$", OKABE_ITO["blue"]),
        ("detection_rate", "readout detection", OKABE_ITO["green"]),
        ("event_time_detection_rate", "event-time detection", OKABE_ITO["vermillion"]),
    ]
    x = np.arange(len(cases))
    fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.4))
    jitter = np.linspace(-0.055, 0.055, 5)
    for ax, (key, ylabel, color) in zip(axes, metrics):
        for i, case in enumerate(cases):
            vals = np.asarray([r[key] for r in nominal_rows if r["case"] == case and r.get(key) is not None], dtype=float)
            if vals.size == 0:
                ax.text(i, 0.88, "n/a", transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=7, color="0.35")
                continue
            xs = i + jitter[: vals.size]
            ax.scatter(xs, vals, s=20, color=color, edgecolors="0.15", linewidths=0.25, alpha=0.88, zorder=3)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            ax.errorbar(i, mean, yerr=sd, fmt="_", color="0.05", elinewidth=1.0, capsize=3, ms=13, zorder=4)
        ax.set_xticks(x, display_labels)
        ax.tick_params(axis="x", labelsize=6.3)
        ax.set_ylabel(ylabel)
        clean_axis(ax, grid=True)
    fig.tight_layout(w_pad=0.55)
    return save_figure(fig, figdir, "mechanics_robustness.png")


def main():
    t0 = time.time()
    seeds = [20260626, 20260627, 20260628, 20260629, 20260630]
    stress = [(0.5, 1.0), (0.75, 1.0), (1.0, 0.5), (1.0, 2.0)]
    runners = {
        "E6": (load_config(_ROOT / "configs" / "e6_elasticity_fem.yaml"), _e6_precompute, run_e6_once),
        "E7": (load_config(_ROOT / "configs" / "e7_complex_mechanics.yaml"), _e7_precompute, run_e7_once),
        "E8": (load_config(_ROOT / "configs" / "e8_elasticity3d.yaml"), _e8_precompute, run_e8_once),
    }
    nominal_rows = []
    stress_rows = []
    for case, (cfg, pre_fn, run_fn) in runners.items():
        pre = pre_fn(cfg)
        for seed in seeds:
            nominal_rows.append(run_fn(pre, cfg, seed, sensor_fraction=1.0, noise_scale=1.0))
        for frac, noise in stress:
            stress_rows.append(run_fn(pre, cfg, seeds[0], sensor_fraction=frac, noise_scale=noise))
    figdir = _ROOT / "results" / "phase2_verification" / "figures"
    fig_paths = plot_summary(figdir, nominal_rows, stress_rows)
    summary = {case: _case_summary([r for r in nominal_rows if r["case"] == case]) for case in runners}
    stress_summary = {
        case: {
            f"sensors_{r['sensor_fraction']:.2f}_noise_{r['noise_scale']:.2f}": r
            for r in stress_rows
            if r["case"] == case
        }
        for case in runners
    }
    record = {
        "description": "Five nominal seeds plus four sensor/noise stress settings for finite-element mechanics cases.",
        "nominal_seeds": seeds,
        "stress_settings": [{"sensor_fraction": f, "noise_scale": n} for f, n in stress],
        "nominal_rows": nominal_rows,
        "stress_rows": stress_rows,
        "summary": summary,
        "stress_summary": stress_summary,
        "figures": list(map(str, fig_paths)),
        "runtime_s": float(time.time() - t0),
    }
    path = write_metrics(
        _ROOT / "results" / "phase2_verification" / "mechanics_robustness.json",
        record,
        config={"script": "experiments/phase2_verify/mechanics_robustness.py"},
        config_hash=config_hash(record),
    )
    print(f"mechanics robustness -> {path}")
    for case, stats in summary.items():
        print(case, "rel", stats["rel_L2_final"], "detect", stats["detection_rate"], "event", stats["event_time_detection_rate"])


if __name__ == "__main__":
    main()
