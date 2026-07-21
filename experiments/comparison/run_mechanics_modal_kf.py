#!/usr/bin/env python
"""Oracle-material modal Kalman baselines for E6 and E7 mechanics cases.

The baseline is intentionally strong: it is given the true Young-modulus
multiplier and the same operator-adapted FEM modal family used by the paper's
twin. It tests whether the reported mechanics gains are merely due to a weak
mechanics comparator. The paper's method should be read as matching this strong
oracle filter while additionally estimating the material parameter by evidence.
"""
from __future__ import annotations

import importlib.util
import json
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

from rfmdt.assimilation import rank1_update
from rfmdt.features.fem_elasticity import build_cantilever_basis, build_elastic_basis_from_mesh, structured_plate_with_holes_mesh
from rfmdt.utils import config_hash, load_config, set_seed, write_metrics


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


e6 = _load_script(_ROOT / "experiments" / "e6_elasticity_fem" / "run_e6.py", "run_e6_for_baseline")
e7 = _load_script(_ROOT / "experiments" / "e7_complex_mechanics" / "run_e7.py", "run_e7_for_baseline")


def _monitor_from_post(basis, young, healthy_post, rows, ts, y, sigma, gate, damage_time):
    post = e7.clone_posterior(healthy_post)
    updates = []
    for i in np.argsort(ts):
        row = int(rows[i])
        t_i = float(ts[i])
        a = basis.feature_rows([row], young, t_i).ravel()
        res = rank1_update(post, a, float(y[i]), float(sigma[i]), gate=float(gate), in_place=t_i < float(damage_time))
        updates.append({"t": t_i, "z": res.z, "accepted": res.accepted})
    t = np.array([u["t"] for u in updates])
    z = np.array([u["z"] for u in updates])
    accepted = np.array([u["accepted"] for u in updates], dtype=bool)
    pre = t < float(damage_time)
    post_damage = t >= float(damage_time)
    detected = np.abs(z) > float(gate)
    post_times = np.unique(t[post_damage])
    event_flags = np.array([np.any(detected[(t == tt) & post_damage]) for tt in post_times], dtype=bool)
    return {
        "detection_rate": float(np.mean(detected[post_damage])) if np.any(post_damage) else 0.0,
        "event_time_detection_rate": float(np.mean(event_flags)) if event_flags.size else 0.0,
        "false_alarm_rate": float(np.mean(detected[pre])) if np.any(pre) else 0.0,
        "max_abs_z_post": float(np.max(np.abs(z[post_damage]))) if np.any(post_damage) else 0.0,
        "accepted_fraction_post": float(np.mean(accepted[post_damage])) if np.any(post_damage) else 0.0,
    }


def run_e6_oracle():
    cfg = load_config(_ROOT / "configs" / "e6_elasticity_fem.yaml")
    rng = set_seed(int(cfg["seed"]))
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
    u0_exact = e6.modal_displacement(basis.modes, basis.eigvals, coeffs, young_true, 0.0)
    # Consistency with run_e6/e7/e8: the IC rows declare standard deviation ic_sigma,
    # so the supplied initial state estimate must actually carry that error.
    u0 = u0_exact + rng.normal(0.0, float(cfg["engine"]["ic_sigma"]), u0_exact.shape)
    sensor_nodes = e6.make_sensor_nodes(basis.nodes, rng, int(cfg["sensors"]["n_sensors"]))
    sensor_rows = basis.free_rows_for_nodes(sensor_nodes, component=cfg["sensors"].get("component", "uy"))
    rows, ts, y, sigma, _ = e6.collect_sensor_data(
        basis,
        coeffs,
        young_true,
        cfg["sensors"]["commissioning_times"],
        sensor_rows,
        float(cfg["sensors"]["noise"]),
        rng,
    )
    post, loglik, updates = e6.solve_and_score(
        basis,
        young_true,
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        rows,
        ts,
        y,
        sigma,
    )
    field = e6.field_scores(post, basis, young_true, coeffs, young_true, cfg["uq"]["query_times"], float(cfg["uq"]["coverage_nominal"]))
    field.pop("last", None)
    mon_rows, mon_ts, mon_y, mon_sigma, _ = e6.collect_sensor_data(
        basis,
        coeffs,
        young_true,
        cfg["monitoring"]["times"],
        sensor_rows,
        float(cfg["sensors"]["noise"]),
        rng,
        damage={"time": float(cfg["monitoring"]["damage_time"]), "ratio": float(cfg["monitoring"]["damage_ratio"])},
    )
    monitor = _monitor_from_post(
        basis,
        young_true,
        post,
        mon_rows,
        mon_ts,
        mon_y,
        mon_sigma,
        float(cfg["monitoring"]["gate"]),
        float(cfg["monitoring"]["damage_time"]),
    )
    z = np.array([u["z"] for u in updates])
    return {
        "case": "E6",
        "baseline": "oracle-E modal KF",
        "young_handling": "true Young multiplier supplied to baseline",
        "field": field,
        "innovation": {"mean": float(np.mean(z)), "std": float(np.std(z)), "n": int(z.size)},
        "monitoring": monitor,
        "conditioning": {"posterior_condition": float(post.condition_number())},
        "loglik": float(loglik),
    }


def run_e7_oracle():
    cfg = load_config(_ROOT / "configs" / "e7_complex_mechanics.yaml")
    rng = set_seed(int(cfg["seed"]))
    nodes, elements = structured_plate_with_holes_mesh(
        int(cfg["mesh"]["nx"]),
        int(cfg["mesh"]["ny"]),
        float(cfg["mesh"]["length"]),
        float(cfg["mesh"]["height"]),
        cfg["mesh"]["holes"],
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
    basis = e7.slice_basis(full_healthy, int(cfg["engine"]["M"]))
    damage_scale, _ = e7.damage_multipliers(nodes, elements, cfg)
    full_damaged = build_elastic_basis_from_mesh(
        nodes,
        elements,
        nu=float(cfg["material"]["nu"]),
        n_modes=truth_modes,
        thickness=float(cfg["material"].get("thickness", 1.0)),
        density=float(cfg["material"].get("density", 1.0)),
        element_stiffness=damage_scale,
    )
    coeffs_truth = e7.pad_coeffs(cfg["problem"]["modal_coeffs"], truth_modes)
    young_true = float(cfg["material"]["young_true"])
    healthy_response = lambda t: e7.modal_displacement(full_healthy.modes, full_healthy.eigvals, coeffs_truth, young_true, t)
    damaged_response = e7.build_damage_response(full_healthy, full_damaged, coeffs_truth, young_true, float(cfg["damage"]["time"]))
    u0_exact = healthy_response(0.0)
    # Consistency with run_e6/e7/e8: the IC rows declare standard deviation ic_sigma,
    # so the supplied initial state estimate must actually carry that error.
    u0 = u0_exact + rng.normal(0.0, float(cfg["engine"]["ic_sigma"]), u0_exact.shape)
    sensor_nodes = e7.make_sensor_nodes(nodes, cfg["mesh"]["holes"], rng, int(cfg["sensors"]["n_sensors"]), cfg["damage"])
    sensor_rows, row_nodes, _ = e7.rows_for_sensor_nodes(basis, sensor_nodes, cfg["sensors"].get("components", ["uy"]))
    rows, ts, y, sigma, _, obs_nodes = e7.collect_sensor_data(
        healthy_response,
        cfg["sensors"]["commissioning_times"],
        sensor_rows,
        row_nodes,
        float(cfg["sensors"]["noise"]),
        rng,
    )
    post, loglik, updates = e7.solve_and_score(
        basis,
        young_true,
        u0,
        float(cfg["engine"]["ic_sigma"]),
        float(cfg["engine"]["lam"]),
        rows,
        ts,
        y,
        sigma,
    )
    field = e7.field_scores(post, basis, young_true, healthy_response, cfg["uq"]["query_times"], float(cfg["uq"]["coverage_nominal"]))
    field.pop("last", None)
    mon_rows, mon_ts, mon_y, mon_sigma, _, mon_nodes = e7.collect_sensor_data(
        damaged_response,
        cfg["monitoring"]["times"],
        sensor_rows,
        row_nodes,
        float(cfg["sensors"]["noise"]),
        rng,
    )
    monitor = e7.damage_monitoring(basis, young_true, post, mon_rows, mon_ts, mon_y, mon_sigma, mon_nodes, cfg)
    z = np.array([u["z"] for u in updates])
    return {
        "case": "E7",
        "baseline": "oracle-E modal KF",
        "young_handling": "true Young multiplier supplied to baseline",
        "field": field,
        "innovation": {"mean": float(np.mean(z)), "std": float(np.std(z)), "n": int(z.size)},
        "monitoring": {
            "detection_rate": float(monitor["detection_rate"]),
            "event_time_detection_rate": float(monitor["event_time_detection_rate"]),
            "false_alarm_rate": float(monitor["false_alarm_rate"]),
            "max_abs_z_post": float(monitor["max_abs_z_post"]),
            "localization_distance": float(monitor["localization_distance"]),
            "localization_distance_normalized": float(monitor["localization_distance_normalized"]),
        },
        "conditioning": {"posterior_condition": float(post.condition_number())},
        "loglik": float(loglik),
    }


def main():
    t0 = time.time()
    results = {
        "description": (
            "Strong mechanics-side baselines for E6 and E7. Each baseline is an oracle-material modal "
            "Kalman/RLS filter using the true Young multiplier and the same FEM modal family."
        ),
        "E6": run_e6_oracle(),
        "E7": run_e7_oracle(),
    }
    results["runtime_s"] = float(time.time() - t0)
    out = _ROOT / "results" / "comparison" / "mechanics_modal_kf.json"
    path = write_metrics(out, results, config={"script": "experiments/comparison/run_mechanics_modal_kf.py"}, config_hash=config_hash(results))
    print(f"Mechanics oracle modal KF baselines -> {path}")
    print(json.dumps({"E6": results["E6"], "E7": results["E7"], "runtime_s": results["runtime_s"]}, indent=2)[:3000])


if __name__ == "__main__":
    main()
