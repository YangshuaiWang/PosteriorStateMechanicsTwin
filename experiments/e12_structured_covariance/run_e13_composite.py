#!/usr/bin/env python
"""E13: structured interface covariance in the variable-coefficient 2D case.

Hyperparameters are selected on spatially separate commissioning sensors.  Field
coverage, NLPD, and reconstruction error are then computed after assimilating a
disjoint online sensor set; reference fields never enter covariance selection.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "experiments", "e3_composite2d"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

import run_e3 as e3
from rfmdt.assimilation import StructuredInterfaceCovariance, candidate_grid
from rfmdt.calibration import best_interface_covariance
from rfmdt.figure_style import OKABE_ITO, clean_axis, label_panels, save_figure
from rfmdt.utils import config_hash, load_config, write_metrics


@dataclass
class AggregateRun:
    loglik: float
    innov: list


def sensor_records(prob, points, times, noise, seed):
    rng = np.random.default_rng(seed)
    records = []
    for time_value in times:
        values = prob.field_at_points(points, time_value)
        values = values + noise * rng.standard_normal(points.shape[0])
        records.extend((points[i], float(time_value), float(values[i])) for i in range(points.shape[0]))
    return records


def split_blocks(records, edges):
    blocks = [[] for _ in range(len(edges) - 1)]
    for point, time_value, value in records:
        owner = np.searchsorted(edges, time_value, side="right") - 1
        owner = max(0, min(int(owner), len(blocks) - 1))
        blocks[owner].append((point, time_value, value))
    return blocks


def covariance_record(spec):
    return {
        "label": spec.label,
        "diag_sigma": spec.diag_sigma,
        "corr_sigma": spec.corr_sigma,
        "length_scale": spec.length_scale,
        "rank": spec.rank,
    }


def field_metrics(blocks, prob):
    grid = np.linspace(0.0, 1.0, 31)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    points = np.column_stack([gx.ravel(), gy.ravel()])
    z_all, nlpd_all, relative = [], [], []
    for time_value in [0.10, 0.28, 0.49]:
        mean, std = e3.predict_field(blocks, points, time_value)
        target = prob.field_at_points(points, time_value)
        std = np.maximum(std, 1.0e-10)
        error = target - mean
        z = error / std
        z_all.append(z)
        nlpd_all.append(0.5 * np.log(2.0 * np.pi * std**2) + 0.5 * z**2)
        relative.append(np.linalg.norm(error) / np.linalg.norm(target))
    z = np.concatenate(z_all)
    return {
        "coverage_95": float(np.mean(np.abs(z) <= norm.ppf(0.975))),
        "nlpd": float(np.mean(np.concatenate(nlpd_all))),
        "relative_l2": float(np.mean(relative)),
    }


def aggregate(rows):
    return {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "std": float(np.std([row[key] for row in rows], ddof=1)) if len(rows) > 1 else 0.0,
        }
        for key in rows[0]
    }


def plot_summary(figdir, summary):
    keys = ["fixed_scalar", "calibrated_scalar", "calibrated_structured"]
    labels = ["fixed scalar", "calibrated scalar", "calibrated structured"]
    panels = [
        ("coverage_95", "empirical 95% coverage", 0.95),
        ("nlpd", "field NLPD", None),
        ("relative_l2", "relative $L^2$ error", None),
    ]
    colors = [OKABE_ITO["gray"], OKABE_ITO["orange"], OKABE_ITO["blue"]]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, (metric, ylabel, target) in zip(axes, panels):
        mean = [summary[key][metric]["mean"] for key in keys]
        error = [summary[key][metric]["std"] for key in keys]
        x = np.arange(3)
        ax.bar(x, mean, yerr=error, color=colors, capsize=2.0)
        if target is not None:
            ax.axhline(target, color="0.15", linestyle="--", linewidth=0.8)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        clean_axis(ax, grid=True)
    label_panels(axes)
    fig.tight_layout()
    save_figure(fig, figdir, "F14_composite_covariance_validation.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(_ROOT, "configs", "e13_composite_covariance.yaml"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    tcfg, ecfg, dcfg = cfg["truth"], cfg["engine"], cfg["data"]
    grid_n = 31 if args.smoke else int(tcfg["grid"])
    time_steps = 160 if args.smoke else int(tcfg["time_steps"])
    m = 40 if args.smoke else int(ecfg["M"])
    n_comm = 1 if args.smoke else int(dcfg["commissioning_realisations"])
    n_online = 2 if args.smoke else int(dcfg["online_realisations"])

    kappa_m = float(tcfg["kappa_matrix"])
    contrast = float(tcfg["inclusion_contrast"])
    inc_template = {"xc": 0.65, "yc": 0.65, "w": 0.12}
    inclusions = [{**inc_template, "amp": contrast}]
    degraded = [{"xc": 0.30, "yc": 0.35, "w": 0.10, "amp": -0.030}]
    initial = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y) + 0.5 * np.sin(2 * np.pi * x) * np.sin(np.pi * y)
    prob = e3.CompositeHeatTruth(
        grid_n, kappa_m, inclusions, degraded, float(tcfg["final_time"]), time_steps, initial
    )

    rng_points = np.random.default_rng(seed + 1)
    commissioning_points = rng_points.uniform(0.10, 0.90, size=(int(dcfg["commissioning_sensors"]), 2))
    online_points = rng_points.uniform(0.10, 0.90, size=(int(dcfg["online_sensors"]), 2))
    edges, times = np.asarray(dcfg["block_edges"], float), np.asarray(dcfg["times"], float)
    noise = float(dcfg["noise"])

    feats_base = e3.Tanh2DSpaceTimeFeatures(m, x_scale=3.5, y_scale=3.5, t_scale=2.0, seed=7)
    feats_factory = lambda t0: feats_base.with_anchor(t0)
    collocation = e3.interior_grid(int(ecfg["collocation_side"]))
    interface = e3.interior_grid(int(ecfg["interface_side"]))
    base_params = {
        "kappa_m": kappa_m,
        "inc_template": inc_template,
        "degraded": degraded,
        "sigma_pde": float(ecfg["sigma_pde"]),
        "lam": float(ecfg["lam"]),
        "noise": noise,
        "sigma_Q": 0.05,
        "iface": interface,
        "sigma_ic": float(ecfg["sigma_ic"]),
        "n_tcoll": int(ecfg["n_tcoll"]),
    }

    commissioning = [
        split_blocks(sensor_records(prob, commissioning_points, times, noise, seed + 1000 + i), edges)
        for i in range(n_comm)
    ]

    def select(candidates):
        def replay(candidate):
            params = dict(base_params, interface_covariance=candidate)
            runs = [
                e3.run_block_filter(feats_factory, m, contrast, params, prob, collocation, blocks, edges, gate=None)
                for blocks in commissioning
            ]
            return AggregateRun(
                loglik=float(sum(item[2] for item in runs)),
                innov=[record for item in runs for record in item[1]],
            )
        return best_interface_covariance(replay, candidates)

    ccfg = cfg["calibration"]
    scalar_candidates = [StructuredInterfaceCovariance(float(value)) for value in ccfg["scalar_sigmas"]]
    structured_candidates = candidate_grid(
        ccfg["diag_sigmas"], ccfg["corr_sigmas"], ccfg["length_scales"], ccfg["ranks"]
    )
    structured_candidates = [item for item in structured_candidates if item.corr_sigma > 0.0]
    if args.smoke:
        scalar_candidates = scalar_candidates[:3]
        structured_candidates = structured_candidates[::max(1, len(structured_candidates) // 8)][:8]
    best_scalar, scalar_scores = select(scalar_candidates)
    best_structured, structured_scores = select(structured_candidates)
    methods = {
        "fixed_scalar": StructuredInterfaceCovariance(0.05),
        "calibrated_scalar": best_scalar,
        "calibrated_structured": best_structured,
    }
    per_run = {key: [] for key in methods}
    for i in range(n_online):
        blocks_data = split_blocks(sensor_records(prob, online_points, times, noise, seed + 10000 + i), edges)
        for key, covariance in methods.items():
            params = dict(base_params, interface_covariance=covariance)
            blocks, innov, loglik = e3.run_block_filter(
                feats_factory, m, contrast, params, prob, collocation, blocks_data, edges, gate=None
            )
            row = field_metrics(blocks, prob)
            row["innovation_std"] = float(np.std([item["z"] for item in innov]))
            row["loglik"] = float(loglik)
            per_run[key].append(row)
    summary = {key: aggregate(rows) for key, rows in per_run.items()}

    out = os.path.join(_ROOT, cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    plot_summary(os.path.join(out, "figures"), summary)
    metrics = {
        "selection_uses_reference_field": False,
        "spatially_disjoint_sensor_sets": True,
        "selected_scalar": covariance_record(best_scalar),
        "selected_structured": covariance_record(best_structured),
        "scalar_scores": [
            {**covariance_record(row.candidate), "loglik": row.loglik, "innovation_std": row.std_z}
            for row in scalar_scores
        ],
        "structured_top10": [
            {**covariance_record(row.candidate), "loglik": row.loglik, "innovation_std": row.std_z}
            for row in structured_scores[:10]
        ],
        "summary": summary,
        "per_realisation": per_run,
    }
    path = write_metrics(
        os.path.join(out, "metrics.json"), metrics, config=cfg, seed=seed, config_hash=config_hash(cfg)
    )
    print("E13 composite structured covariance")
    print(f"  selected scalar     : {best_scalar.label}")
    print(f"  selected structured : {best_structured.label}")
    for key, values in summary.items():
        print(
            f"  {key:22s} coverage={values['coverage_95']['mean']:.3f} "
            f"NLPD={values['nlpd']['mean']:.3f} relL2={values['relative_l2']['mean']:.4f}"
        )
    print(f"  metrics -> {path}")


if __name__ == "__main__":
    main()

