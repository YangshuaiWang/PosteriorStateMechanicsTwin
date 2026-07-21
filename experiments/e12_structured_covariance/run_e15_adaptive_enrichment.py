#!/usr/bin/env python3
"""E15 companion: sensor-selected representation enrichment on 3D mechanics.

The experiment closes the representation-error loop exposed by the E15 band
sensitivity study.  A nested ladder of 30, 34 and 40 retained modes is replayed
on commissioning sensor streams.  The prequential score jointly selects the
retained dimension and a component-amplitude pattern, without using reference
fields.  A fresh trajectory then evaluates that selection.

Twenty outer repetitions rerun the complete selection and held-out evaluation.
A fixed-coordinate 30-mode modal Kalman/RLS filter with a sensor-calibrated
scalar process variance is included as a direct computational-mechanics
baseline on exactly the same trajectories.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from rfmdt.assimilation.interface_covariance import (  # noqa: E402
    ComponentAwareInterfaceCovariance,
    StructuredInterfaceCovariance,
)
from rfmdt.figure_style import (  # noqa: E402
    OKABE_ITO,
    clean_jcp_axis,
    label_panels,
    save_figure,
    setup_jcp_style,
)
from rfmdt.utils import config_hash, load_config, write_metrics  # noqa: E402


def _load_e15():
    path = _HERE / "run_e15_mechanics_handoff.py"
    spec = importlib.util.spec_from_file_location("rfmdt_e15_core", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


e15 = _load_e15()


def _component_model(spatial, pattern):
    return ComponentAwareInterfaceCovariance(
        diag_sigma=float(spatial["diag_sigma"]),
        corr_sigma=float(spatial["corr_sigma"]),
        length_scale=float(spatial["length_scale"]),
        rank=int(spatial["rank"]),
        component_scales=tuple(float(v) for v in pattern),
    )


def _fixed_rom_factory(cfg, basis, dimension, edges):
    bank = np.arange(int(dimension), dtype=int)
    rotation = np.eye(int(dimension))

    def factory(block):
        return e15.ModalFeatures(
            modes=basis.modes,
            eigvals=basis.eigvals,
            bank=bank,
            rotation=rotation,
            young=float(cfg["material"]["young_true"]),
            t0=float(edges[block]),
        )

    return factory


def _aggregate(records):
    return {
        key: {
            "mean": float(np.mean([record[key] for record in records])),
            "std": float(np.std([record[key] for record in records], ddof=1)),
        }
        for key in records[0]
    }


def _one_sided_sign_pvalue(wins, trials):
    """Exact null probability of at least ``wins`` successes in paired trials."""
    return float(
        sum(math.comb(int(trials), k) for k in range(int(wins), int(trials) + 1))
        / (2 ** int(trials))
    )


def _dispersion_rescaled(covariance, innovation_rms):
    """Apply a sensor-only residual scale after structural model selection."""
    scale = max(1.0, float(innovation_rms))
    return ComponentAwareInterfaceCovariance(
        diag_sigma=scale * float(covariance.diag_sigma),
        corr_sigma=scale * float(covariance.corr_sigma),
        length_scale=float(covariance.length_scale),
        rank=int(covariance.rank),
        component_scales=tuple(float(v) for v in covariance.component_scales),
    ), scale


def _plot(
    figdir,
    summary,
    selection_counts,
    repetitions,
    control_selection_counts=None,
):
    setup_jcp_style(font_scale=1.12)
    methods = ["fixed_rom_kalman", "fixed_30_component", "adaptive_enriched"]
    labels = ["Kalman", "structured", "enriched"]
    colors = [OKABE_ITO["gray"], OKABE_ITO["blue"], OKABE_ITO["green"]]
    panels = [
        ("relative_l2", "relative $L^2$ error", None),
        ("coverage_95", "empirical 95% coverage", 0.95),
        ("nlpd", "field NLPD", None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.65), constrained_layout=True)
    for ax, (metric, ylabel, reference) in zip(axes[:3], panels):
        values = [summary[name][metric]["mean"] for name in methods]
        errors = [summary[name][metric]["std"] for name in methods]
        xpos = np.arange(len(methods))
        ax.bar(
            xpos,
            values,
            yerr=errors,
            color=colors,
            edgecolor="0.2",
            linewidth=0.5,
            capsize=2.5,
        )
        if reference is not None:
            ax.axhline(reference, color="0.2", linestyle="--", linewidth=0.9)
        ax.set_xticks(xpos, labels)
        ax.tick_params(axis="x", labelsize=7.0)
        ax.set_ylabel(ylabel)
        clean_jcp_axis(ax)

    dims = sorted(int(key) for key in selection_counts)
    freq = [selection_counts[str(dim)] / repetitions for dim in dims]
    xpos = np.arange(len(dims))
    if control_selection_counts is None:
        axes[3].bar(
            xpos,
            freq,
            color=OKABE_ITO["purple"],
            edgecolor="0.2",
            linewidth=0.5,
        )
    else:
        width = 0.36
        control_freq = [
            control_selection_counts[str(dim)] / repetitions for dim in dims
        ]
        axes[3].bar(
            xpos - width / 2,
            control_freq,
            width=width,
            color=OKABE_ITO["gray"],
            edgecolor="0.2",
            linewidth=0.5,
            label="24-mode control",
        )
        axes[3].bar(
            xpos + width / 2,
            freq,
            width=width,
            color=OKABE_ITO["purple"],
            edgecolor="0.2",
            linewidth=0.5,
            label="40-mode discrepancy",
        )
        axes[3].legend(frameon=False, fontsize=6.2, loc="upper center")
    axes[3].set_xticks(xpos, [str(dim) for dim in dims])
    axes[3].set_xlabel("retained dimension $M$")
    axes[3].set_ylabel("selection frequency")
    axes[3].set_ylim(0.0, 1.08)
    clean_jcp_axis(axes[3])
    label_panels(axes, labels=["(a)", "(b)", "(c)", "(d)"], fontsize=10.5)
    save_figure(fig, figdir, "F18_adaptive_representation_enrichment.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(_ROOT / "configs" / "e15_adaptive_enrichment.yaml")
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base = load_config(_ROOT / cfg["base_config"])
    selection_cfg = cfg["selection"]
    seed = int(cfg["seed"])
    dimensions = [int(value) for value in selection_cfg["representation_dimensions"]]
    patterns = [tuple(float(v) for v in row) for row in selection_cfg["component_scale_patterns"]]
    spatial_candidates = list(selection_cfg["spatial_candidates"])
    repetitions = 3 if args.smoke else int(selection_cfg["repetitions"])
    n_commissioning = int(selection_cfg["commissioning_trajectories_per_repetition"])

    # Geometry, reference generator, interface and sensor rows are common to all
    # representation candidates.  The discrepancy spans the complete 40-mode
    # reference space, so the lower rungs genuinely incur representation error.
    truth_cfg = load_config(_ROOT / cfg["base_config"])
    n_truth = int(truth_cfg["problem"]["truth_modes"])
    truth_discrepancy_modes = int(
        selection_cfg.get("truth_discrepancy_modes", n_truth)
    )
    truth_cfg["engine"]["discrepancy_band"] = truth_discrepancy_modes
    basis = e15.build_basis(truth_cfg)
    coords_all, comps_all, _ = e15.free_dof_table(basis)
    iface_rows = e15.select_rows(
        basis,
        int(truth_cfg["engine"]["interface_stride"]),
        truth_cfg["engine"]["interface_components"],
    )
    iface_points = coords_all[iface_rows]
    iface_comps = comps_all[iface_rows]
    query_rows = e15.select_rows(
        basis, int(truth_cfg["data"]["query_stride"]), ["ux", "uy", "uz"]
    )
    comm_rows = e15.sensor_rows(
        basis,
        int(truth_cfg["data"]["commissioning_sensor_count"]),
        int(truth_cfg["data"]["commissioning_sensor_seed"]),
        truth_cfg["data"]["commissioning_components"],
    )
    online_rows = e15.sensor_rows(
        basis,
        int(truth_cfg["data"]["online_sensor_count"]),
        int(truth_cfg["data"]["online_sensor_seed"]),
        truth_cfg["data"]["online_components"],
    )
    edges = np.asarray(truth_cfg["problem"]["block_edges"], float)
    comm_times = e15.block_times(edges, truth_cfg["data"]["commissioning_offsets"])
    online_times = e15.block_times(edges, truth_cfg["data"]["online_offsets"])
    query_times = e15.block_times(edges, truth_cfg["data"]["query_offsets"])
    noise = float(truth_cfg["data"]["noise"])

    psi_truth = basis.modes[iface_rows][:, :truth_discrepancy_modes]
    _, chol_modal, _ = e15.band_limited_truth_covariance(
        truth_cfg, iface_points, iface_comps, psi_truth
    )
    truth_band = (psi_truth, chol_modal)

    candidates = {}
    for dimension in dimensions:
        model_cfg = load_config(_ROOT / cfg["base_config"])
        model_cfg["engine"]["M"] = int(dimension)
        model_cfg["engine"]["discrepancy_band"] = n_truth
        factory, _ = e15.feature_factory(model_cfg, basis)
        candidates[dimension] = (model_cfg, factory)

    fixed_dimension = min(dimensions)
    fixed_factory = _fixed_rom_factory(truth_cfg, basis, fixed_dimension, edges)
    scalar_grid = [
        StructuredInterfaceCovariance(diag_sigma=float(value))
        for value in selection_cfg["fixed_rom_scalar_sigmas"]
    ]

    raw = {
        "fixed_rom_kalman": [],
        "fixed_30_component": [],
        "adaptive_enriched": [],
        "full_40_component": [],
    }
    selections = []

    for repetition in range(repetitions):
        commissioning = []
        for trajectory in range(n_commissioning):
            comm_rng = np.random.default_rng(
                seed + 1000 + repetition * n_commissioning + trajectory
            )
            comm_truth = e15.make_truth(
                truth_cfg, basis, iface_rows, truth_band, comm_rng
            )
            comm_blocks = e15.sample_sensors(
                comm_truth, comm_rows, comm_times, noise, comm_rng
            )
            commissioning.append((comm_truth, comm_blocks))

        joint_scores = []
        scores_by_dimension = {dimension: [] for dimension in dimensions}
        for dimension in dimensions:
            model_cfg, factory = candidates[dimension]
            for spatial in spatial_candidates:
                for pattern in patterns:
                    covariance = _component_model(spatial, pattern)
                    score = 0.0
                    innovations = []
                    for comm_truth, comm_blocks in commissioning:
                        run = e15.run_twin(
                            model_cfg,
                            basis,
                            factory,
                            iface_rows,
                            iface_points,
                            covariance,
                            comm_truth,
                            comm_blocks,
                            iface_comps=iface_comps,
                        )
                        score += float(run.loglik)
                        innovations.extend(float(row["z"]) for row in run.innov)
                    innovation_rms = float(np.sqrt(np.mean(np.square(innovations))))
                    record = (
                        score,
                        int(dimension),
                        pattern,
                        covariance,
                        innovation_rms,
                    )
                    joint_scores.append(record)
                    scores_by_dimension[dimension].append(record)

        # Deterministic tie-break: higher score, then the smaller representation.
        selected = max(joint_scores, key=lambda row: (row[0], -row[1]))
        (
            selected_score,
            selected_dimension,
            selected_pattern,
            selected_covariance,
            selected_innovation_rms,
        ) = selected
        fixed30 = max(scores_by_dimension[fixed_dimension], key=lambda row: row[0])
        full40 = max(scores_by_dimension[max(dimensions)], key=lambda row: row[0])
        selected_covariance, selected_scale = _dispersion_rescaled(
            selected_covariance, selected_innovation_rms
        )
        fixed30_covariance, fixed30_scale = _dispersion_rescaled(fixed30[3], fixed30[4])
        full40_covariance, full40_scale = _dispersion_rescaled(full40[3], full40[4])

        scalar_scores = []
        for covariance in scalar_grid:
            score = 0.0
            for comm_truth, comm_blocks in commissioning:
                run = e15.run_twin(
                    truth_cfg,
                    basis,
                    fixed_factory,
                    iface_rows,
                    iface_points,
                    covariance,
                    comm_truth,
                    comm_blocks,
                    iface_comps=iface_comps,
                )
                score += float(run.loglik)
            scalar_scores.append((score, covariance))
        scalar_score, selected_scalar = max(scalar_scores, key=lambda row: row[0])

        test_rng = np.random.default_rng(seed + 10000 + repetition)
        test_truth = e15.make_truth(
            truth_cfg, basis, iface_rows, truth_band, test_rng
        )
        test_blocks = e15.sample_sensors(
            test_truth, online_rows, online_times, noise, test_rng
        )

        method_specs = {
            "fixed_rom_kalman": (truth_cfg, fixed_factory, selected_scalar),
            "fixed_30_component": (
                candidates[fixed_dimension][0],
                candidates[fixed_dimension][1],
                fixed30_covariance,
            ),
            "adaptive_enriched": (
                candidates[selected_dimension][0],
                candidates[selected_dimension][1],
                selected_covariance,
            ),
            "full_40_component": (
                candidates[max(dimensions)][0],
                candidates[max(dimensions)][1],
                full40_covariance,
            ),
        }
        for name, (model_cfg, factory, covariance) in method_specs.items():
            run = e15.run_twin(
                model_cfg,
                basis,
                factory,
                iface_rows,
                iface_points,
                covariance,
                test_truth,
                test_blocks,
                iface_comps=iface_comps,
            )
            raw[name].append(
                e15.field_metrics(
                    model_cfg, run, test_truth, query_rows, query_times
                )
            )

        selections.append(
            {
                "repetition": int(repetition),
                "selected_dimension": int(selected_dimension),
                "selected_component_scales": [float(v) for v in selected_pattern],
                "selected_spatial_covariance": {
                    "diag_sigma": float(selected_covariance.diag_sigma),
                    "corr_sigma": float(selected_covariance.corr_sigma),
                    "length_scale": float(selected_covariance.length_scale),
                    "rank": int(selected_covariance.rank),
                },
                "selected_loglik": float(selected_score),
                "selected_commissioning_innovation_rms": float(selected_innovation_rms),
                "selected_dispersion_scale": float(selected_scale),
                "fixed_30_dispersion_scale": float(fixed30_scale),
                "full_40_dispersion_scale": float(full40_scale),
                "fixed_rom_scalar_sigma": float(selected_scalar.diag_sigma),
                "fixed_rom_loglik": float(scalar_score),
                "dimension_best_loglik": {
                    str(dimension): float(max(row[0] for row in rows))
                    for dimension, rows in scores_by_dimension.items()
                },
            }
        )

    summary = {name: _aggregate(records) for name, records in raw.items()}
    dimension_counts = Counter(row["selected_dimension"] for row in selections)
    pattern_counts = Counter(
        tuple(row["selected_component_scales"]) for row in selections
    )
    selection_counts = {
        str(dimension): int(dimension_counts.get(dimension, 0))
        for dimension in dimensions
    }
    paired = {
        "adaptive_l2_wins_vs_fixed_rom": int(
            sum(
                a["relative_l2"] < b["relative_l2"]
                for a, b in zip(raw["adaptive_enriched"], raw["fixed_rom_kalman"])
            )
        ),
        "adaptive_nlpd_wins_vs_fixed_rom": int(
            sum(
                a["nlpd"] < b["nlpd"]
                for a, b in zip(raw["adaptive_enriched"], raw["fixed_rom_kalman"])
            )
        ),
        "adaptive_l2_wins_vs_fixed_30": int(
            sum(
                a["relative_l2"] < b["relative_l2"]
                for a, b in zip(raw["adaptive_enriched"], raw["fixed_30_component"])
            )
        ),
        "adaptive_nlpd_wins_vs_fixed_30": int(
            sum(
                a["nlpd"] < b["nlpd"]
                for a, b in zip(raw["adaptive_enriched"], raw["fixed_30_component"])
            )
        ),
        "n_repetitions": int(repetitions),
    }
    paired["adaptive_l2_sign_test_pvalue_vs_fixed_rom"] = _one_sided_sign_pvalue(
        paired["adaptive_l2_wins_vs_fixed_rom"], repetitions
    )
    paired["adaptive_nlpd_sign_test_pvalue_vs_fixed_rom"] = _one_sided_sign_pvalue(
        paired["adaptive_nlpd_wins_vs_fixed_rom"], repetitions
    )

    control_selection_counts = None
    control_metrics_path = selection_cfg.get("control_metrics_path")
    if control_metrics_path:
        control_record = json.loads((_ROOT / control_metrics_path).read_text())
        control_selection_counts = control_record["metrics"]["selection_counts"]

    out = _ROOT / cfg["output_dir"]
    _plot(
        out / "figures",
        summary,
        selection_counts,
        repetitions,
        control_selection_counts=control_selection_counts,
    )
    metrics = {
        "selection_uses_reference_field": False,
        "complete_selection_repeated": True,
        "truth_discrepancy_modes": int(truth_discrepancy_modes),
        "truth_discrepancy_spans_all_reference_modes": bool(
            truth_discrepancy_modes == n_truth
        ),
        "representation_dimensions": dimensions,
        "repetitions": int(repetitions),
        "commissioning_trajectories_per_repetition": int(n_commissioning),
        "selection_counts": selection_counts,
        "matched_control_selection_counts": control_selection_counts,
        "component_pattern_counts": {
            ",".join(f"{value:g}" for value in pattern): int(count)
            for pattern, count in sorted(pattern_counts.items())
        },
        "summary": summary,
        "paired": paired,
        "selections": selections,
        "per_realisation": raw,
    }
    path = write_metrics(
        out / "metrics.json",
        metrics,
        config=cfg,
        seed=seed,
        config_hash=config_hash(cfg),
    )

    print("E15 adaptive representation enrichment")
    print(f"  repeated commissioning selections : {repetitions}")
    print(f"  dimension selections              : {selection_counts}")
    print(f"  component patterns                : {metrics['component_pattern_counts']}")
    for name, values in summary.items():
        print(
            f"  {name:22s} coverage={values['coverage_95']['mean']:.3f} "
            f"NLPD={values['nlpd']['mean']:.3f} relL2={values['relative_l2']['mean']:.4f} "
            f"halfwidth={values['mean_interval_halfwidth']['mean']:.3e}"
        )
    print(
        "  adaptive paired wins vs fixed ROM: "
        f"L2 {paired['adaptive_l2_wins_vs_fixed_rom']}/{repetitions}, "
        f"NLPD {paired['adaptive_nlpd_wins_vs_fixed_rom']}/{repetitions}"
    )
    print(f"  metrics -> {path}")


if __name__ == "__main__":
    main()
