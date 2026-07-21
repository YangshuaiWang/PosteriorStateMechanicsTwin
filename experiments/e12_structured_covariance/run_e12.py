#!/usr/bin/env python
"""E12: sensor-calibrated structured covariance transport.

The truth is a sequence of PDE-exact heat-equation blocks separated by draws
from a known correlated interface discrepancy.  Candidate covariance models
are selected using commissioning sensor innovations only.  Reported field
metrics use independent process/noise realisations and are never used in model
selection.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from rfmdt.assimilation import StructuredInterfaceCovariance, candidate_grid
from rfmdt.calibration import best_interface_covariance
from rfmdt.engine import BlockData, EngineConfig, ICSpec, RecursiveTwin
from rfmdt.features import Heat1DExactFeatures
from rfmdt.figure_style import OKABE_ITO, clean_jcp_axis, label_panels, save_figure, setup_jcp_style
from rfmdt.pdes import make_blocks
from rfmdt.utils import config_hash, load_config, write_metrics


def _block_times(edges, offsets):
    return np.asarray([edges[n] + off for n in range(len(edges) - 1) for off in offsets], float)


@dataclass
class BlockwiseHeatTruth:
    edges: np.ndarray
    kappa: float
    coefficients: np.ndarray

    def field(self, x, t):
        x = np.asarray(x, float)
        t = np.asarray(t, float)
        x, t = np.broadcast_arrays(x, t)
        shape = x.shape
        xf, tf = x.ravel(), t.ravel()
        owner = np.searchsorted(self.edges, tf, side="right") - 1
        owner = np.clip(owner, 0, len(self.edges) - 2)
        out = np.empty_like(xf)
        for n in range(len(self.edges) - 1):
            mask = owner == n
            if np.any(mask):
                feats = Heat1DExactFeatures(
                    M=self.coefficients.shape[1], kappa=self.kappa, t0=float(self.edges[n])
                )
                out[mask] = feats.phi(xf[mask], tf[mask]) @ self.coefficients[n]
        return out.reshape(shape)

    def initial_condition(self, nodes, sigma):
        nodes = np.asarray(nodes, float)
        return ICSpec(nodes, self.field(nodes, np.zeros_like(nodes)), float(sigma))

    def sample(self, sensors, times, noise, rng):
        xx, tt = np.meshgrid(np.asarray(sensors, float), np.asarray(times, float), indexing="ij")
        sx, st = xx.ravel(), tt.ravel()
        clean = self.field(sx, st)
        return {
            "sx": sx,
            "st": st,
            "sy": clean + rng.normal(0.0, noise, clean.size),
            "ssigma": np.full(clean.size, noise),
            "clean": clean,
        }


def make_truth(cfg, rng):
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    kappa = float(cfg["problem"]["kappa"])
    m = int(cfg["engine"]["M"])
    n_iface = int(cfg["engine"]["n_interface"])
    if n_iface != m:
        raise ValueError("E12 uses a square sine interface map so the imposed discrepancy is exact")
    points = np.linspace(0.0, 1.0, n_iface + 2)[1:-1]
    modes = np.arange(1, m + 1, dtype=float)
    sine = np.sin(np.outer(points, modes * np.pi))

    coeff = np.zeros((len(edges) - 1, m), float)
    coeff[0, :6] = [1.0, -0.45, 0.30, 0.16, -0.10, 0.06]
    qcfg = cfg["problem"]["true_covariance"]
    q_true = StructuredInterfaceCovariance(**qcfg)
    q_factor = q_true.lowrank_factor(points)
    for n in range(1, len(edges) - 1):
        dt = edges[n] - edges[n - 1]
        decay = np.exp(-kappa * (modes * np.pi) ** 2 * dt)
        previous_field = sine @ (coeff[n - 1] * decay)
        discrepancy = q_true.diag_sigma * rng.normal(size=n_iface)
        if q_factor.shape[1]:
            discrepancy += q_factor @ rng.normal(size=q_factor.shape[1])
        coeff[n] = np.linalg.solve(sine, previous_field + discrepancy)
    return BlockwiseHeatTruth(edges=edges, kappa=kappa, coefficients=coeff)


def build_twin(cfg, covariance):
    m = int(cfg["engine"]["M"])
    ecfg = EngineConfig(
        M=m,
        lam=float(cfg["engine"]["lam"]),
        sigma_Q=float(covariance.diag_sigma),
        gate=None,
        n_interface=int(cfg["engine"]["n_interface"]),
        interface_covariance=covariance,
    )
    factory = lambda t0, kappa: Heat1DExactFeatures(M=m, kappa=kappa, t0=t0)
    return RecursiveTwin(factory, ecfg)


def prepare_dataset(cfg, seed, regime):
    rng = np.random.default_rng(seed)
    truth = make_truth(cfg, rng)
    dcfg = cfg["data"]
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    if regime == "commissioning":
        sensors = dcfg["commissioning_sensors"]
        offsets = dcfg["commissioning_offsets"]
    else:
        sensors = dcfg["online_sensors"]
        offsets = dcfg["online_offsets"]
    sample = truth.sample(sensors, _block_times(edges, offsets), float(dcfg["noise"]), rng)
    blocks = make_blocks(edges, sample)
    nodes = np.linspace(0.0, 1.0, int(cfg["engine"]["M"]) + 2)[1:-1]
    ic = truth.initial_condition(nodes, float(cfg["engine"]["ic_sigma"]))
    return truth, ic, blocks


@dataclass
class AggregateRun:
    loglik: float
    innov: list


def covariance_candidates(cfg):
    ccfg = cfg["calibration"]
    scalar = [StructuredInterfaceCovariance(diag_sigma=float(s)) for s in ccfg["scalar_sigmas"]]
    structured = candidate_grid(
        ccfg["diag_sigmas"], ccfg["corr_sigmas"], ccfg["length_scales"], ccfg["ranks"]
    )
    structured = [item for item in structured if item.corr_sigma > 0.0]
    return scalar, structured


def calibrate(cfg, commissioning_sets, candidates):
    kappa = float(cfg["problem"]["kappa"])

    def replay(candidate):
        twin = build_twin(cfg, candidate)
        runs = [twin.run(ic, blocks, kappa, gate=None) for _, ic, blocks in commissioning_sets]
        return AggregateRun(
            loglik=float(sum(run.loglik for run in runs)),
            innov=[record for run in runs for record in run.innov],
        )

    return best_interface_covariance(replay, candidates)


def field_metrics(twin, run, truth, cfg):
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    x = np.linspace(0.01, 0.99, int(cfg["data"]["query_nodes"]))
    times = _block_times(edges, cfg["data"]["query_offsets"])
    xx, tt = np.meshgrid(x, times, indexing="ij")
    xf, tf = xx.ravel(), tt.ravel()
    mean, std = twin.predict(run, xf, tf)
    target = truth.field(xf, tf)
    std = np.maximum(std, 1.0e-12)
    error = target - mean
    z = error / std
    nlpd = 0.5 * np.log(2.0 * np.pi * std ** 2) + 0.5 * z ** 2
    innov = np.asarray([item["z"] for item in run.innov], float)
    return {
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(target)),
        "coverage_95": float(np.mean(np.abs(z) <= norm.ppf(0.975))),
        "nlpd": float(np.mean(nlpd)),
        "mean_std": float(np.mean(std)),
        "innovation_mean": float(np.mean(innov)),
        "innovation_std": float(np.std(innov)),
        "loglik": float(run.loglik),
    }


def aggregate(records):
    keys = records[0].keys()
    return {
        key: {
            "mean": float(np.mean([row[key] for row in records])),
            "std": float(np.std([row[key] for row in records], ddof=1)) if len(records) > 1 else 0.0,
        }
        for key in keys
    }


def candidate_record(item):
    return {
        "label": item.label,
        "diag_sigma": item.diag_sigma,
        "corr_sigma": item.corr_sigma,
        "length_scale": item.length_scale,
        "rank": item.rank,
    }


def plot_results(path, summary):
    font_scale = 6.0 / 5.0
    setup_jcp_style(font_scale=font_scale)
    labels = ["fixed\nscalar", "calibrated\nscalar", "calibrated\nstructured", "oracle\nstructured"]
    keys = ["fixed_scalar", "calibrated_scalar", "calibrated_structured", "oracle_structured"]
    panels = [
        ("coverage_95", "empirical 95% coverage", 0.95),
        ("nlpd", "field NLPD", None),
        ("relative_l2", "relative $L^2$ error", None),
        ("innovation_std", "innovation standard deviation", 1.0),
    ]
    colors = [OKABE_ITO["gray"], OKABE_ITO["orange"], OKABE_ITO["blue"], OKABE_ITO["green"]]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.5), constrained_layout=True)
    for ax, (metric, ylabel, reference) in zip(axes.ravel(), panels):
        means = [summary[key][metric]["mean"] for key in keys]
        errors = [summary[key][metric]["std"] for key in keys]
        xpos = np.arange(len(keys))
        ax.bar(
            xpos,
            means,
            yerr=errors,
            color=colors,
            edgecolor="0.20",
            linewidth=0.5,
            capsize=3.0,
            error_kw={"elinewidth": 1.0, "capthick": 1.0},
            alpha=0.92,
        )
        if reference is not None:
            ax.axhline(reference, color="0.20", linestyle="--", linewidth=1.0)
        ax.set_xticks(xpos, labels)
        ax.set_ylabel(ylabel)
        ax.margins(x=0.06)
        clean_jcp_axis(ax)
    label_panels(
        axes.ravel(),
        labels=["(a)", "(b)", "(c)", "(d)"],
        fontsize=10.5 * font_scale,
    )
    fig.align_ylabels(axes[:, 0])
    save_figure(fig, path, "F12_structured_covariance_validation.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(_ROOT, "configs", "e12_structured_covariance.yaml"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    n_comm = 1 if args.smoke else int(cfg["data"]["commissioning_realisations"])
    n_test = 3 if args.smoke else int(cfg["data"]["test_realisations"])
    out = os.path.join(_ROOT, cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    os.makedirs(out, exist_ok=True)

    commissioning = [prepare_dataset(cfg, seed + 1000 + i, "commissioning") for i in range(n_comm)]
    scalar_grid, structured_grid = covariance_candidates(cfg)
    best_scalar, scalar_scores = calibrate(cfg, commissioning, scalar_grid)
    best_structured, structured_scores = calibrate(cfg, commissioning, structured_grid)

    qcfg = cfg["problem"]["true_covariance"]
    oracle = StructuredInterfaceCovariance(**qcfg)
    fixed = StructuredInterfaceCovariance(diag_sigma=0.005)
    methods = {
        "fixed_scalar": fixed,
        "calibrated_scalar": best_scalar,
        "calibrated_structured": best_structured,
        "oracle_structured": oracle,
    }
    raw = {key: [] for key in methods}
    kappa = float(cfg["problem"]["kappa"])
    for i in range(n_test):
        truth, ic, blocks = prepare_dataset(cfg, seed + 10000 + i, "online")
        for key, covariance in methods.items():
            twin = build_twin(cfg, covariance)
            run = twin.run(ic, blocks, kappa, gate=None)
            raw[key].append(field_metrics(twin, run, truth, cfg))

    summary = {key: aggregate(value) for key, value in raw.items()}
    metrics = {
        "selection_uses_reference_field": False,
        "commissioning_realisations": n_comm,
        "heldout_realisations": n_test,
        "true_covariance": candidate_record(oracle),
        "selected_scalar": candidate_record(best_scalar),
        "selected_structured": candidate_record(best_structured),
        "scalar_scores": [
            {**candidate_record(row.candidate), "loglik": row.loglik, "innovation_std": row.std_z}
            for row in scalar_scores
        ],
        "structured_top10": [
            {**candidate_record(row.candidate), "loglik": row.loglik, "innovation_std": row.std_z}
            for row in structured_scores[:10]
        ],
        "summary": summary,
        "per_realisation": raw,
    }
    plot_results(os.path.join(out, "figures"), summary)
    metrics_path = write_metrics(
        os.path.join(out, "metrics.json"), metrics, config=cfg, seed=seed, config_hash=config_hash(cfg)
    )
    print("E12 structured interface covariance")
    print(f"  selected scalar     : {best_scalar.label}")
    print(f"  selected structured : {best_structured.label}")
    for key in methods:
        s = summary[key]
        print(
            f"  {key:22s} coverage={s['coverage_95']['mean']:.3f} "
            f"NLPD={s['nlpd']['mean']:.3f} relL2={s['relative_l2']['mean']:.4f} "
            f"innov_std={s['innovation_std']['mean']:.3f}"
        )
    print(f"  metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
