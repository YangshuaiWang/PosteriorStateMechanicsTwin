#!/usr/bin/env python
"""E14: representation-changing covariance transport under covariance misspecification.

Unlike E12, the truth discrepancy is nonstationary Matern-plus-local and is not
contained in the stationary low-rank RBF candidate family.  The online twin also
changes its retained wavenumbers and coefficient coordinates at every block.
Commissioning sensor innovations select scalar and structured interface models;
all field metrics use independent held-out process and sensor-noise realisations.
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
from rfmdt.engine import EngineConfig, ICSpec, RecursiveTwin
from rfmdt.features import Heat1DExactFeatures
from rfmdt.figure_style import OKABE_ITO, clean_jcp_axis, label_panels, save_figure, setup_jcp_style
from rfmdt.pdes import make_blocks
from rfmdt.utils import config_hash, load_config, write_metrics


def _block_times(edges, offsets):
    return np.asarray([edges[n] + off for n in range(len(edges) - 1) for off in offsets], float)


def _interface_points(cfg):
    count = int(cfg["engine"]["n_interface"])
    return np.linspace(0.0, 1.0, count + 2)[1:-1]


def _truth_covariance(cfg, points):
    """Dense nonstationary Matern-3/2 covariance plus a local discrepancy mode."""
    spec = cfg["problem"]["true_covariance"]
    points = np.asarray(points, float)
    distance = np.abs(points[:, None] - points[None, :])
    ell = float(spec["length_scale"])
    scaled = np.sqrt(3.0) * distance / ell
    matern = (1.0 + scaled) * np.exp(-scaled)
    strength = float(spec["nonstationary_strength"])
    amplitude = float(spec["corr_sigma"]) * (1.0 - 0.5 * strength + strength * points)
    covariance = np.outer(amplitude, amplitude) * matern
    centre = float(spec["local_centre"])
    width = float(spec["local_width"])
    local = np.exp(-0.5 * ((points - centre) / width) ** 2)
    covariance += float(spec["local_sigma"]) ** 2 * np.outer(local, local)
    covariance += float(spec["diag_sigma"]) ** 2 * np.eye(points.size)
    return 0.5 * (covariance + covariance.T)


def _mode_banks(cfg):
    ecfg = cfg["engine"]
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    m = int(ecfg["M"])
    low_count = int(ecfg["low_modes"])
    low = np.arange(1, low_count + 1, dtype=float)
    pool = np.arange(low_count + 1, int(ecfg["mode_pool_max"]) + 1, dtype=float)
    high_count = m - low_count
    stride = int(ecfg["mode_stride"])
    banks = []
    for block in range(len(edges) - 1):
        start = (stride * block) % pool.size
        high = pool[(start + np.arange(high_count)) % pool.size]
        banks.append(np.sort(np.concatenate([low, high])))
    return banks


@dataclass
class RotatedHeatFeatures:
    base: Heat1DExactFeatures
    rotation: np.ndarray

    @property
    def M(self):
        return self.base.M

    def phi(self, x, t):
        return self.base.phi(x, t) @ self.rotation


def _feature_factory(cfg):
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    banks = _mode_banks(cfg)
    rotations = []
    for block in range(len(banks)):
        rng = np.random.default_rng(int(cfg["engine"]["rotation_seed"]) + block)
        q, r = np.linalg.qr(rng.normal(size=(len(banks[block]), len(banks[block]))))
        q = q @ np.diag(np.where(np.diag(r) >= 0.0, 1.0, -1.0))
        rotations.append(q)

    def factory(t0, kappa):
        block = int(np.argmin(np.abs(edges[:-1] - float(t0))))
        base = Heat1DExactFeatures(
            M=len(banks[block]), kappa=float(kappa), t0=float(t0), wavenumbers=banks[block]
        )
        return RotatedHeatFeatures(base=base, rotation=rotations[block])

    return factory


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
        modes = np.arange(1, self.coefficients.shape[1] + 1, dtype=float)
        for block in range(len(self.edges) - 1):
            mask = owner == block
            if np.any(mask):
                feats = Heat1DExactFeatures(
                    M=modes.size, kappa=self.kappa, t0=float(self.edges[block]), wavenumbers=modes
                )
                out[mask] = feats.phi(xf[mask], tf[mask]) @ self.coefficients[block]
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
    modes = np.arange(1, int(cfg["problem"]["truth_modes"]) + 1, dtype=float)
    points = _interface_points(cfg)
    sine = np.sin(np.outer(points, modes * np.pi))
    covariance = _truth_covariance(cfg, points)
    factor = np.linalg.cholesky(covariance + 1.0e-12 * np.eye(points.size))
    coefficients = np.zeros((len(edges) - 1, modes.size), float)
    coefficients[0, :8] = [1.0, -0.45, 0.30, 0.16, -0.10, 0.06, 0.035, -0.025]
    for block in range(1, len(edges) - 1):
        dt = edges[block] - edges[block - 1]
        decay = np.exp(-kappa * (modes * np.pi) ** 2 * dt)
        previous = sine @ (coefficients[block - 1] * decay)
        target = previous + factor @ rng.normal(size=points.size)
        coefficients[block] = np.linalg.lstsq(sine, target, rcond=1.0e-10)[0]
    return BlockwiseHeatTruth(edges=edges, kappa=kappa, coefficients=coefficients)


def build_twin(cfg, covariance):
    ecfg = EngineConfig(
        M=int(cfg["engine"]["M"]),
        lam=float(cfg["engine"]["lam"]),
        sigma_Q=0.01,
        gate=None,
        n_interface=int(cfg["engine"]["n_interface"]),
        interface_covariance=covariance,
    )
    return RecursiveTwin(_feature_factory(cfg), ecfg)


def prepare_dataset(cfg, seed, regime):
    rng = np.random.default_rng(seed)
    truth = make_truth(cfg, rng)
    dcfg = cfg["data"]
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    if regime == "commissioning":
        sensors, offsets = dcfg["commissioning_sensors"], dcfg["commissioning_offsets"]
    else:
        sensors, offsets = dcfg["online_sensors"], dcfg["online_offsets"]
    sample = truth.sample(sensors, _block_times(edges, offsets), float(dcfg["noise"]), rng)
    blocks = make_blocks(edges, sample)
    nodes = np.linspace(0.0, 1.0, int(cfg["engine"]["n_interface"]) + 2)[1:-1]
    ic = truth.initial_condition(nodes, float(cfg["engine"]["ic_sigma"]))
    return truth, ic, blocks


@dataclass
class AggregateRun:
    loglik: float
    innov: list


def covariance_candidates(cfg):
    ccfg = cfg["calibration"]
    scalar = [StructuredInterfaceCovariance(diag_sigma=float(value)) for value in ccfg["scalar_sigmas"]]
    structured = candidate_grid(
        ccfg["diag_sigmas"], ccfg["corr_sigmas"], ccfg["length_scales"], ccfg["ranks"]
    )
    return scalar, [item for item in structured if item.corr_sigma > 0.0]


def calibrate(cfg, commissioning, candidates):
    kappa = float(cfg["problem"]["kappa"])

    def replay(candidate):
        twin = build_twin(cfg, candidate)
        runs = [twin.run(ic, blocks, kappa, gate=None) for _, ic, blocks in commissioning]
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
    nlpd = 0.5 * np.log(2.0 * np.pi * std**2) + 0.5 * z**2
    innov = np.asarray([item["z"] for item in run.innov], float)
    return {
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(target)),
        "coverage_95": float(np.mean(np.abs(z) <= norm.ppf(0.975))),
        "nlpd": float(np.mean(nlpd)),
        "innovation_mean": float(np.mean(innov)),
        "innovation_std": float(np.std(innov)),
        "loglik": float(run.loglik),
    }


def aggregate(records):
    return {
        key: {
            "mean": float(np.mean([row[key] for row in records])),
            "std": float(np.std([row[key] for row in records], ddof=1)) if len(records) > 1 else 0.0,
        }
        for key in records[0]
    }


def candidate_record(item):
    if isinstance(item, StructuredInterfaceCovariance):
        return {
            "label": item.label,
            "diag_sigma": item.diag_sigma,
            "corr_sigma": item.corr_sigma,
            "length_scale": item.length_scale,
            "rank": item.rank,
        }
    return {"label": "dense nonstationary Matern oracle"}


def representation_record(cfg):
    banks = _mode_banks(cfg)
    overlaps = []
    for left, right in zip(banks[:-1], banks[1:]):
        a, b = set(left.tolist()), set(right.tolist())
        overlaps.append(len(a & b) / len(a | b))
    return {
        "block_mode_banks": [bank.astype(int).tolist() for bank in banks],
        "mean_consecutive_jaccard": float(np.mean(overlaps)),
        "coefficient_rotation_changes_each_block": True,
        "truth_modes": int(cfg["problem"]["truth_modes"]),
        "twin_modes": int(cfg["engine"]["M"]),
    }


def plot_results(figdir, summary):
    font_scale = 6.0 / 5.0
    setup_jcp_style(font_scale=font_scale)
    keys = ["fixed_scalar", "calibrated_scalar", "calibrated_structured", "dense_oracle"]
    labels = ["fixed\nscalar", "calibrated\nscalar", "calibrated\nstructured", "dense\noracle"]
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
    save_figure(fig, figdir, "F15_representation_handoff_stress.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(_ROOT, "configs", "e14_representation_handoff.yaml"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    n_comm = 1 if args.smoke else int(cfg["data"]["commissioning_realisations"])
    n_test = 2 if args.smoke else int(cfg["data"]["test_realisations"])
    commissioning = [prepare_dataset(cfg, seed + 1000 + i, "commissioning") for i in range(n_comm)]
    scalar_grid, structured_grid = covariance_candidates(cfg)
    if args.smoke:
        scalar_grid = scalar_grid[:3]
        structured_grid = structured_grid[::max(1, len(structured_grid) // 8)][:8]
    best_scalar, scalar_scores = calibrate(cfg, commissioning, scalar_grid)
    best_structured, structured_scores = calibrate(cfg, commissioning, structured_grid)

    points = _interface_points(cfg)
    dense_oracle = _truth_covariance(cfg, points)
    methods = {
        "fixed_scalar": StructuredInterfaceCovariance(diag_sigma=0.006),
        "calibrated_scalar": best_scalar,
        "calibrated_structured": best_structured,
        "dense_oracle": dense_oracle,
    }
    raw = {key: [] for key in methods}
    kappa = float(cfg["problem"]["kappa"])
    for run_id in range(n_test):
        truth, ic, blocks = prepare_dataset(cfg, seed + 10000 + run_id, "online")
        for key, covariance in methods.items():
            twin = build_twin(cfg, covariance)
            run = twin.run(ic, blocks, kappa, gate=None)
            raw[key].append(field_metrics(twin, run, truth, cfg))
    summary = {key: aggregate(records) for key, records in raw.items()}

    out = os.path.join(_ROOT, cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    plot_results(os.path.join(out, "figures"), summary)
    metrics = {
        "selection_uses_reference_field": False,
        "truth_covariance_in_candidate_family": False,
        "representation_changes_between_blocks": True,
        "commissioning_realisations": n_comm,
        "heldout_realisations": n_test,
        "representation": representation_record(cfg),
        "selected_scalar": candidate_record(best_scalar),
        "selected_structured": candidate_record(best_structured),
        "dense_oracle": candidate_record(dense_oracle),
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
    path = write_metrics(
        os.path.join(out, "metrics.json"), metrics, config=cfg, seed=seed, config_hash=config_hash(cfg)
    )
    print("E14 representation-changing covariance transport")
    print(f"  selected scalar     : {best_scalar.label}")
    print(f"  selected structured : {best_structured.label}")
    for key, values in summary.items():
        print(
            f"  {key:22s} coverage={values['coverage_95']['mean']:.3f} "
            f"NLPD={values['nlpd']['mean']:.3f} relL2={values['relative_l2']['mean']:.4f} "
            f"innov_std={values['innovation_std']['mean']:.3f}"
        )
    print(f"  metrics -> {path}")


if __name__ == "__main__":
    main()
