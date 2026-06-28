#!/usr/bin/env python
"""Experiment E1 — 1D heat benchmark (HANDOFF Phase 3).

Demonstrates Calibrate -> Assimilate -> Monitor -> Decide on the controlled 1D case,
the cheapest place to falsify the idea. Probes H1 (conditioning), H2 (UQ calibration),
H4 (innovation triple-use), H5 (identifiability commissioning vs sparse).

Outputs: figures F1-F4 + F8 (reliability) + F9 (innovation hist) and a metrics JSON
that fully regenerates every figure (HANDOFF §6.2).

Run:  python experiments/e1_heat1d/run_e1.py --config configs/e1_heat1d.yaml
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np

# make src importable whether run from repo root or elsewhere
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from rfmdt.utils import set_seed, load_config, config_hash, write_metrics
from rfmdt.features import Heat1DExactFeatures
from rfmdt.engine import RecursiveTwin, EngineConfig
from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.calibration import calibrate_scalar
from rfmdt.monitoring import detection_metrics, per_sensor_scores
from rfmdt.figure_style import OKABE_ITO, clean_axis, label_panels, save_figure


def factory(M):
    return lambda t0, kappa: Heat1DExactFeatures(M=M, kappa=kappa, t0=t0)


def build_twin(cfg):
    e = cfg["engine"]
    ec = EngineConfig(M=e["M"], lam=float(e["lam"]), sigma_Q=float(e["sigma_Q"]),
                      gate=float(e["gate"]), n_interface=int(e.get("n_interface", 0)))
    return RecursiveTwin(factory(e["M"]), ec)


def field_error_vs_time(twin, run, prob, x_grid, times):
    """Return arrays (times, max_abs_err, l2_err) of the reconstruction over space at each time."""
    maxe, l2e = [], []
    for t in times:
        tq = np.full_like(x_grid, t)
        mean, _ = twin.predict(run, x_grid, tq)
        truth = prob.field(x_grid, tq)
        err = np.abs(mean - truth)
        maxe.append(float(np.nanmax(err)))
        l2e.append(float(np.sqrt(np.nanmean(err ** 2))))
    return np.array(times), np.array(maxe), np.array(l2e)


def coverage_and_nlpd(twin, run, prob, x_grid, query_times, nominal=0.95):
    """H2: empirical credible-band coverage + NLPD + reliability-diagram data + field z-scores."""
    zs = []
    nlpd_terms = []
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean, std = twin.predict(run, x_grid, tq)
        truth = prob.field(x_grid, tq)
        std = np.maximum(std, 1e-12)
        z = (truth - mean) / std
        zs.append(z)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2) + 0.5 * (truth - mean) ** 2 / std ** 2)
    z = np.concatenate(zs)
    nlpd = float(np.mean(np.concatenate(nlpd_terms)))
    halfwidth = norm.ppf(0.5 + nominal / 2.0)
    coverage = float(np.mean(np.abs(z) <= halfwidth))
    # reliability diagram: nominal vs empirical central-interval coverage
    levels = np.linspace(0.05, 0.99, 20)
    emp = np.array([np.mean(np.abs(z) <= norm.ppf(0.5 + p / 2.0)) for p in levels])
    return dict(coverage=coverage, nominal=nominal, nlpd=nlpd,
                z_field=z.tolist(), rel_levels=levels.tolist(), rel_emp=emp.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    chash = config_hash(cfg)
    seed = int(cfg["seed"])
    rng = set_seed(seed)

    out = os.path.join(_ROOT, cfg.get("output_dir", "results/e1_heat1d"))
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    prob = Heat1DProblem(kappa_true=float(cfg["problem"]["kappa_true"]),
                         ic_coeffs={int(k): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()},
                         T=float(cfg["problem"]["T"]))
    edges = cfg["blocks"]["edges"]
    twin = build_twin(cfg)
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)
    M = cfg["engine"]["M"]

    metrics = {"config_name": cfg.get("name"), "kappa_true": prob.kappa_true}
    figdata = {}

    # ---------------- 1) CALIBRATE (commissioning, dense) ----------------
    comm = cfg["commissioning"]
    samp_comm = prob.sample(comm["sensors_x"], comm["times"], float(comm["noise"]), rng)
    blocks_comm = make_blocks(edges, samp_comm)
    cal = calibrate_scalar(twin, ic, blocks_comm,
                           bounds=tuple(cfg["calibration"]["bounds"]),
                           n_grid=int(cfg["calibration"]["n_grid"]))
    kappa_hat = cal.kappa_hat
    metrics["calibration"] = dict(
        kappa_hat=kappa_hat, ci95=list(cal.ci95), laplace_std=cal.laplace_std,
        loglik_max=cal.loglik_max, n_obs=int(samp_comm["sx"].size),
        truth_in_ci=bool(cal.ci95[0] <= prob.kappa_true <= cal.ci95[1]))
    figdata["cal_grid_kappa"] = cal.grid_kappa.tolist()
    figdata["cal_grid_loglik"] = cal.grid_loglik.tolist()

    # H5: identifiability with SPARSE sensors (online positions, dense times) vs commissioning
    onl = cfg["online"]
    samp_sparse = prob.sample(onl["sensors_x"], comm["times"], float(comm["noise"]), rng)
    cal_sparse = calibrate_scalar(twin, ic, make_blocks(edges, samp_sparse),
                                  bounds=tuple(cfg["calibration"]["bounds"]),
                                  n_grid=int(cfg["calibration"]["n_grid"]))
    metrics["H5_identifiability"] = dict(
        commissioning_ci_width=float(cal.ci95[1] - cal.ci95[0]),
        sparse_ci_width=float(cal_sparse.ci95[1] - cal_sparse.ci95[0]),
        sparse_kappa_hat=cal_sparse.kappa_hat)

    # ---------------- 2) ASSIMILATE + UQ (clean online, no fault) ----------------
    samp_clean = prob.sample(onl["sensors_x"], onl["times"], float(onl["noise"]), rng)
    blocks_clean = make_blocks(edges, samp_clean)
    run_clean = twin.run(ic, blocks_clean, kappa_hat, gate=None)
    x_grid = np.linspace(0.02, 0.98, 97)
    uq = coverage_and_nlpd(twin, run_clean, prob, x_grid,
                           cfg["uq"]["query_times"], float(cfg["uq"]["coverage_nominal"]))
    metrics["H2_uq"] = dict(coverage=uq["coverage"], nominal=uq["nominal"], nlpd=uq["nlpd"])
    # innovation histogram (H2/H4): standardised innovations should be ~ N(0,1)
    z_innov_clean = np.array([r["z"] for r in run_clean.innov])
    metrics["innovation_clean"] = dict(mean=float(np.mean(z_innov_clean)),
                                       std=float(np.std(z_innov_clean)),
                                       n=int(z_innov_clean.size))
    figdata["z_field"] = uq["z_field"]
    figdata["rel_levels"] = uq["rel_levels"]
    figdata["rel_emp"] = uq["rel_emp"]
    figdata["z_innov_clean"] = z_innov_clean.tolist()

    # condition number of the engine design (H1 seed; PDE-exact path)
    metrics["H1_condition_number"] = float(run_clean.blocks[0].post.condition_number())

    # ---------------- 3) MONITOR + DECIDE (fault, gated vs ungated) ----------------
    fault = [dict(x=float(cfg["fault"]["x"]), t_start=float(cfg["fault"]["t_start"]),
                  bias=float(cfg["fault"]["bias"]))]
    samp_fault = prob.sample(onl["sensors_x"], onl["times"], float(onl["noise"]), rng, faults=fault)
    blocks_fault = make_blocks(edges, samp_fault)
    run_ungated = twin.run(ic, blocks_fault, kappa_hat, gate=None)
    run_gated = twin.run(ic, blocks_fault, kappa_hat, gate=float(cfg["engine"]["gate"]))

    times_fine = np.linspace(0.02, 0.5, 49)
    _, maxe_ung, l2_ung = field_error_vs_time(twin, run_ungated, prob, x_grid, times_fine)
    _, maxe_gat, l2_gat = field_error_vs_time(twin, run_gated, prob, x_grid, times_fine)
    # error at t = 0.5 (reference target)
    i_T = int(np.argmin(np.abs(times_fine - 0.5)))
    metrics["H4_gating"] = dict(
        max_err_ungated_T=float(maxe_ung[i_T]), max_err_gated_T=float(maxe_gat[i_T]),
        l2_ungated_T=float(l2_ung[i_T]), l2_gated_T=float(l2_gat[i_T]))

    # detection metrics: a datum is faulty if at the fault sensor and t >= t_start
    fx, ft = float(cfg["fault"]["x"]), float(cfg["fault"]["t_start"])
    is_fault = lambda r: (abs(r["x"] - fx) < 1e-9) and (r["t"] >= ft - 1e-12)
    det = detection_metrics(run_ungated.innov, is_fault, thr=float(cfg["engine"]["gate"]))
    metrics["H4_detection"] = det
    z_fault = [r["z"] for r in run_ungated.innov if is_fault(r)]
    metrics["H4_detection"]["max_z_at_fault"] = float(np.max(np.abs(z_fault))) if z_fault else None
    metrics["H4_isolation"] = {str(k): v for k, v in per_sensor_scores(run_ungated.innov).items()}

    # decide: risk of exceedance somewhere at final time (demo of the Decide stage)
    from rfmdt.decision import field_exceedance_map, decide
    pex = field_exceedance_map(twin, run_gated, x_grid, 0.5, u_crit=0.15)
    metrics["decide_demo"] = dict(u_crit=0.15, max_exceed_prob=float(np.max(pex)),
                                  action=decide(float(np.max(np.abs([r['z'] for r in run_gated.innov]))),
                                                float(np.max(pex)))["action"])

    figdata["times_fine"] = times_fine.tolist()
    figdata["maxe_ungated"] = maxe_ung.tolist()
    figdata["maxe_gated"] = maxe_gat.tolist()
    figdata["innov_fault"] = [dict(t=r["t"], x=r["x"], z=r["z"]) for r in run_ungated.innov]

    # ---------------- figures ----------------
    _fig_calibration(figdir, cal, prob)
    _fig_field_bands(figdir, twin, run_clean, prob, x_grid, cfg["uq"]["query_times"])
    _fig_innovation(figdir, run_ungated.innov, float(cfg["engine"]["gate"]), fx, ft)
    _fig_gated_vs_ungated(figdir, times_fine, maxe_ung, maxe_gat)
    _fig_reliability(figdir, uq["rel_levels"], uq["rel_emp"])
    _fig_innov_hist(figdir, z_innov_clean)

    metrics["figdata"] = figdata
    path = write_metrics(os.path.join(out, "metrics.json"), metrics,
                         config=cfg, seed=seed, config_hash=chash)

    # ---------------- honest stdout summary ----------------
    print("=" * 70)
    print("E1 RESULTS (honest)")
    print(f"  kappa_true              = {prob.kappa_true}")
    print(f"  kappa_hat (commission)  = {kappa_hat:.5f}  CI95={tuple(round(c,5) for c in cal.ci95)}"
          f"  laplace_std={cal.laplace_std:.5f}  truth_in_CI={metrics['calibration']['truth_in_ci']}")
    print(f"  H5 CI width comm/sparse = {metrics['H5_identifiability']['commissioning_ci_width']:.4f}"
          f" / {metrics['H5_identifiability']['sparse_ci_width']:.4f}")
    print(f"  H2 coverage(95%)        = {uq['coverage']:.3f}   NLPD={uq['nlpd']:.4f}")
    print(f"  H2 innovation z (clean) = mean {metrics['innovation_clean']['mean']:+.3f}"
          f"  std {metrics['innovation_clean']['std']:.3f}")
    print(f"  H1 cond number (block0) = {metrics['H1_condition_number']:.3e}")
    print(f"  H4 fault max|z|         = {metrics['H4_detection']['max_z_at_fault']}")
    print(f"  H4 detection rate / FAR = {det['detection_rate']} / {det['false_alarm_rate']}")
    print(f"  H4 max err @T ung/gated = {metrics['H4_gating']['max_err_ungated_T']:.4f}"
          f" / {metrics['H4_gating']['max_err_gated_T']:.4f}")
    print(f"  metrics -> {path}")
    print("=" * 70)


# ----------------------------- figure helpers -----------------------------
def _fig_calibration(figdir, cal, prob):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(cal.grid_kappa, cal.grid_loglik, "-", lw=1.4, color=OKABE_ITO["blue"])
    ax.axvline(cal.kappa_hat, color=OKABE_ITO["vermillion"], ls="--", lw=1.0, label=fr"$\hat\alpha$={cal.kappa_hat:.4f}")
    ax.axvline(prob.kappa_true, color="k", ls=":", label=fr"$\alpha_{{\mathrm{{true}}}}$={prob.kappa_true}")
    ax.axvspan(cal.ci95[0], cal.ci95[1], color=OKABE_ITO["vermillion"], alpha=0.15, label="95% CI")
    ax.set_xlabel(r"$\alpha$"); ax.set_ylabel("prequential log-likelihood")
    clean_axis(ax, grid=True); ax.legend()
    fig.tight_layout(); save_figure(fig, figdir, "F1_calibration.png"); plt.close(fig)


def _fig_field_bands(figdir, twin, run, prob, x_grid, query_times):
    fig, axes = plt.subplots(1, len(query_times), figsize=(3.4 * len(query_times), 3.2), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), query_times):
        tq = np.full_like(x_grid, t)
        mean, std = twin.predict(run, x_grid, tq)
        truth = prob.field(x_grid, tq)
        lo = mean - 1.96 * std
        hi = mean + 1.96 * std
        ax.fill_between(x_grid, lo, hi, alpha=0.45, color=OKABE_ITO["sky"], label="95% credible band", zorder=1)
        ax.plot(x_grid, mean, color=OKABE_ITO["blue"], lw=1.05, label="posterior mean", zorder=3)
        ax.plot(x_grid, lo, color=OKABE_ITO["sky"], lw=1.15, alpha=0.95, zorder=4)
        ax.plot(x_grid, hi, color=OKABE_ITO["sky"], lw=1.15, alpha=0.95, zorder=4)
        ax.plot(x_grid, truth, "k--", lw=0.95, label="truth", zorder=5)
        ax.set_title(f"t={t}"); ax.set_xlabel("x")
        clean_axis(ax, grid=True)
    np.atleast_1d(axes)[0].set_ylabel(r"$u(x,t)$"); np.atleast_1d(axes)[0].legend(fontsize=7)
    label_panels(np.atleast_1d(axes))
    fig.tight_layout(); save_figure(fig, figdir, "F2_field_bands.png"); plt.close(fig)


def _fig_innovation(figdir, innov, gate, fx, ft):
    t = np.array([r["t"] for r in innov]); z = np.array([r["z"] for r in innov])
    x = np.array([r["x"] for r in innov])
    fault_mask = (np.abs(x - fx) < 1e-9) & (t >= ft - 1e-12)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.scatter(t[~fault_mask], z[~fault_mask], s=16, c=OKABE_ITO["blue"], alpha=0.8, label="nominal")
    ax.scatter(t[fault_mask], z[fault_mask], s=30, c=OKABE_ITO["vermillion"], marker="x", label="faulty sensor")
    ax.axhline(gate, color="k", ls="--", lw=0.8); ax.axhline(-gate, color="k", ls="--", lw=0.8)
    ax.axvline(ft, color=OKABE_ITO["vermillion"], ls=":", lw=0.9, label="fault onset")
    ax.set_xlabel(r"$t$"); ax.set_ylabel(r"standardised innovation $z$")
    clean_axis(ax, grid=True); ax.legend()
    fig.tight_layout(); save_figure(fig, figdir, "F3_innovation.png"); plt.close(fig)


def _fig_gated_vs_ungated(figdir, times, maxe_ung, maxe_gat):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(times, maxe_ung, color=OKABE_ITO["vermillion"], ls="-", label="ungated")
    ax.plot(times, maxe_gat, color=OKABE_ITO["blue"], ls="--", label="gated")
    ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$\max_x |\mathrm{error}|$")
    clean_axis(ax, grid=True); ax.legend()
    fig.tight_layout(); save_figure(fig, figdir, "F4_gated_vs_ungated.png"); plt.close(fig)


def _fig_reliability(figdir, levels, emp):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.plot(levels, emp, "o-", ms=3, color=OKABE_ITO["blue"])
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); clean_axis(ax, grid=True)
    fig.tight_layout(); save_figure(fig, figdir, "F8_reliability.png"); plt.close(fig)


def _fig_innov_hist(figdir, z):
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.hist(z, bins=20, density=True, alpha=0.65, color=OKABE_ITO["blue"], label="innovations")
    xx = np.linspace(-4, 4, 200); ax.plot(xx, norm.pdf(xx), "k-", lw=1.2, label=r"$N(0,1)$")
    ax.set_xlabel(r"standardised innovation $z$"); ax.set_ylabel("density")
    clean_axis(ax, grid=True); ax.legend()
    fig.tight_layout(); save_figure(fig, figdir, "F9_innovation_hist.png"); plt.close(fig)


if __name__ == "__main__":
    main()
