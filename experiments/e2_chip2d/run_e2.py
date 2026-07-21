#!/usr/bin/env python
"""Experiment E2 — 2D chip thermal twin (HANDOFF Phase 4, FLAGSHIP).

Five tasks on  d_t u = kappa (u_xx+u_yy) + sum_m q_m g_m  on [0,1]^2 with sparse sensors:
  T1 full-field reconstruction from sparse sensors (+ field/uncertainty snapshots, coverage)
  T2 calibrate kappa (evidence loop) and source intensities q_m (closed-form posterior)
  T3 detect a drifting sensor (innovation gating; gated-vs-ungated field error)
  T4 detect an UNKNOWN hot spot (unmodeled source -> spatial innovation pattern -> isolation)
  T5 predict max-temperature risk  P(max_x u(x, t+dt) > u_crit | D_t)
Plus an H3 long-horizon stability stress test over many blocks.

Run: python experiments/e2_chip2d/run_e2.py --config configs/e2_chip2d.yaml
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from rfmdt.utils import set_seed, load_config, config_hash, write_metrics
from rfmdt.features.pde_exact_2d import Heat2DExactFeatures
from rfmdt.engine_nd import RecursiveTwinND, EngineConfigND
from rfmdt.pdes.heat2d import Heat2DProblem, make_blocks_nd
from rfmdt.calibration import calibrate_scalar
from rfmdt.monitoring import detection_metrics, per_sensor_scores
from rfmdt.figure_style import OKABE_ITO, add_colorbar, clean_axis, label_panels, save_figure


def build_problem(cfg):
    ic = {tuple(int(i) for i in k.split(",")): float(v) for k, v in cfg["problem"]["ic_coeffs"].items()}
    return Heat2DProblem(kappa_true=float(cfg["problem"]["kappa_true"]),
                         ic_coeffs=ic, sources=[dict(s) for s in cfg["problem"]["sources"]],
                         T=float(cfg["problem"]["T"]), K_truth=int(cfg["problem"]["K_truth"]))


def build_twin(cfg):
    K = int(cfg["engine"]["K"])
    eng_sources = [dict(x=s["x"], y=s["y"], width=s["width"], h=1.0) for s in cfg["problem"]["sources"]]
    M = K * K + len(eng_sources)
    side = int(cfg["engine"]["iface_side"])
    gi = np.linspace(0, 1, side + 2)[1:-1]
    IX, IY = np.meshgrid(gi, gi, indexing="ij")
    iface = np.column_stack([IX.ravel(), IY.ravel()])
    ec = EngineConfigND(M=M, interface_points=iface, lam=float(cfg["engine"]["lam"]),
                        sigma_Q=float(cfg["engine"]["sigma_Q"]), gate=float(cfg["engine"]["gate"]))
    ff = lambda t0, kappa: Heat2DExactFeatures(K=K, kappa=kappa, t0=t0, sources=eng_sources)
    return RecursiveTwinND(ff, ec), M, K


def grid_points(n=30, lo=0.05, hi=0.95):
    g = np.linspace(lo, hi, n)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    return np.column_stack([GX.ravel(), GY.ravel()]), GX, GY, g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    chash = config_hash(cfg); seed = int(cfg["seed"]); rng = set_seed(seed)
    out = os.path.join(_ROOT, cfg.get("output_dir", "results/e2_chip2d"))
    figdir = os.path.join(out, "figures"); os.makedirs(figdir, exist_ok=True)

    prob = build_problem(cfg)
    twin, M, K = build_twin(cfg)
    n_modes = K * K
    edges = cfg["blocks"]["edges"]
    sensor_P = np.array(cfg["sensors"]["positions"], float)
    times = np.array(cfg["sensors"]["times"], float)
    noise = float(cfg["sensors"]["noise"])
    ic = prob.ic_spec(11, 1e-3)
    metrics = {"name": cfg.get("name"), "kappa_true": prob.kappa_true,
               "M": M, "K": K, "n_sensors": int(sensor_P.shape[0])}
    figd = {}

    # ---------- T2: calibrate kappa (on clean data) ----------
    samp_clean = prob.sample(sensor_P, times, noise, rng)
    blocks_clean = make_blocks_nd(edges, samp_clean)
    cal = calibrate_scalar(twin, ic, blocks_clean,
                           bounds=tuple(cfg["calibration"]["bounds"]),
                           n_grid=int(cfg["calibration"]["n_grid"]))
    kappa_hat = cal.kappa_hat
    run_clean = twin.run(ic, blocks_clean, kappa_hat, gate=None)
    q_mu, q_sd = twin.source_estimate(run_clean.blocks[-1], n_modes=n_modes)
    q_true = [s["intensity"] for s in prob.sources]
    metrics["T2_calibration"] = dict(
        kappa_hat=kappa_hat, ci95=list(cal.ci95), laplace_std=cal.laplace_std,
        truth_in_ci=bool(cal.ci95[0] <= prob.kappa_true <= cal.ci95[1]),
        source_true=q_true, source_est=q_mu.tolist(), source_sd=q_sd.tolist())
    figd["cal_grid_kappa"] = cal.grid_kappa.tolist(); figd["cal_grid_loglik"] = cal.grid_loglik.tolist()
    if cal.profile_kappa is not None and cal.profile_loglik is not None:
        figd["cal_profile_kappa"] = cal.profile_kappa.tolist()
        figd["cal_profile_loglik"] = cal.profile_loglik.tolist()

    # ---------- T1: full-field reconstruction + coverage ----------
    Pq, GX, GY, gax = grid_points(30)
    def cov_at(run, t):
        mean, std = twin.predict(run, Pq, np.full(Pq.shape[0], t))
        truth = prob.field(Pq, t); std = np.maximum(std, 1e-12)
        z = (truth - mean) / std
        return mean, std, truth, z
    zs = []; nlpd_terms = []; l2s = {}; linfs = {}
    for t in cfg["uq"]["query_times"]:
        mean, std, truth, z = cov_at(run_clean, t)
        zs.append(z)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2) + 0.5 * (truth - mean) ** 2 / std ** 2)
        l2s[str(t)] = float(np.sqrt(np.mean((mean - truth) ** 2)))
        linfs[str(t)] = float(np.max(np.abs(mean - truth)))
    zall = np.concatenate(zs)
    hw = norm.ppf(0.5 + float(cfg["uq"]["coverage_nominal"]) / 2)
    metrics["T1_reconstruction"] = dict(
        L2=l2s, Linf=linfs, coverage95=float(np.mean(np.abs(zall) <= hw)),
        nlpd=float(np.mean(np.concatenate(nlpd_terms))),
        rel_L2_T=float(np.sqrt(np.mean((cov_at(run_clean, 0.5)[0] - prob.field(Pq, 0.5)) ** 2)) /
                       np.sqrt(np.mean(prob.field(Pq, 0.5) ** 2))))

    # reliability-diagram data + clean innovations (R7: E2 reliability + innovation histogram)
    rel_levels = np.linspace(0.05, 0.99, 20)
    rel_emp = np.array([float(np.mean(np.abs(zall) <= norm.ppf(0.5 + p / 2.0))) for p in rel_levels])
    z_innov_clean = np.array([r["z"] for r in run_clean.innov])
    metrics["T1_reconstruction"]["innovation_clean"] = dict(
        mean=float(np.mean(z_innov_clean)), std=float(np.std(z_innov_clean)), n=int(z_innov_clean.size))
    figd["rel_levels"] = rel_levels.tolist(); figd["rel_emp"] = rel_emp.tolist()
    figd["z_field"] = zall.tolist(); figd["z_innov_clean"] = z_innov_clean.tolist()

    # ---------- T3: drifting sensor detection (gated vs ungated) ----------
    fcfg = cfg["fault"]; fidx = int(fcfg["index"]); fxy = sensor_P[fidx]
    fault = [dict(x=float(fxy[0]), y=float(fxy[1]), t_start=float(fcfg["t_start"]), bias=float(fcfg["bias"]))]
    samp_f = prob.sample(sensor_P, times, noise, rng, faults=fault)
    blk_f = make_blocks_nd(edges, samp_f)
    run_ung = twin.run(ic, blk_f, kappa_hat, gate=None)
    run_gat = twin.run(ic, blk_f, kappa_hat, gate=float(cfg["engine"]["gate"]))
    def maxerr(run, t):
        m, _ = twin.predict(run, Pq, np.full(Pq.shape[0], t)); return float(np.max(np.abs(m - prob.field(Pq, t))))
    is_fault = lambda r: (abs(r["x"] - fxy[0]) < 1e-6 and abs(r["y"] - fxy[1]) < 1e-6 and r["t"] >= fcfg["t_start"] - 1e-12)
    det = detection_metrics(run_ung.innov, is_fault, thr=float(cfg["engine"]["gate"]))
    zf = [abs(r["z"]) for r in run_ung.innov if is_fault(r)]
    metrics["T3_drift"] = dict(detection=det, max_z_fault=float(np.max(zf)) if zf else None,
                               maxerr_ungated_T=maxerr(run_ung, 0.5), maxerr_gated_T=maxerr(run_gat, 0.5))

    # ---------- T4: unknown hot spot (unmodeled source) ----------
    hs = cfg["hotspot"]
    extra = [dict(x=float(hs["x"]), y=float(hs["y"]), width=float(hs["width"]), intensity=float(hs["intensity"]))]
    samp_h = prob.sample(sensor_P, times, noise, rng, extra_sources=extra)
    run_h = twin.run(ic, make_blocks_nd(edges, samp_h), kappa_hat, gate=None)
    pss = per_sensor_scores(run_h.innov)
    # isolation: |z|-weighted centroid of sensor locations
    xs = np.array([s for s in pss.keys()])  # rounded x keys; recompute from records instead
    recs = run_h.innov
    sx = np.array([r["x"] for r in recs]); sy = np.array([r["y"] for r in recs]); az = np.abs([r["z"] for r in recs])
    w = np.maximum(az - 3.0, 0.0)
    if w.sum() > 0:
        cx, cy = float(np.sum(w * sx) / w.sum()), float(np.sum(w * sy) / w.sum())
    else:
        cx, cy = float(np.mean(sx)), float(np.mean(sy))
    iso_err = float(np.hypot(cx - hs["x"], cy - hs["y"]))
    metrics["T4_hotspot"] = dict(max_abs_z=float(np.max(az)), detected=bool(np.max(az) > 3.0),
                                 isolation_centroid=[cx, cy], true_location=[hs["x"], hs["y"]],
                                 isolation_error=iso_err)

    # ---------- T5: max-temperature risk forecast ----------
    t_pred = float(cfg["risk"]["t_pred"])
    last = run_clean.blocks[-1]
    Phi_pred = last.feats.phi(Pq, np.full(Pq.shape[0], t_pred))
    mean_p = Phi_pred @ last.post.mu
    cov_p = Phi_pred @ last.post.Sigma @ Phi_pred.T
    truth_p = prob.field(Pq, t_pred)
    u_crit = float(cfg["risk"]["u_crit_frac"]) * float(np.max(truth_p))
    # per-point exceedance map
    std_p = np.sqrt(np.maximum(np.diag(cov_p), 1e-12))
    pexceed = 1.0 - norm.cdf((u_crit - mean_p) / std_p)
    # P(spatial max > u_crit) via MC over the joint Gaussian predictive field
    Lc = np.linalg.cholesky(cov_p + 1e-10 * np.eye(cov_p.shape[0]))
    rng_mc = set_seed(seed + 7)
    samples = mean_p[:, None] + Lc @ rng_mc.standard_normal((cov_p.shape[0], 2000))
    p_max_exceed = float(np.mean(samples.max(axis=0) > u_crit))
    metrics["T5_risk"] = dict(t_pred=t_pred, u_crit=u_crit, true_max=float(np.max(truth_p)),
                              p_spatial_max_exceed=p_max_exceed, max_pointwise_exceed=float(np.max(pexceed)))

    # ---------- H3: long-horizon stability ----------
    nB = int(cfg["longhorizon"]["n_blocks"]); Tlong = float(cfg["longhorizon"]["T"])
    edges_long = np.linspace(0, Tlong, nB + 1)
    t_long = np.linspace(0.02, Tlong, nB * 2)
    samp_long = prob.sample(sensor_P, t_long, noise, set_seed(seed + 3))
    run_long = twin.run(ic, make_blocks_nd(edges_long, samp_long), kappa_hat, gate=None)
    conds = [float(br.post.condition_number()) for br in run_long.blocks]
    maxeig = [float(np.max(np.linalg.eigvalsh(br.post.Sigma))) for br in run_long.blocks]
    blk_err = []
    for br in run_long.blocks:
        tm = 0.5 * (br.t0 + br.t1)
        m, _ = twin.predict(run_long, Pq, np.full(Pq.shape[0], tm))
        blk_err.append(float(np.sqrt(np.mean((m - prob.field(Pq, tm)) ** 2))))
    pd_all = all(np.all(np.linalg.eigvalsh(br.post.Sigma) > -1e-8) for br in run_long.blocks)
    metrics["H3_longhorizon"] = dict(n_blocks=nB, T=Tlong, pd_all=bool(pd_all),
                                     cond_max=float(np.max(conds)), maxeig_max=float(np.max(maxeig)),
                                     final_block_L2=blk_err[-1], err_grew=bool(blk_err[-1] > 10 * (blk_err[0] + 1e-12)))
    figd["lh_cond"] = conds; figd["lh_maxeig"] = maxeig; figd["lh_err"] = blk_err

    # ---------- figures ----------
    _fig_calibration(figdir, cal, prob, q_true, q_mu, q_sd)
    _fig_field_unc(figdir, twin, run_clean, prob, gax, cfg["uq"]["query_times"], sensor_P)
    _fig_detection(figdir, run_ung.innov, run_h.innov, sensor_P, fxy, hs)
    _fig_risk(figdir, gax, mean_p, std_p, pexceed, truth_p, u_crit)
    _fig_longhorizon(figdir, run_long, conds, blk_err)
    _fig_reliability(figdir, rel_levels, rel_emp)
    _fig_innov_hist(figdir, z_innov_clean)

    metrics["figdata"] = figd
    path = write_metrics(os.path.join(out, "metrics.json"), metrics, config=cfg, seed=seed, config_hash=chash)

    c = metrics
    print("=" * 72); print("E2 RESULTS (honest)")
    print(f"  T2 kappa_hat={kappa_hat:.5f} CI95={tuple(round(x,5) for x in cal.ci95)} truth_in_CI={c['T2_calibration']['truth_in_ci']}")
    print(f"     sources true={q_true} est={[round(x,3) for x in q_mu.tolist()]} sd={[round(x,3) for x in q_sd.tolist()]}")
    print(f"  T1 rel_L2@T={c['T1_reconstruction']['rel_L2_T']:.4f} coverage95={c['T1_reconstruction']['coverage95']:.3f}")
    print(f"  T3 drift detect={det['detection_rate']}/FAR={det['false_alarm_rate']} max|z|={c['T3_drift']['max_z_fault']}"
          f" err ung/gat={c['T3_drift']['maxerr_ungated_T']:.4f}/{c['T3_drift']['maxerr_gated_T']:.4f}")
    print(f"  T4 hotspot detected={c['T4_hotspot']['detected']} max|z|={c['T4_hotspot']['max_abs_z']:.2f}"
          f" iso_err={iso_err:.3f} (true {hs['x']},{hs['y']})")
    print(f"  T5 risk P(max>{u_crit:.3f})={p_max_exceed:.3f} at t={t_pred}")
    print(f"  H3 long horizon: {nB} blocks T={Tlong} PD_all={pd_all} cond_max={np.max(conds):.2e}"
          f" final_L2={blk_err[-1]:.4e} diverged={c['H3_longhorizon']['err_grew']}")
    print(f"  metrics -> {path}"); print("=" * 72)


# ----------------------------- figures -----------------------------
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


def _fig_calibration(figdir, cal, prob, q_true, q_mu, q_sd):
    fig_text_size = 8
    f6_style = {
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
    with plt.rc_context(f6_style):
        fig, ax = plt.subplots(1, 2, figsize=(5.35, 2.35), constrained_layout=True)

        k_plot = cal.profile_kappa if getattr(cal, "profile_kappa", None) is not None else cal.grid_kappa
        ll_plot = cal.profile_loglik if getattr(cal, "profile_loglik", None) is not None else cal.grid_loglik
        rel_loglik = ll_plot - cal.loglik_max
        y_data_low, y_data_high = -5.25, 0.55
        ax[0].plot(k_plot, rel_loglik, "-", lw=1.35, color=OKABE_ITO["blue"], label="profile evidence")
        ax[0].vlines(
            cal.kappa_hat,
            y_data_low,
            y_data_high,
            color=OKABE_ITO["vermillion"],
            linestyles="--",
            lw=1.0,
            label=fr"$\hat{{\alpha}}={cal.kappa_hat:.4f}$",
        )
        ax[0].vlines(
            prob.kappa_true,
            y_data_low,
            y_data_high,
            color="k",
            linestyles=":",
            lw=1.0,
            label=fr"$\alpha_{{\mathrm{{true}}}}={prob.kappa_true:.2f}$",
        )
        ax[0].fill_betweenx(
            [y_data_low, y_data_high],
            cal.ci95[0],
            cal.ci95[1],
            color=OKABE_ITO["vermillion"],
            alpha=0.15,
            label=r"$95\%$ CI",
        )
        ax[0].axhline(-1.9207, color="0.35", ls="-.", lw=0.8, label=r"$95\%$ threshold")

        ci_width = max(cal.ci95[1] - cal.ci95[0], 1e-4)
        focus = np.isfinite(rel_loglik) & (rel_loglik >= -5.0)
        if np.any(focus):
            x_low, x_high = float(np.min(k_plot[focus])), float(np.max(k_plot[focus]))
        else:
            x_low, x_high = cal.ci95[0] - 2.0 * ci_width, cal.ci95[1] + 2.0 * ci_width
        anchors = np.array([cal.ci95[0], cal.ci95[1], cal.kappa_hat, prob.kappa_true])
        x_low = min(x_low, float(np.min(anchors)))
        x_high = max(x_high, float(np.max(anchors)))
        x_pad = max(0.14 * (x_high - x_low), 0.35 * ci_width)
        ax[0].set_xlim(max(float(np.min(k_plot)), x_low - x_pad), min(float(np.max(k_plot)), x_high + x_pad))
        ax[0].set_ylim(y_data_low, 2.10)
        ax[0].locator_params(axis="x", nbins=5)
        ax[0].set_yticks([-4.0, -2.0, 0.0])
        ax[0].set_xlabel(r"$\alpha$")
        ax[0].set_ylabel(r"relative prequential log-likelihood")
        ax[0].set_title(r"$\alpha$ calibration")
        clean_axis(ax[0], grid=False)
        _add_arrow_axes(ax[0])
        ax[0].legend(
            loc="upper left",
            frameon=False,
            handlelength=1.25,
            handletextpad=0.35,
            labelspacing=0.16,
            borderaxespad=0.10,
        )

        m = np.arange(len(q_true))
        ax[1].bar(m - 0.18, q_true, 0.36, label="true", color=OKABE_ITO["blue"])
        ax[1].bar(
            m + 0.18,
            q_mu,
            0.36,
            yerr=1.96 * np.array(q_sd),
            capsize=2.5,
            label="estimated",
            color=OKABE_ITO["orange"],
        )
        ax[1].set_xticks(m)
        ax[1].set_xlabel(r"source index $m$")
        ax[1].set_ylabel(r"source intensity")
        ax[1].set_title("source recovery")
        ax[1].set_ylim(0.0, max(max(q_true), float(np.max(q_mu + 1.96 * np.array(q_sd)))) * 1.12)
        ax[1].locator_params(axis="y", nbins=5)
        clean_axis(ax[1], grid=False)
        _add_arrow_axes(ax[1])
        ax[1].legend(
            loc="upper right",
            frameon=False,
            handlelength=1.35,
            handletextpad=0.4,
            labelspacing=0.22,
            borderaxespad=0.12,
        )

        save_figure(fig, figdir, "F_calibration2d.png")
        plt.close(fig)


def _fig_field_unc(figdir, twin, run, prob, gax, qts, sensor_P):
    fig_text_size = 8
    cbar_label_size = 10
    f5_style = {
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
    with plt.rc_context(f5_style):
        nt = len(qts)
        row_titles = ("truth", "posterior mean", "posterior std")
        row_cmaps = ("inferno", "inferno", "viridis")
        row_labels = (r"$u$", r"$u$", r"$\mathrm{sd}(u)$")
        row_data = [[] for _ in row_titles]
        Pq, GX, GY, _ = grid_points(30)
        n = gax.size

        for j, t in enumerate(qts):
            mean, std = twin.predict(run, Pq, np.full(Pq.shape[0], t))
            truth = prob.field(Pq, t)
            row_data[0].append(truth.reshape(n, n))
            row_data[1].append(mean.reshape(n, n))
            row_data[2].append(std.reshape(n, n))

        u_values = np.concatenate([d.ravel() for row in row_data[:2] for d in row])
        row_limits = [
            (float(np.nanmin(u_values)), float(np.nanmax(u_values))),
            (float(np.nanmin(u_values)), float(np.nanmax(u_values))),
            (
                float(np.nanmin([np.nanmin(d) for d in row_data[2]])),
                float(np.nanmax([np.nanmax(d) for d in row_data[2]])),
            ),
        ]

        fig, axes = plt.subplots(
            3,
            nt,
            figsize=(2.08 * nt, 5.85),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        for i, (title, cmap, (vmin, vmax)) in enumerate(zip(row_titles, row_cmaps, row_limits)):
            row_image = None
            for j, t in enumerate(qts):
                ax = axes[i, j]
                row_image = ax.imshow(
                    row_data[i][j].T,
                    origin="lower",
                    extent=[0, 1, 0, 1],
                    aspect="equal",
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                )
                ax.scatter(
                    sensor_P[:, 0],
                    sensor_P[:, 1],
                    s=8,
                    c=OKABE_ITO["sky"],
                    edgecolors="k",
                    linewidths=0.25,
                )
                ax.set_title(fr"{title}, $t={t:g}$")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_box_aspect(1)
                ax.set_xticks([0.0, 0.5, 1.0])
                ax.set_yticks([0.0, 0.5, 1.0])
                ax.label_outer()
                clean_axis(ax, grid=False)
            cbar = fig.colorbar(row_image, ax=axes[i, :], fraction=0.026, pad=0.018, shrink=0.82)
            cbar.ax.tick_params(labelsize=fig_text_size, length=2.5, width=0.5)
            cbar.set_label(row_labels[i], fontsize=cbar_label_size)
        fig.supxlabel(r"$x$", fontsize=fig_text_size)
        fig.supylabel(r"$y$", fontsize=fig_text_size)
        save_figure(fig, figdir, "F5_field_uncertainty.png")
        plt.close(fig)


def _fig_detection(figdir, innov_drift, innov_hs, sensor_P, fxy, hs):
    fig_text_size = 8
    f7_style = {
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
    with plt.rc_context(f7_style):
        fig, ax = plt.subplots(1, 2, figsize=(5.7, 2.45), constrained_layout=True)

        gate = 3.0
        t = np.array([r["t"] for r in innov_drift])
        z = np.array([r["z"] for r in innov_drift])
        xf = np.array([r["x"] for r in innov_drift])
        yf = np.array([r["y"] for r in innov_drift])
        sensor_mask = (np.abs(xf - fxy[0]) < 1e-6) & (np.abs(yf - fxy[1]) < 1e-6)
        fault_times = t[sensor_mask & (np.abs(z) > gate)]
        drift_onset = float(np.min(fault_times)) if fault_times.size else float(np.min(t[sensor_mask]))
        fault_mask = sensor_mask & (t >= drift_onset - 1e-12)

        ax[0].scatter(t[~fault_mask], z[~fault_mask], s=10, c=OKABE_ITO["blue"], alpha=0.78, label="nominal")
        ax[0].scatter(
            t[fault_mask],
            z[fault_mask],
            s=25,
            c=OKABE_ITO["vermillion"],
            marker="x",
            linewidths=0.95,
            label="drifting sensor",
        )
        ax[0].axhline(gate, color="k", ls="--", lw=0.75, label=fr"$\pm {gate:g}$ gate")
        ax[0].axhline(-gate, color="k", ls="--", lw=0.75)
        ax[0].axvline(drift_onset, color=OKABE_ITO["vermillion"], ls=":", lw=0.85, label="drift onset")
        if z.size:
            t_span = max(float(np.nanmax(t) - np.nanmin(t)), 1e-6)
            ax[0].set_xlim(float(np.nanmin(t)) - 0.03 * t_span, float(np.nanmax(t)) + 0.03 * t_span)
            ax[0].set_ylim(min(-gate - 0.65, float(np.nanmin(z)) - 0.9),
                           max(gate + 0.9, float(np.nanmax(z)) * 1.08))
        ax[0].locator_params(axis="x", nbins=5)
        ax[0].locator_params(axis="y", nbins=5)
        ax[0].set_xlabel(r"$t$")
        ax[0].set_ylabel(r"standardised innovation $z$")
        ax[0].set_title("drift gating")
        clean_axis(ax[0], grid=False)
        _add_arrow_axes(ax[0])
        ax[0].legend(
            loc="upper left",
            frameon=False,
            handlelength=1.25,
            handletextpad=0.35,
            labelspacing=0.18,
            borderaxespad=0.12,
            scatterpoints=1,
        )

        xs = np.array([r["x"] for r in innov_hs])
        ys = np.array([r["y"] for r in innov_hs])
        az = np.abs([r["z"] for r in innov_hs])
        sc = ax[1].scatter(xs, ys, c=az, s=34, cmap="inferno", vmin=0, vmax=max(gate, az.max()))
        ax[1].scatter(
            [hs["x"]],
            [hs["y"]],
            marker="*",
            s=165,
            c=OKABE_ITO["green"],
            edgecolors="k",
            linewidths=0.55,
            label="true hot spot",
            zorder=4,
        )
        ax[1].set_xlim(0, 1)
        ax[1].set_ylim(0, 1)
        ax[1].set_aspect("equal", adjustable="box")
        ax[1].set_xticks([0.0, 0.5, 1.0])
        ax[1].set_yticks([0.0, 0.5, 1.0])
        ax[1].set_xlabel(r"$x$")
        ax[1].set_ylabel(r"$y$")
        ax[1].set_title("hot-spot isolation")
        clean_axis(ax[1], grid=False)
        _add_arrow_axes(ax[1])
        ax[1].legend(
            loc="upper right",
            frameon=False,
            handlelength=1.0,
            handletextpad=0.35,
            labelspacing=0.16,
            borderaxespad=0.10,
            markerscale=0.70,
        )
        cb = fig.colorbar(sc, ax=ax[1], fraction=0.047, pad=0.025)
        cb.ax.tick_params(labelsize=fig_text_size, length=2.5, width=0.5)
        cb.set_label(r"$|z|$", fontsize=fig_text_size)

        save_figure(fig, figdir, "F6_detection_isolation.png")
        plt.close(fig)


def _fig_risk(figdir, gax, mean_p, std_p, pexceed, truth_p, u_crit):
    fig_text_size = 8
    cbar_label_size = 10
    f8_style = {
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
    with plt.rc_context(f8_style):
        n = gax.size
        truth_grid = truth_p.reshape(n, n)
        mean_grid = mean_p.reshape(n, n)
        prob_grid = pexceed.reshape(n, n)
        u_values = np.concatenate([truth_grid.ravel(), mean_grid.ravel()])
        u_min, u_max = float(np.nanmin(u_values)), float(np.nanmax(u_values))

        fig, ax = plt.subplots(
            1,
            3,
            figsize=(6.65, 2.35),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        panels = [
            (ax[0], truth_grid, "true field", "inferno", u_min, u_max),
            (ax[1], mean_grid, "predicted mean", "inferno", u_min, u_max),
            (ax[2], prob_grid, fr"$P(u>{u_crit:.3f})$", "viridis", 0.0, 1.0),
        ]
        ims = []
        for a, data, title, cmap, vmin, vmax in panels:
            im = a.imshow(
                data.T,
                origin="lower",
                extent=[0, 1, 0, 1],
                aspect="equal",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            ims.append(im)
            a.set_title(title)
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
            a.set_box_aspect(1)
            a.set_xticks([0.0, 0.5, 1.0])
            a.set_yticks([0.0, 0.5, 1.0])
            a.label_outer()
            clean_axis(a, grid=False)

        cbar_u = fig.colorbar(ims[1], ax=ax[:2], fraction=0.034, pad=0.018, shrink=0.83)
        cbar_u.ax.tick_params(labelsize=fig_text_size, length=2.5, width=0.5)
        cbar_u.set_label(r"$u$", fontsize=cbar_label_size)
        cbar_p = fig.colorbar(ims[2], ax=ax[2], fraction=0.047, pad=0.020, shrink=0.83)
        cbar_p.ax.tick_params(labelsize=fig_text_size, length=2.5, width=0.5)
        cbar_p.set_label("probability", fontsize=fig_text_size)
        fig.supxlabel(r"$x$", fontsize=fig_text_size)
        fig.supylabel(r"$y$", fontsize=fig_text_size)

        save_figure(fig, figdir, "F7_risk.png")
        plt.close(fig)


def _fig_longhorizon(figdir, run, conds, errs):
    n = np.arange(len(conds)); fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(n, conds, "o-", ms=3, color=OKABE_ITO["blue"]); ax[0].set_xlabel("block"); ax[0].set_ylabel(r"cond$(R_n)$"); ax[0].set_title("conditioning")
    ax[1].plot(n, errs, "s--", ms=3, color=OKABE_ITO["vermillion"]); ax[1].set_xlabel("block"); ax[1].set_ylabel(r"field $L_2$"); ax[1].set_title("field error")
    for a in ax:
        clean_axis(a, grid=True)
    label_panels(ax)
    fig.tight_layout(); save_figure(fig, figdir, "F_longhorizon.png"); plt.close(fig)


def _fig_reliability(figdir, levels, emp):
    levels = np.asarray(levels); emp = np.asarray(emp)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.plot(levels, emp, "o-", ms=3, color=OKABE_ITO["blue"])
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); clean_axis(ax, grid=True)
    fig.tight_layout(); save_figure(fig, figdir, "F8_reliability.png"); plt.close(fig)


def _fig_innov_hist(figdir, z):
    z = np.asarray(z)
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.hist(z, bins=20, density=True, alpha=0.65, color=OKABE_ITO["blue"], label="innovations")
    xx = np.linspace(-4, 4, 200); ax.plot(xx, norm.pdf(xx), "k-", lw=1.2, label=r"$N(0,1)$")
    ax.set_xlabel(r"standardised innovation $z$"); ax.set_ylabel("density")
    clean_axis(ax, grid=True); ax.legend()
    fig.tight_layout(); save_figure(fig, figdir, "F9_innovation_hist.png"); plt.close(fig)


if __name__ == "__main__":
    main()
