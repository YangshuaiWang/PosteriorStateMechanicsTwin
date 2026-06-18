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
def _fig_calibration(figdir, cal, prob, q_true, q_mu, q_sd):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(cal.grid_kappa, cal.grid_loglik, "-"); ax[0].axvline(cal.kappa_hat, color="C1", ls="--", label=fr"$\hat\kappa$={cal.kappa_hat:.4f}")
    ax[0].axvline(prob.kappa_true, color="k", ls=":", label="truth"); ax[0].axvspan(*cal.ci95, color="C1", alpha=0.15)
    ax[0].set_xlabel(r"$\kappa$"); ax[0].set_ylabel("preq. log-lik"); ax[0].set_title("kappa calibration"); ax[0].legend(fontsize=8)
    m = np.arange(len(q_true))
    ax[1].bar(m - 0.18, q_true, 0.36, label="true", color="C0")
    ax[1].bar(m + 0.18, q_mu, 0.36, yerr=1.96 * np.array(q_sd), capsize=4, label="estimated", color="C1")
    ax[1].set_xticks(m); ax[1].set_xlabel("source m"); ax[1].set_ylabel("intensity"); ax[1].set_title("source recovery"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "F_calibration2d.png"), dpi=150); plt.close(fig)


def _fig_field_unc(figdir, twin, run, prob, gax, qts, sensor_P):
    nt = len(qts); fig, axes = plt.subplots(3, nt, figsize=(3.2 * nt, 9))
    for j, t in enumerate(qts):
        Pq, GX, GY, _ = grid_points(30)
        mean, std = twin.predict(run, Pq, np.full(Pq.shape[0], t))
        truth = prob.field(Pq, t); n = gax.size
        for i, (data, title) in enumerate([(truth, "truth"), (mean.reshape(n, n), "posterior mean"), (std.reshape(n, n), "posterior std")]):
            d = data.reshape(n, n) if data.ndim == 1 else data
            im = axes[i, j].imshow(d.T, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap="inferno" if i < 2 else "viridis")
            axes[i, j].scatter(sensor_P[:, 0], sensor_P[:, 1], s=10, c="cyan", edgecolors="k", linewidths=0.3)
            axes[i, j].set_title(f"{title} t={t}", fontsize=9); fig.colorbar(im, ax=axes[i, j], fraction=0.046)
    fig.suptitle("F5: 2D field reconstruction + uncertainty"); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "F5_field_uncertainty.png"), dpi=140); plt.close(fig)


def _fig_detection(figdir, innov_drift, innov_hs, sensor_P, fxy, hs):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    t = np.array([r["t"] for r in innov_drift]); z = np.array([r["z"] for r in innov_drift])
    xf = np.array([r["x"] for r in innov_drift]); yf = np.array([r["y"] for r in innov_drift])
    fm = (np.abs(xf - fxy[0]) < 1e-6) & (np.abs(yf - fxy[1]) < 1e-6)
    ax[0].scatter(t[~fm], z[~fm], s=14, c="C0", label="nominal"); ax[0].scatter(t[fm], z[fm], s=26, c="C3", marker="x", label="drifting sensor")
    ax[0].axhline(3, color="k", ls="--", lw=0.8); ax[0].axhline(-3, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("t"); ax[0].set_ylabel("z"); ax[0].set_title("T3: drift gating"); ax[0].legend(fontsize=8)
    xs = np.array([r["x"] for r in innov_hs]); ys = np.array([r["y"] for r in innov_hs]); az = np.abs([r["z"] for r in innov_hs])
    sc = ax[1].scatter(xs, ys, c=az, s=60, cmap="hot", vmin=0, vmax=max(3, az.max()))
    ax[1].scatter([hs["x"]], [hs["y"]], marker="*", s=240, c="lime", edgecolors="k", label="true hot spot")
    fig.colorbar(sc, ax=ax[1], label="|z|"); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
    ax[1].set_title("T4: hot-spot isolation"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "F6_detection_isolation.png"), dpi=150); plt.close(fig)


def _fig_risk(figdir, gax, mean_p, std_p, pexceed, truth_p, u_crit):
    n = gax.size; fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, d, title, cmap in [(ax[0], truth_p, "true field (forecast)", "inferno"),
                              (ax[1], mean_p, "predicted mean", "inferno"),
                              (ax[2], pexceed, f"P(u>{u_crit:.3f})", "viridis")]:
        im = a.imshow(d.reshape(n, n).T, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap=cmap)
        a.set_title(title, fontsize=10); fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle("F7: max-temperature risk forecast"); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "F7_risk.png"), dpi=150); plt.close(fig)


def _fig_longhorizon(figdir, run, conds, errs):
    n = np.arange(len(conds)); fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(n, conds, "o-", ms=3); ax[0].set_xlabel("block"); ax[0].set_ylabel("cond(R)"); ax[0].set_title("H3: conditioning over horizon")
    ax[1].plot(n, errs, "o-", ms=3, color="C1"); ax[1].set_xlabel("block"); ax[1].set_ylabel("field L2"); ax[1].set_title("H3: error over horizon")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "F_longhorizon.png"), dpi=150); plt.close(fig)


def _fig_reliability(figdir, levels, emp):
    levels = np.asarray(levels); emp = np.asarray(emp)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.plot(levels, emp, "C0o-", ms=3)
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
    ax.set_title("F8: E2 reliability diagram"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "F8_reliability.png"), dpi=150); plt.close(fig)


def _fig_innov_hist(figdir, z):
    z = np.asarray(z)
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.hist(z, bins=20, density=True, alpha=0.6, color="C0", label="innovations")
    xx = np.linspace(-4, 4, 200); ax.plot(xx, norm.pdf(xx), "k-", lw=1.2, label=r"$N(0,1)$")
    ax.set_xlabel("standardized innovation z"); ax.set_ylabel("density")
    ax.set_title("F9: E2 innovation histogram"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "F9_innovation_hist.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
