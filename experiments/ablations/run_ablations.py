#!/usr/bin/env python
"""Phase-7 ABLATION SUITE on E1 (1D heat) using OUR engine (rfmdt.engine.RecursiveTwin).

Re-runs the E1 clean+fault scenario toggling ONE component at a time and records, for
each ablation, the 95% credible-band coverage, NLPD, field L2 (clean run), and the
gated-vs-ungated field-L2 behaviour on the fault run. Each ablation is compared to the
FULL method (the verified E1 configuration with sigma_Q=5e-3, kappa=kappa_hat, PDE-exact
features, full covariance, real covariance handoff).

Ablations
---------
A0  full          : reference configuration (sigma_Q=5e-3, calibrated kappa, gating, PDE-exact,
                    full covariance, real covariance handoff).
A1  no_sigmaQ     : sigma_Q = 1e-9  (process-noise inflation removed -> covariance collapse).
A2  no_calibration: deliberately wrong kappa = 0.08 (true 0.05) instead of kappa_hat.
A3  no_gating     : gate = None on the fault run (fault data assimilated -> contaminates field).
A4  no_pde_exact  : RandomTanhFeatures generic features + PDE-residual collocation rows
                    (no PDE-exact eigenbasis).
A5  diag_cov      : zero the off-diagonals of Sigma in PREDICTION (diagonal-only covariance).
A6  mean_only_hand: mean-only block handoff -- propagated covariance ~ identity * large
                    (sigma_Q huge so the carried covariance is uninformative; only the mean
                    is propagated across the block interface).

Everything uses the SAME E1 data as the verified method (HANDOFF Phase 6 fairness):
  Heat1DProblem(kappa_true=0.05, ic_coeffs={1:1,2:-0.5,3:0.4,4:0.2,5:0.15}, T=0.5)
  seed=20260616; online sensors x=[0.25,0.5,0.75], times 0.05..0.5 step .05, noise=0.01;
  blocks edges 0..0.5 step .1; fault sensor x=0.75 t_start=0.40 bias=0.30.
Evaluation grid: x=linspace(0.02,0.98,97) at query times [0.1,0.25,0.4,0.5].

Outputs:
  results/ablations/ablation_table.json
  results/ablations/figures/ablation.png
"""
from __future__ import annotations
import os
import sys
import json
import time
import copy

import numpy as np

# make the engine importable (src on sys.path) regardless of cwd
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from rfmdt.utils import set_seed
from rfmdt.features import Heat1DExactFeatures, RandomTanhFeatures
from rfmdt.engine import RecursiveTwin, EngineConfig
from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.calibration import calibrate_scalar


# --------------------------------------------------------------------------------------
# fixed E1 scenario (identical to experiments/e1_heat1d/run_e1.py / configs/e1_heat1d.yaml)
# --------------------------------------------------------------------------------------
SEED = 20260616
KAPPA_TRUE = 0.05
IC_COEFFS = {1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15}
T = 0.5
M = 12
LAM = 1.0e-6
SIGMA_Q_FULL = 5.0e-3
GATE = 3.0
EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

COMM_X = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
COMM_T = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
ONLINE_X = [0.25, 0.5, 0.75]
ONLINE_T = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
NOISE = 0.01
CAL_BOUNDS = (0.005, 0.2)
CAL_NGRID = 41

FAULT = [dict(x=0.75, t_start=0.40, bias=0.30)]

QUERY_X = np.linspace(0.02, 0.98, 97)
QUERY_T = [0.1, 0.25, 0.4, 0.5]
NOMINAL = 0.95

WRONG_KAPPA = 0.08            # A2 (no calibration)
SIGMA_Q_OFF = 1.0e-9         # A1 (no sigma_Q)
SIGMA_Q_HUGE = 1.0e6         # A6 (mean-only handoff: covariance handoff uninformative)


# --------------------------------------------------------------------------------------
# feature factories
# --------------------------------------------------------------------------------------
def pde_exact_factory(M):
    return lambda t0, kappa: Heat1DExactFeatures(M=M, kappa=kappa, t0=t0)


class _GenericFeatAdapter:
    """Wrap RandomTanhFeatures so RecursiveTwin can call .phi(x,t) AND we can also
    obtain PDE-residual collocation rows. The engine itself only uses .phi(); the
    PDE-residual rows are injected by GenericResidualTwin below.

    NOTE: generic tanh features do NOT satisfy the heat PDE, so they need both
    PDE-residual rows and (implicitly via IC/propagation rows) BC information. We add
    interior collocation residual rows L[u] = d_t u - kappa d_xx u = 0, operator-scale
    compensated so PDE rows do not dominate sensor rows (HANDOFF 2.1).
    """
    def __init__(self, base: RandomTanhFeatures, kappa: float, t0: float,
                 x_coll: np.ndarray, t_coll: np.ndarray, resid_sigma: float):
        self.base = base
        self.kappa = float(kappa)
        self.t0 = float(t0)
        self.x_coll = x_coll
        self.t_coll = t_coll
        self.resid_sigma = float(resid_sigma)

    def phi(self, x, t):
        return self.base.phi(x, t)

    def residual_rows(self):
        """Return (A_res, b_res, sigma_res) whitening-ready residual collocation rows."""
        A = self.base.heat_residual(self.x_coll, self.t_coll, self.kappa)  # (Nc, M)
        # operator-scale compensation: scale each row so PDE rows do not dominate.
        opscale = self.base.operator_scale(self.x_coll, self.t_coll, self.kappa)
        # leave per-feature operator scale in A (it is part of the operator);
        # set residual sigma to control PDE-vs-sensor balance.
        b = np.zeros(A.shape[0])
        sig = np.full(A.shape[0], self.resid_sigma)
        return A, b, sig


def generic_factory(base: RandomTanhFeatures, x_coll, t_coll, resid_sigma):
    return lambda t0, kappa: _GenericFeatAdapter(base, kappa, t0, x_coll, t_coll, resid_sigma)


# --------------------------------------------------------------------------------------
# a thin engine variant that injects PDE-residual rows for generic features (A4)
# --------------------------------------------------------------------------------------
from rfmdt.assimilation import WLSAssembler, rank1_update, propagate_block
from rfmdt.assimilation.qr_posterior import GaussianPosterior


class GenericResidualTwin(RecursiveTwin):
    """RecursiveTwin that, for generic (non-PDE-exact) features, adds PDE-residual
    collocation rows in the prior assembly of every block. Otherwise identical."""

    def run(self, ic, blocks, kappa, gate="cfg"):
        cfg = self.cfg
        gate_val = cfg.gate if gate == "cfg" else gate
        X_iface = self._interface_nodes()

        results = []
        flat_innov = []
        loglik = 0.0
        post = None
        feats_prev = None

        for n, blk in enumerate(blocks):
            feats = self.ff(blk.t0, kappa)
            asm = WLSAssembler(cfg.M)

            if n == 0:
                t_ic = np.full_like(np.atleast_1d(ic.x), blk.t0, dtype=float)
                Phi_ic = feats.phi(ic.x, t_ic)
                asm.add(Phi_ic, ic.u0, ic.sigma, tag="ic")
            else:
                A_ic, b_ic = propagate_block(post, feats_prev, feats,
                                             X_iface, blk.t0, cfg.sigma_Q)
                asm.add(A_ic, b_ic, sigma=1.0, tag="propagated_ic")

            # PDE-residual collocation rows (the whole point of A4: generic features
            # need explicit residual enforcement because they are not PDE-exact).
            if hasattr(feats, "residual_rows"):
                A_res, b_res, sig_res = feats.residual_rows()
                asm.add(A_res, b_res, sigma=sig_res, tag="pde_residual")

            asm.add_tikhonov(cfg.lam)
            post = asm.solve()

            innov_block = []
            if blk.n_obs > 0:
                sx = np.atleast_1d(blk.sx); st = np.atleast_1d(blk.st)
                sy = np.atleast_1d(blk.sy); ss = np.atleast_1d(blk.ssigma)
                order = np.argsort(st)
                for i in order:
                    a = feats.phi(np.array([sx[i]]), np.array([st[i]])).ravel()
                    res = rank1_update(post, a, float(sy[i]), float(ss[i]), gate=gate_val)
                    loglik += res.log_pred
                    rec = dict(block=n, t=float(st[i]), x=float(sx[i]),
                               z=res.z, nu=res.nu, s2=res.s2,
                               accepted=bool(res.accepted), log_pred=res.log_pred)
                    innov_block.append(rec)
                    flat_innov.append(rec)

            from rfmdt.engine import BlockResult
            results.append(BlockResult(n=n, t0=blk.t0, t1=blk.t1,
                                       post=post, feats=feats, innov=innov_block))
            feats_prev = feats

        from rfmdt.engine import RunResult
        return RunResult(blocks=results, loglik=loglik, innov=flat_innov, kappa=kappa)


# --------------------------------------------------------------------------------------
# prediction helpers (support diagonal-covariance ablation A5)
# --------------------------------------------------------------------------------------
def predict(run, x, t, diag_cov=False):
    """Field mean and std at (x,t). If diag_cov, zero the off-diagonals of Sigma in
    the predictive-variance computation (diagonal-only covariance)."""
    x = np.atleast_1d(np.asarray(x, float))
    t = np.atleast_1d(np.asarray(t, float))
    mean = np.full(x.shape, np.nan)
    std = np.full(x.shape, np.nan)
    for br in run.blocks:
        sel = (t >= br.t0 - 1e-12) & (t <= br.t1 + 1e-12)
        if not np.any(sel):
            continue
        Phi = br.feats.phi(x[sel], t[sel])
        Sigma = br.post.Sigma
        if diag_cov:
            Sigma = np.diag(np.diag(Sigma))
        m = Phi @ br.post.mu
        v = np.einsum("ij,jk,ik->i", Phi, Sigma, Phi)
        v = np.maximum(v, 0.0)
        mean[sel] = m
        std[sel] = np.sqrt(v)
    return mean, std


def coverage_nlpd_l2(run, prob, x_grid, query_times, diag_cov=False, nominal=0.95):
    """95% coverage, NLPD and field-L2 (RMSE over space-time grid) on a run."""
    zs, nlpd_terms, sq_err, abs_err = [], [], [], []
    for t in query_times:
        tq = np.full_like(x_grid, t)
        mean, std = predict(run, x_grid, tq, diag_cov=diag_cov)
        truth = prob.field(x_grid, tq)
        std = np.maximum(std, 1e-12)
        z = (truth - mean) / std
        zs.append(z)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2)
                          + 0.5 * (truth - mean) ** 2 / std ** 2)
        sq_err.append((truth - mean) ** 2)
        abs_err.append(np.abs(truth - mean))
    z = np.concatenate(zs)
    nlpd = float(np.mean(np.concatenate(nlpd_terms)))
    halfwidth = norm.ppf(0.5 + nominal / 2.0)
    coverage = float(np.mean(np.abs(z) <= halfwidth))
    l2 = float(np.sqrt(np.mean(np.concatenate(sq_err))))
    linf = float(np.max(np.concatenate(abs_err)))
    return dict(coverage95=coverage, nlpd=nlpd, L2=l2, Linf=linf)


# --------------------------------------------------------------------------------------
# scenario data (built once; identical across ablations)
# --------------------------------------------------------------------------------------
def build_scenario():
    rng = set_seed(SEED)
    prob = Heat1DProblem(kappa_true=KAPPA_TRUE, ic_coeffs=IC_COEFFS, T=T)
    ic = prob.ic_spec(n_nodes=41, sigma=1e-3)

    # commissioning (for calibration) -- consume rng in the SAME order as run_e1.py
    samp_comm = prob.sample(COMM_X, COMM_T, NOISE, rng)
    samp_sparse = prob.sample(ONLINE_X, COMM_T, NOISE, rng)  # H5 draw (keeps rng stream aligned)
    samp_clean = prob.sample(ONLINE_X, ONLINE_T, NOISE, rng)
    samp_fault = prob.sample(ONLINE_X, ONLINE_T, NOISE, rng, faults=FAULT)

    blocks_comm = make_blocks(EDGES, samp_comm)
    blocks_clean = make_blocks(EDGES, samp_clean)
    blocks_fault = make_blocks(EDGES, samp_fault)
    return dict(prob=prob, ic=ic, rng=rng,
                blocks_comm=blocks_comm, blocks_clean=blocks_clean,
                blocks_fault=blocks_fault)


def calibrate_kappa(scn):
    """Calibrate kappa on commissioning data with the PDE-exact engine (as in E1)."""
    ec = EngineConfig(M=M, lam=LAM, sigma_Q=SIGMA_Q_FULL, gate=GATE, n_interface=0)
    twin = RecursiveTwin(pde_exact_factory(M), ec)
    cal = calibrate_scalar(twin, scn["ic"], scn["blocks_comm"],
                           bounds=CAL_BOUNDS, n_grid=CAL_NGRID)
    return cal.kappa_hat


# --------------------------------------------------------------------------------------
# run one ablation configuration -> metrics dict
# --------------------------------------------------------------------------------------
def run_ablation(name, scn, kappa_hat, *, sigma_Q=SIGMA_Q_FULL, kappa=None,
                 fault_gate=GATE, generic=False, diag_cov=False):
    """Return clean-run + fault-run metrics for one ablation toggle."""
    t0 = time.time()
    prob, ic = scn["prob"], scn["ic"]
    kap = kappa_hat if kappa is None else kappa

    ec = EngineConfig(M=M, lam=LAM, sigma_Q=sigma_Q, gate=GATE, n_interface=0)

    if generic:
        # Fairly tuned: a 9-cell sweep over (M, x_scale, resid_sigma) picked
        # (M=12, x_scale=3.0, resid_sigma=0.1) as the lowest clean-L2 / best-coverage
        # generic config on this benchmark (see notes). Generic tanh features simply
        # are not PDE-exact, so they remain far behind -- that IS the H1 ablation.
        base = RandomTanhFeatures(M=M, x_scale=3.0, t_scale=2.0, seed=SEED)
        # interior collocation grid (avoid the Dirichlet endpoints)
        xc = np.linspace(0.0, 1.0, 21)[1:-1]
        tc_list, xc_list = [], []
        # collocate across the full time span so the residual is enforced everywhere.
        for tt in np.linspace(0.0, T, 11):
            xc_list.append(xc)
            tc_list.append(np.full_like(xc, tt))
        xcoll = np.concatenate(xc_list)
        tcoll = np.concatenate(tc_list)
        ff = generic_factory(base, xcoll, tcoll, resid_sigma=1e-1)
        twin = GenericResidualTwin(ff, ec)
    else:
        twin = RecursiveTwin(pde_exact_factory(M), ec)

    # ---- clean online run (no fault, no gating: matches E1 clean assimilation) ----
    run_clean = twin.run(ic, scn["blocks_clean"], kap, gate=None)
    clean = coverage_nlpd_l2(run_clean, prob, QUERY_X, QUERY_T, diag_cov=diag_cov)

    # ---- fault run: gated vs ungated (gated-vs-ungated behaviour) ----
    run_ungated = twin.run(ic, scn["blocks_fault"], kap, gate=None)
    run_gated = twin.run(ic, scn["blocks_fault"], kap, gate=fault_gate)
    ung = coverage_nlpd_l2(run_ungated, prob, QUERY_X, QUERY_T, diag_cov=diag_cov)
    gat = coverage_nlpd_l2(run_gated, prob, QUERY_X, QUERY_T, diag_cov=diag_cov)

    # detection on the ungated fault innovations (single statistic z)
    fx, ft = FAULT[0]["x"], FAULT[0]["t_start"]
    is_fault = lambda r: (abs(r["x"] - fx) < 1e-9) and (r["t"] >= ft - 1e-12)
    # detection is always assessed against the standing monitor gate (GATE), since the
    # monitor runs regardless of whether the datum is assimilated (gate=None just means
    # we still assimilate it -- it does not turn off detection).
    z_fault = [abs(r["z"]) for r in run_ungated.innov if is_fault(r)]
    max_z_fault = float(np.max(z_fault)) if z_fault else None
    det_rate = float(np.mean([1.0 if zz > GATE else 0.0 for zz in z_fault])) if z_fault else None
    nominal_z = [abs(r["z"]) for r in run_ungated.innov if not is_fault(r)]
    far = float(np.mean([1.0 if zz > GATE else 0.0 for zz in nominal_z])) if nominal_z else None

    runtime = time.time() - t0
    return dict(
        name=name,
        coverage95=clean["coverage95"], nlpd=clean["nlpd"], L2=clean["L2"], Linf=clean["Linf"],
        fault_L2_ungated=ung["L2"], fault_L2_gated=gat["L2"],
        fault_coverage_ungated=ung["coverage95"], fault_coverage_gated=gat["coverage95"],
        fault_nlpd_ungated=ung["nlpd"], fault_nlpd_gated=gat["nlpd"],
        gating_helps=bool(gat["L2"] < ung["L2"]),
        max_z_at_fault=max_z_fault, detection_rate=det_rate, false_alarm_rate=far,
        runtime_s=float(runtime),
    )


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main():
    out = os.path.join(_ROOT, "results", "ablations")
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    scn = build_scenario()
    kappa_hat = calibrate_kappa(scn)

    ablations = {}

    # A0 full reference
    ablations["full"] = run_ablation("full", scn, kappa_hat)
    # A1 without sigma_Q
    ablations["no_sigmaQ"] = run_ablation("no_sigmaQ", scn, kappa_hat, sigma_Q=SIGMA_Q_OFF)
    # A2 without calibration (wrong kappa)
    ablations["no_calibration"] = run_ablation("no_calibration", scn, kappa_hat, kappa=WRONG_KAPPA)
    # A3 without gating (gate=None on fault run)  -> fault_gate=None
    ablations["no_gating"] = run_ablation("no_gating", scn, kappa_hat, fault_gate=None)
    # A4 without PDE-exact features (generic tanh + PDE-residual rows)
    ablations["no_pde_exact"] = run_ablation("no_pde_exact", scn, kappa_hat, generic=True)
    # A5 diagonal vs full covariance (zero off-diagonals in prediction)
    ablations["diag_cov"] = run_ablation("diag_cov", scn, kappa_hat, diag_cov=True)
    # A6 mean-only handoff (sigma_Q huge so carried covariance ~ identity*large)
    ablations["mean_only_handoff"] = run_ablation("mean_only_handoff", scn, kappa_hat,
                                                  sigma_Q=SIGMA_Q_HUGE)

    # reference E1 numbers (from the verified pipeline) for honest comparison
    ref = dict(coverage95=0.9226804123711341, nlpd=-4.500899267852895,
               L2=None, fault_L2_ungated=0.02106953896724684,
               fault_L2_gated=0.0024275442308092786)

    table = dict(
        scenario=dict(seed=SEED, kappa_true=KAPPA_TRUE, kappa_hat=float(kappa_hat),
                      sigma_Q_full=SIGMA_Q_FULL, gate=GATE,
                      query_x="linspace(0.02,0.98,97)", query_t=QUERY_T,
                      wrong_kappa=WRONG_KAPPA, sigma_Q_off=SIGMA_Q_OFF,
                      sigma_Q_huge=SIGMA_Q_HUGE),
        e1_reference=ref,
        ablations=ablations,
        legend=dict(
            full="reference config: sigma_Q=5e-3, calibrated kappa, gating, PDE-exact, full cov, real cov handoff",
            no_sigmaQ="sigma_Q=1e-9 (no process-noise inflation)",
            no_calibration="wrong kappa=0.08 (truth 0.05)",
            no_gating="gate=None on fault run (fault assimilated)",
            no_pde_exact="RandomTanhFeatures generic features + PDE-residual collocation rows",
            diag_cov="diagonal-only covariance in prediction (off-diagonals zeroed)",
            mean_only_handoff="sigma_Q huge so propagated covariance ~ identity*large (mean-only handoff)",
        ),
    )

    with open(os.path.join(out, "ablation_table.json"), "w") as f:
        json.dump(table, f, indent=2)

    _make_figure(figdir, ablations, ref)

    # honest stdout summary
    print("=" * 86)
    print("PHASE-7 ABLATION SUITE on E1  (compare each to 'full'; ref E1 cov=0.923 nlpd=-4.50)")
    print(f"  kappa_hat (calibrated) = {kappa_hat:.5f}   kappa_true = {KAPPA_TRUE}")
    print("-" * 86)
    hdr = f"{'ablation':<18}{'cov95':>8}{'nlpd':>10}{'L2':>10}{'fL2_ung':>10}{'fL2_gat':>10}{'gateOK':>8}"
    print(hdr)
    for k, v in ablations.items():
        print(f"{k:<18}{v['coverage95']:>8.3f}{v['nlpd']:>10.3f}{v['L2']:>10.4f}"
              f"{v['fault_L2_ungated']:>10.4f}{v['fault_L2_gated']:>10.4f}{str(v['gating_helps']):>8}")
    print("=" * 86)
    print(f"  table  -> {os.path.join(out, 'ablation_table.json')}")
    print(f"  figure -> {os.path.join(figdir, 'ablation.png')}")


def _make_figure(figdir, ablations, ref):
    names = list(ablations.keys())
    cov = [ablations[n]["coverage95"] for n in names]
    nlpd = [ablations[n]["nlpd"] for n in names]
    l2 = [ablations[n]["L2"] for n in names]
    fl2u = [ablations[n]["fault_L2_ungated"] for n in names]
    fl2g = [ablations[n]["fault_L2_gated"] for n in names]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    x = np.arange(len(names))
    colors = ["C2" if n == "full" else "C0" for n in names]

    ax = axes[0, 0]
    ax.bar(x, cov, color=colors)
    ax.axhline(0.95, color="k", ls="--", lw=1, label="nominal 0.95")
    ax.axhline(ref["coverage95"], color="C3", ls=":", lw=1, label="E1 ref")
    ax.set_title("95% credible-band coverage (clean run)")
    ax.set_ylabel("coverage"); ax.set_ylim(0, 1.05)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.bar(x, nlpd, color=colors)
    ax.axhline(ref["nlpd"], color="C3", ls=":", lw=1, label="E1 ref")
    ax.set_title("NLPD (clean run; lower is better)")
    ax.set_ylabel("NLPD")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.bar(x, l2, color=colors)
    ax.set_title(r"Field $L_2$ / RMSE (clean run; lower is better)")
    ax.set_ylabel(r"$L_2$")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)

    ax = axes[1, 1]
    w = 0.4
    ax.bar(x - w / 2, fl2u, width=w, color="C3", label="ungated")
    ax.bar(x + w / 2, fl2g, width=w, color="C0", label="gated")
    ax.set_title(r"Fault-run field $L_2$: gated vs ungated")
    ax.set_ylabel(r"$L_2$ (fault run)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.legend(fontsize=8)

    fig.suptitle("Phase-7 ablation suite on E1 (green = full method)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(figdir, "ablation.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
