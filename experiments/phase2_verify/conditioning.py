#!/usr/bin/env python
"""Conditioning study for PDE-exact and generic feature banks.

Hypothesis H1: a PDE-*exact* random-feature bank (whose modes satisfy the heat
equation and Dirichlet BCs analytically) yields a *well-conditioned* whitened
least-squares design that needs only IC + sensor + Tikhonov rows -- no PDE
collocation rows. A *generic* feature bank (random tanh) does NOT satisfy the PDE,
so the assembly must add PDE-residual collocation rows; those raw rows carry the
operator weight (here ~ w_j^2 for the diffusion term) and *dominate* the sensor
rows, wrecking the conditioning. Per-feature **operator-scale** row normalization
(RandomTanhFeatures.operator_scale) rescales each PDE column by ||L phi_j|| so the
PDE rows no longer dominate, restoring conditioning.

For M in [4,8,12,16,24,32] we assemble three whitened block-0 designs on the SAME
E1 commissioning data and report cond(R) (= cond of the whitened design A, where
A = Q R) for each:

  (a) pde_exact      : IC + sensor + Tikhonov rows (no PDE rows).
  (b) generic_naive  : IC + sensor + Tikhonov + PDE-residual rows (NO row scaling).
  (c) generic_scaled : same, but PDE columns divided by per-feature ||L phi_j||
                       (operator-scale row normalization).

Outputs:
  results/phase2_verification/conditioning.json
  results/phase2_verification/figures/conditioning.png   (cond vs M, log-y).
"""
from __future__ import annotations
import os
import sys
import json
import time
from datetime import datetime

import numpy as np

# make the engine under src/ importable (file lives in experiments/phase2_verify/)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rfmdt.pdes import Heat1DProblem, make_blocks
from rfmdt.features import Heat1DExactFeatures, RandomTanhFeatures
from rfmdt.assimilation import WLSAssembler


# ----------------------------------------------------------------------------
# E1 commissioning configuration, using the same data as the proposed method.
# ----------------------------------------------------------------------------
SEED = 20260616
KAPPA_TRUE = 0.05
IC_COEFFS = {1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15}
T = 0.5

# E1 commissioning sensors / times / noise (configs/e1_heat1d.yaml).
COMM_SENSORS_X = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
COMM_TIMES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
COMM_NOISE = 0.01

# Block edges 0..0.5 step 0.1 -> block 0 is [0.0, 0.1].
BLOCK_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# Engine knobs matching E1 (lam Tikhonov ridge; IC sigma from ic_spec).
LAM = 1e-6
IC_SIGMA = 1e-3
IC_NODES = 41

# PDE-residual collocation rows for the generic bank: enforce L[u]=0 at an
# interior space-time grid inside block 0. sigma_pde is the assumed residual std.
PDE_NX = 21          # interior spatial collocation points
PDE_NT = 6           # temporal collocation points within block 0
SIGMA_PDE = 1.0      # PDE-residual row noise std (un-tuned baseline weight)

# generic random-tanh spreads (defaults from the engine); seed for reproducibility.
TANH_X_SCALE = 4.0
TANH_T_SCALE = 2.0

M_LIST = [4, 8, 12, 16, 24, 32]


def cond_of_design(A: np.ndarray) -> float:
    """Condition number of the whitened design A (= cond(R), A = Q R).

    We compute cond(R) from the reduced QR to mirror the engine's
    GaussianPosterior.condition_number(); numerically cond(R) == cond(A).
    """
    A = np.atleast_2d(np.asarray(A, float))
    _, R = np.linalg.qr(A, mode="reduced")
    return float(np.linalg.cond(R))


def build_commissioning():
    """Generate the E1 commissioning sample and bin into blocks (block 0 used)."""
    rng = np.random.default_rng(SEED)
    prob = Heat1DProblem(kappa_true=KAPPA_TRUE, ic_coeffs=IC_COEFFS, T=T)
    samp = prob.sample(COMM_SENSORS_X, COMM_TIMES, COMM_NOISE, rng)
    blocks = make_blocks(BLOCK_EDGES, samp)
    ic = prob.ic_spec(n_nodes=IC_NODES, sigma=IC_SIGMA)
    return prob, ic, blocks


def collocation_grid(t0: float, t1: float):
    """Interior space-time collocation points within a block [t0, t1]."""
    xc = np.linspace(0.0, 1.0, PDE_NX + 2)[1:-1]      # interior, exclude Dirichlet ends
    tc = np.linspace(t0, t1, PDE_NT)
    XX, TT = np.meshgrid(xc, tc, indexing="ij")
    return XX.ravel(), TT.ravel()


def assemble_pde_exact(M, ic, blk, kappa):
    """PDE-exact design: IC + sensor + Tikhonov rows (no PDE rows)."""
    feats = Heat1DExactFeatures(M=M, kappa=kappa, t0=blk.t0)
    asm = WLSAssembler(M)
    # IC rows at the block anchor (decay = 1 -> pure sine block).
    t_ic = np.full_like(np.atleast_1d(ic.x), blk.t0, dtype=float)
    Phi_ic = feats.phi(ic.x, t_ic)
    asm.add(Phi_ic, ic.u0, ic.sigma, tag="ic")
    # sensor rows (commissioning data in this block).
    if blk.n_obs > 0:
        Phi_s = feats.phi(blk.sx, blk.st)
        asm.add(Phi_s, blk.sy, blk.ssigma, tag="sensor")
    asm.add_tikhonov(LAM)
    A, _ = asm.stacked()
    return A


def assemble_generic(M, ic, blk, kappa, scaled: bool):
    """Generic random-tanh design: IC + sensor + Tikhonov + PDE-residual rows.

    scaled=False : raw PDE rows (naive); they carry the operator weight and dominate.
    scaled=True  : each PDE column divided by per-feature ||L phi_j|| (operator scale),
                   so PDE rows no longer dominate the sensor/IC rows.
    """
    feats = RandomTanhFeatures(M=M, x_scale=TANH_X_SCALE, t_scale=TANH_T_SCALE, seed=SEED)
    asm = WLSAssembler(M)
    # IC rows at the block anchor (generic features have no decay -> evaluate at t0).
    t_ic = np.full_like(np.atleast_1d(ic.x), blk.t0, dtype=float)
    Phi_ic = feats.phi(ic.x, t_ic)
    asm.add(Phi_ic, ic.u0, ic.sigma, tag="ic")
    # sensor rows.
    if blk.n_obs > 0:
        Phi_s = feats.phi(blk.sx, blk.st)
        asm.add(Phi_s, blk.sy, blk.ssigma, tag="sensor")
    asm.add_tikhonov(LAM)
    # PDE-residual collocation rows: L[phi_j] c = 0 at interior space-time points.
    xc, tc = collocation_grid(blk.t0, blk.t1)
    L = feats.heat_residual(xc, tc, kappa)        # (Ncoll, M)
    rhs = np.zeros(L.shape[0])
    if scaled:
        s = feats.operator_scale(xc, tc, kappa)   # (M,) per-feature ||L phi_j||
        L = L / s[None, :]                         # operator-scale row normalization
    asm.add(L, rhs, SIGMA_PDE, tag="pde")
    A, _ = asm.stacked()
    return A, feats


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    out_dir = os.path.join(root, "results", "phase2_verification")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    t_start = time.time()
    prob, ic, blocks = build_commissioning()
    blk0 = blocks[0]
    kappa = KAPPA_TRUE

    cond_pde_exact = []
    cond_generic_naive = []
    cond_generic_scaled = []
    pde_row_dominance = []   # diagnostic: max PDE-row norm / max sensor-row norm (naive)

    for M in M_LIST:
        A_exact = assemble_pde_exact(M, ic, blk0, kappa)
        A_naive, feats = assemble_generic(M, ic, blk0, kappa, scaled=False)
        A_scaled, _ = assemble_generic(M, ic, blk0, kappa, scaled=True)

        c_exact = cond_of_design(A_exact)
        c_naive = cond_of_design(A_naive)
        c_scaled = cond_of_design(A_scaled)
        cond_pde_exact.append(c_exact)
        cond_generic_naive.append(c_naive)
        cond_generic_scaled.append(c_scaled)

        # diagnostic: how badly do raw PDE rows dominate the sensor rows?
        xc, tc = collocation_grid(blk0.t0, blk0.t1)
        Lraw = feats.heat_residual(xc, tc, kappa) / SIGMA_PDE
        Phi_s = feats.phi(blk0.sx, blk0.st) / np.atleast_1d(blk0.ssigma)[:, None]
        pde_norm = float(np.max(np.linalg.norm(Lraw, axis=1)))
        sens_norm = float(np.max(np.linalg.norm(Phi_s, axis=1)))
        pde_row_dominance.append(pde_norm / max(sens_norm, 1e-30))

        print(f"M={M:3d}  cond[pde_exact]={c_exact:12.4e}  "
              f"cond[generic_naive]={c_naive:12.4e}  "
              f"cond[generic_scaled]={c_scaled:12.4e}  "
              f"(pde/sens row-norm={pde_row_dominance[-1]:.2e})")

    runtime = time.time() - t_start

    metrics = {
        "M_list": list(M_LIST),
        "cond_pde_exact": cond_pde_exact,
        "cond_generic_naive": cond_generic_naive,
        "cond_generic_scaled": cond_generic_scaled,
    }

    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "hypothesis": "H1: PDE-exact (or operator-scale row-normalized) features are "
                      "well-conditioned vs naive PDE-residual rows.",
        "seed": SEED,
        "kappa": kappa,
        "block": {"t0": blk0.t0, "t1": blk0.t1, "n_sensor_obs": int(blk0.n_obs)},
        "config": {
            "M_list": list(M_LIST),
            "comm_sensors_x": COMM_SENSORS_X,
            "comm_times": COMM_TIMES,
            "comm_noise": COMM_NOISE,
            "block_edges": BLOCK_EDGES,
            "lam": LAM,
            "ic_sigma": IC_SIGMA,
            "ic_nodes": IC_NODES,
            "pde_collocation": {"nx": PDE_NX, "nt": PDE_NT, "sigma_pde": SIGMA_PDE,
                                "n_points": int(PDE_NX * PDE_NT)},
            "tanh": {"x_scale": TANH_X_SCALE, "t_scale": TANH_T_SCALE},
        },
        "metrics": metrics,
        "diagnostics": {
            "pde_vs_sensor_row_norm_ratio_naive": pde_row_dominance,
        },
        "runtime_s": runtime,
    }

    json_path = os.path.join(out_dir, "conditioning.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    # ------------------------------- figure -------------------------------
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.semilogy(M_LIST, cond_generic_naive, "C3o-", lw=1.8, ms=6,
                label="generic + PDE rows (naive)")
    ax.semilogy(M_LIST, cond_generic_scaled, "C1s-", lw=1.8, ms=6,
                label="generic + PDE rows (operator-scaled)")
    ax.semilogy(M_LIST, cond_pde_exact, "C0^-", lw=1.8, ms=6,
                label="PDE-exact (no PDE rows)")
    ax.set_xlabel("M (number of features)")
    ax.set_ylabel(r"cond$(R)$ of whitened design")
    ax.set_title("Conditioning of PDE-exact and generic-feature designs")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig_path = os.path.join(fig_dir, "conditioning.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print("=" * 70)
    print("PHASE-2 H1 CONDITIONING STUDY (honest)")
    for i, M in enumerate(M_LIST):
        print(f"  M={M:3d}  exact={cond_pde_exact[i]:.3e}  "
              f"naive={cond_generic_naive[i]:.3e}  scaled={cond_generic_scaled[i]:.3e}")
    print(f"  runtime = {runtime:.3f} s")
    print(f"  json    -> {json_path}")
    print(f"  figure  -> {fig_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
