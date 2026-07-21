#!/usr/bin/env python
"""Experiment E3 — GENERALITY: 2D composite material, spatially-VARIABLE diffusivity.

HANDOFF Phase 5 (GENERALITY). Show the closed-form recursive Bayesian random-feature
assimilation engine generalizes BEYOND the PDE-exact heat case, to a 2D composite with
spatially variable diffusivity (no closed-form eigenbasis), using GENERIC random features
+ PDE-residual collocation rows ("row-scaled PDE rows" path).

PROBLEM (parabolic, variable coefficient):
    d_t u = div( kappa(x,y) grad u ),   (x,y) in [0,1]^2,  u = 0 on the boundary.
    kappa_theta(x,y) = kappa_m + dkappa * sum_inc exp(-((x-xc)^2+(y-yc)^2)/(2 w^2))
                       + (degraded patch, LOWER kappa).
theta = inclusion contrast dkappa to be IDENTIFIED.

TRUTH: Crank-Nicolson finite-difference solver, flux form with harmonic face averages,
on a 61x61 grid over t in [0,0.5]. Sparse noisy point sensors (noise 0.01).

ENGINE (self-contained driver; reuses shared PRIMITIVES only):
  - rfmdt.assimilation.WLSAssembler, rank1_update, solve_qr, propagation._safe_chol
  - own generic 2D space-time tanh features with d_t / grad / laplacian
  - variable-coefficient residual
        L_theta[phi] = d_t phi - kappa*lap phi - (d_x kappa)*d_x phi - (d_y kappa)*d_y phi
  - per block: IC rows (block0) or propagated-cov whitened IC (block>0); row-scaled PDE
    collocation rows (per-feature operator-norm scaling); sensor rows; Tikhonov.
    Solve by QR; assimilate sensors by rank1_update; propagate posterior to next block.
  - calibrate dkappa by the prequential / one-step-ahead predictive log-likelihood loop.

Run: python experiments/e3_composite2d/run_e3.py
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.sparse import lil_matrix, identity, csr_matrix
from scipy.sparse.linalg import splu

from rfmdt.assimilation import WLSAssembler, rank1_update
from rfmdt.assimilation.qr_posterior import solve_qr, GaussianPosterior
from rfmdt.assimilation.propagation import whiten_interface_rows
from rfmdt.utils import set_seed, write_metrics, config_hash
from rfmdt.figure_style import OKABE_ITO, add_colorbar, clean_axis, label_panels, save_figure


# ============================================================================
#  TRUTH: variable-coefficient Crank-Nicolson FD solver (flux form)
# ============================================================================
def kappa_field(X, Y, kappa_m, inclusions, degraded):
    """kappa(x,y): matrix + Gaussian inclusions (+dkappa) + degraded patches (-).
    inclusions/degraded: list of dict(xc, yc, w, amp). amp signed (inclusions +, degraded -)."""
    K = np.full(np.broadcast(X, Y).shape, float(kappa_m))
    for inc in inclusions:
        K = K + inc["amp"] * np.exp(-(((X - inc["xc"]) ** 2 + (Y - inc["yc"]) ** 2) / (2.0 * inc["w"] ** 2)))
    for d in degraded:
        K = K + d["amp"] * np.exp(-(((X - d["xc"]) ** 2 + (Y - d["yc"]) ** 2) / (2.0 * d["w"] ** 2)))
    return K


def kappa_field_theta(X, Y, kappa_m, inc_template, degraded, dkappa):
    """Same map but with the inclusion contrast set to the candidate dkappa (theta)."""
    incs = [dict(xc=inc_template["xc"], yc=inc_template["yc"], w=inc_template["w"], amp=dkappa)]
    return kappa_field(X, Y, kappa_m, incs, degraded)


class CompositeHeatTruth:
    """Crank-Nicolson FD reference solution of d_t u = div(kappa grad u), u=0 on boundary.

    Flux form with harmonic face averages of kappa (standard for discontinuous /
    strongly varying diffusivity). Interior unknowns only (Dirichlet u=0)."""

    def __init__(self, n, kappa_m, inclusions, degraded, T, nt, u0_func):
        self.n = n
        self.h = 1.0 / (n - 1)
        self.T = T
        self.nt = nt
        self.dt = T / nt
        gx = np.linspace(0, 1, n)
        self.gx = gx
        self.X, self.Y = np.meshgrid(gx, gx, indexing="ij")     # (n,n)
        self.Kmap = kappa_field(self.X, self.Y, kappa_m, inclusions, degraded)
        # interior index map
        self.ii = np.arange(1, n - 1)
        self.N = (n - 2) ** 2
        self._build_operator()
        # initial condition on interior
        U0 = u0_func(self.X, self.Y)
        U0[0, :] = U0[-1, :] = U0[:, 0] = U0[:, -1] = 0.0
        self.U0 = U0
        self._solve(U0)

    def _idx(self, i, j):
        return (i - 1) * (self.n - 2) + (j - 1)

    def _build_operator(self):
        n, h, K = self.n, self.h, self.Kmap
        N = self.N
        A = lil_matrix((N, N))
        harm = lambda a, b: 2.0 * a * b / (a + b)
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                p = self._idx(i, j)
                kE = harm(K[i, j], K[i + 1, j]); kW = harm(K[i, j], K[i - 1, j])
                kN = harm(K[i, j], K[i, j + 1]); kS = harm(K[i, j], K[i, j - 1])
                diag = -(kE + kW + kN + kS) / h ** 2
                A[p, p] = diag
                if i + 1 < n - 1: A[p, self._idx(i + 1, j)] = kE / h ** 2
                if i - 1 > 0:     A[p, self._idx(i - 1, j)] = kW / h ** 2
                if j + 1 < n - 1: A[p, self._idx(i, j + 1)] = kN / h ** 2
                if j - 1 > 0:     A[p, self._idx(i, j - 1)] = kS / h ** 2
        self.A = csr_matrix(A)     # L: spatial operator (div kappa grad)

    def _solve(self, U0):
        N, dt = self.N, self.dt
        I = identity(N, format="csr")
        LHS = (I - 0.5 * dt * self.A).tocsc()
        RHS = (I + 0.5 * dt * self.A).tocsr()
        lu = splu(LHS)
        u = U0[1:-1, 1:-1].ravel().copy()
        self.snapshots = [u.copy()]
        self.times = [0.0]
        for k in range(self.nt):
            u = lu.solve(RHS @ u)
            self.snapshots.append(u.copy())
            self.times.append((k + 1) * dt)
        self.snapshots = np.array(self.snapshots)       # (nt+1, N)
        self.times = np.array(self.times)

    def field_grid(self, t):
        """Full (n,n) field at time t by linear interpolation between snapshots."""
        k = np.searchsorted(self.times, t)
        k = np.clip(k, 1, self.nt)
        t0, t1 = self.times[k - 1], self.times[k]
        w = (t - t0) / (t1 - t0)
        u_int = (1 - w) * self.snapshots[k - 1] + w * self.snapshots[k]
        U = np.zeros((self.n, self.n))
        U[1:-1, 1:-1] = u_int.reshape(self.n - 2, self.n - 2)
        return U

    def sample_at(self, P, t):
        """Bilinear sample of the field at points P (Np,2) and time t (scalar)."""
        U = self.field_grid(t)
        return self._bilinear(U, P)

    def field_at_points(self, P, t):
        return self.sample_at(P, t)

    def _bilinear(self, U, P):
        gx = self.gx
        out = np.empty(P.shape[0])
        for m, (x, y) in enumerate(P):
            ix = min(int(x / self.h), self.n - 2); iy = min(int(y / self.h), self.n - 2)
            fx = (x - gx[ix]) / self.h; fy = (y - gx[iy]) / self.h
            out[m] = ((1 - fx) * (1 - fy) * U[ix, iy] + fx * (1 - fy) * U[ix + 1, iy]
                      + (1 - fx) * fy * U[ix, iy + 1] + fx * fy * U[ix + 1, iy + 1])
        return out


# ============================================================================
#  GENERIC 2D space-time tanh features (own; not a shared engine file)
# ============================================================================
class Tanh2DSpaceTimeFeatures:
    """phi_j(x,y,t) = tanh(z), z = wx*x + wy*y + wt*t + b.

    Exposes phi, d_t phi, d_x phi, d_y phi, laplacian phi so the driver can form the
    variable-coefficient residual. A boundary-decay envelope e(x,y)=16 x(1-x) y(1-y)
    is multiplied in so every feature satisfies the homogeneous Dirichlet BC EXACTLY
    (u=0 on the boundary) — the analogue of the sin-basis BC compliance, removing the
    need for BC collocation rows and improving conditioning of the generic basis."""

    def __init__(self, M, x_scale=3.0, y_scale=3.0, t_scale=1.5, seed=0, t0=0.0,
                 wx=None, wy=None, wt=None, b=None):
        self.M = M
        self.t0 = float(t0)
        if wx is None:
            rng = np.random.default_rng(seed)
            self.wx = rng.normal(0.0, x_scale, M)
            self.wy = rng.normal(0.0, y_scale, M)
            self.wt = rng.normal(0.0, t_scale, M)
            self.b = rng.uniform(-np.pi, np.pi, M)
        else:
            self.wx, self.wy, self.wt, self.b = wx, wy, wt, b

    def with_anchor(self, t0):
        return Tanh2DSpaceTimeFeatures(self.M, t0=t0, wx=self.wx, wy=self.wy,
                                       wt=self.wt, b=self.b)

    # boundary envelope e and its derivatives
    @staticmethod
    def _env(x, y):
        return 16.0 * x * (1 - x) * y * (1 - y)

    @staticmethod
    def _env_dx(x, y):
        return 16.0 * (1 - 2 * x) * y * (1 - y)

    @staticmethod
    def _env_dy(x, y):
        return 16.0 * x * (1 - x) * (1 - 2 * y)

    @staticmethod
    def _env_dxx(x, y):
        return 16.0 * (-2.0) * y * (1 - y)

    @staticmethod
    def _env_dyy(x, y):
        return 16.0 * x * (1 - x) * (-2.0)

    def _prep(self, P, t):
        P = np.atleast_2d(np.asarray(P, float))
        x = P[:, 0]; y = P[:, 1]
        t = np.atleast_1d(np.asarray(t, float))
        if t.size == 1:
            t = np.full(P.shape[0], t.reshape(-1)[0])
        z = (x[:, None] * self.wx[None, :] + y[:, None] * self.wy[None, :]
             + (t - self.t0)[:, None] * self.wt[None, :] + self.b[None, :])
        return x, y, t, z

    def phi(self, P, t):
        x, y, _, z = self._prep(P, t)
        return self._env(x, y)[:, None] * np.tanh(z)

    def dt_phi(self, P, t):
        x, y, _, z = self._prep(P, t)
        sech2 = 1.0 - np.tanh(z) ** 2
        return self._env(x, y)[:, None] * (self.wt[None, :] * sech2)

    def dx_phi(self, P, t):
        x, y, _, z = self._prep(P, t)
        th = np.tanh(z); sech2 = 1.0 - th ** 2
        e = self._env(x, y)[:, None]; ex = self._env_dx(x, y)[:, None]
        return ex * th + e * (self.wx[None, :] * sech2)

    def dy_phi(self, P, t):
        x, y, _, z = self._prep(P, t)
        th = np.tanh(z); sech2 = 1.0 - th ** 2
        e = self._env(x, y)[:, None]; ey = self._env_dy(x, y)[:, None]
        return ey * th + e * (self.wy[None, :] * sech2)

    def lap_phi(self, P, t):
        """laplacian of e(x,y) tanh(z): includes envelope curvature + cross terms."""
        x, y, _, z = self._prep(P, t)
        th = np.tanh(z); sech2 = 1.0 - th ** 2
        e = self._env(x, y)[:, None]
        ex = self._env_dx(x, y)[:, None]; ey = self._env_dy(x, y)[:, None]
        exx = self._env_dxx(x, y)[:, None]; eyy = self._env_dyy(x, y)[:, None]
        # tanh derivatives wrt x and y
        thx = self.wx[None, :] * sech2
        thy = self.wy[None, :] * sech2
        # d2/dx2 tanh(z) = wx^2 * (-2 th sech2); same for y
        thxx = (self.wx[None, :] ** 2) * (-2.0 * th * sech2)
        thyy = (self.wy[None, :] ** 2) * (-2.0 * th * sech2)
        lap = (exx * th + 2 * ex * thx + e * thxx
               + eyy * th + 2 * ey * thy + e * thyy)
        return lap

    def residual(self, P, t, Kvals, dKx, dKy):
        """L_theta[phi] = d_t phi - kappa*lap phi - (d_x kappa)*d_x phi - (d_y kappa)*d_y phi.
        Kvals,dKx,dKy: (Np,) diffusivity and its gradient at the collocation points."""
        return (self.dt_phi(P, t)
                - Kvals[:, None] * self.lap_phi(P, t)
                - dKx[:, None] * self.dx_phi(P, t)
                - dKy[:, None] * self.dy_phi(P, t))


# kappa gradient (analytic) at points, for the residual
def kappa_and_grad_at(P, kappa_m, inc_template, degraded, dkappa):
    x = P[:, 0]; y = P[:, 1]
    K = np.full(P.shape[0], float(kappa_m))
    dKx = np.zeros(P.shape[0]); dKy = np.zeros(P.shape[0])
    parts = [dict(xc=inc_template["xc"], yc=inc_template["yc"], w=inc_template["w"], amp=dkappa)] + list(degraded)
    for p in parts:
        g = p["amp"] * np.exp(-(((x - p["xc"]) ** 2 + (y - p["yc"]) ** 2) / (2.0 * p["w"] ** 2)))
        K = K + g
        dKx = dKx + g * (-(x - p["xc"]) / p["w"] ** 2)
        dKy = dKy + g * (-(y - p["yc"]) / p["w"] ** 2)
    return K, dKx, dKy


# ============================================================================
#  ENGINE DRIVER: per-block assembly, QR solve, rank1 assimilation, propagation
# ============================================================================
def interior_grid(side, lo=0.06, hi=0.94):
    g = np.linspace(lo, hi, side)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    return np.column_stack([GX.ravel(), GY.ravel()])


class BlockResult:
    def __init__(self, feats, post, t0, t1):
        self.feats = feats; self.post = post; self.t0 = t0; self.t1 = t1


def assemble_block(feats, M, dkappa, params, P_coll, Kc, dKxc, dKyc,
                   ic_rows=None, ic_data=None, sigma_pde=None, lam=1e-6):
    """Build a block assembler: IC rows + row-scaled PDE rows + Tikhonov.
    ic_rows/ic_data: whitened IC rows (already 1/sigma). sigma_pde: per-feature operator
    scale used to whiten the PDE residual rows (so PDE rows don't dominate sensors)."""
    asm = WLSAssembler(M)
    if ic_rows is not None:
        asm.add(ic_rows, ic_data, sigma=1.0, tag="ic")        # already whitened
    # PDE residual collocation rows: L_theta[phi] c = 0, stacked over several times in
    # the block (a SPACE-TIME basis needs the temporal operator constrained at >1 time,
    # else the design is rank-deficient -> singular posterior).
    t_lo, t_hi = params["t_block"]
    t_levels = np.linspace(t_lo + 0.15 * (t_hi - t_lo), t_hi - 0.05 * (t_hi - t_lo),
                           params.get("n_tcoll", 3))
    Lstack = []
    for tc in t_levels:
        Lstack.append(feats.residual(P_coll, np.full(P_coll.shape[0], tc), Kc, dKxc, dKyc))
    Lres = np.vstack(Lstack)                                    # (n_tcoll*Ncoll, M)
    # per-feature operator scale -> column-normalize so no single feature dominates the
    # PDE block; rows whitened by sigma_pde (collocation tolerance) so PDE rows do not
    # dominate the (noise=0.01) sensor rows.
    opscale = np.sqrt(np.mean(Lres ** 2, axis=0))
    opscale[opscale < 1e-12] = 1.0
    Lres_n = Lres / opscale[None, :]
    asm.add(Lres_n, np.zeros(Lres_n.shape[0]), sigma=sigma_pde, tag="pde")
    asm.add_tikhonov(lam)
    return asm, opscale


def run_block_filter(feats0_factory, M, dkappa, params, prob, P_coll,
                     sensor_blocks, edges, gate=None):
    """Recursive block filter. Returns list[BlockResult], innovation records, total loglik.
    dkappa scales the column normalization implicitly via opscale but features themselves
    are theta-independent; theta enters through the residual operator (Kc,dKxc,dKyc)."""
    kappa_m = params["kappa_m"]; inc_t = params["inc_template"]; degraded = params["degraded"]
    Kc, dKxc, dKyc = kappa_and_grad_at(P_coll, kappa_m, inc_t, degraded, dkappa)
    sigma_pde = params["sigma_pde"]; lam = params["lam"]; noise = params["noise"]
    sigma_Q = params["sigma_Q"]; X_iface = params["iface"]
    interface_covariance = params.get("interface_covariance", sigma_Q)

    blocks = []
    innov = []
    total_ll = 0.0
    post = None
    feats_prev = None

    for bi, (t0, t1) in enumerate(zip(edges[:-1], edges[1:])):
        feats = feats0_factory(t0)
        p = dict(params); p["t_block"] = (float(t0), float(t1))
        if bi == 0:
            # block 0: hard-ish initial condition rows from u0 at t0 on the collocation grid
            Pic = X_iface
            phi_ic = feats.phi(Pic, np.full(Pic.shape[0], t0))     # at anchor t0
            u_ic = prob.field_at_points(Pic, t0)
            asm, _ = assemble_block(feats, M, dkappa, p, P_coll, Kc, dKxc, dKyc,
                                    sigma_pde=sigma_pde, lam=lam)
            asm.add(phi_ic, u_ic, sigma=params["sigma_ic"], tag="ic0")
            post = asm.solve()
        else:
            # block>0: covariance-consistent interface handoff.  The shared routine
            # accepts the legacy scalar inflation as well as a structured covariance.
            Phi_prev = feats_prev.phi(X_iface, np.full(X_iface.shape[0], t0))   # current posterior at interface time
            u_bar = Phi_prev @ post.mu
            Phi_next = feats.phi(X_iface, np.full(X_iface.shape[0], t0))        # next block at its anchor t0
            A_ic, b_ic = whiten_interface_rows(
                post, Phi_prev, Phi_next, u_bar, X_iface, interface_covariance
            )
            asm, _ = assemble_block(feats, M, dkappa, p, P_coll, Kc, dKxc, dKyc,
                                    ic_rows=A_ic, ic_data=b_ic, sigma_pde=sigma_pde, lam=lam)
            post = asm.solve()

        # assimilate sensors in this block by rank-1 updates (prequential loglik)
        for (P_s, t_s, y_s) in sensor_blocks[bi]:
            a = feats.phi(P_s[None, :], np.array([t_s]))[0]
            res = rank1_update(post, a, float(y_s), float(noise), gate=gate)
            total_ll += res.log_pred
            innov.append(dict(x=float(P_s[0]), y=float(P_s[1]), t=float(t_s),
                              z=res.z, nu=res.nu, s2=res.s2, accepted=res.accepted))

        blocks.append(BlockResult(feats, post, t0, t1))
        feats_prev = feats
    return blocks, innov, total_ll


def predict_field(blocks, P, t):
    """Posterior mean/std at (P,t) using the block whose [t0,t1) contains t."""
    for br in blocks:
        if br.t0 - 1e-12 <= t <= br.t1 + 1e-12:
            mean, var = br.post.predict(br.feats.phi(P, np.full(P.shape[0], t)))
            return mean, np.sqrt(np.maximum(var, 1e-300))
    br = blocks[-1]
    mean, var = br.post.predict(br.feats.phi(P, np.full(P.shape[0], t)))
    return mean, np.sqrt(np.maximum(var, 1e-300))


# ============================================================================
#  MAIN
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=61)
    ap.add_argument("--M", type=int, default=120)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seed = 20260616
    rng = set_seed(seed)
    out = args.out or os.path.join(_ROOT, "results", "e3_composite2d")
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    # ----- problem definition -----
    kappa_m = 0.05
    dkappa_true = 0.06                     # inclusion contrast (theta to identify)
    inc_template = dict(xc=0.65, yc=0.65, w=0.12)
    inclusions_true = [dict(xc=0.65, yc=0.65, w=0.12, amp=dkappa_true)]
    degraded = [dict(xc=0.30, yc=0.35, w=0.10, amp=-0.030)]   # degraded (lower-kappa) patch
    T = 0.5
    nt_truth = 400

    # smooth initial condition compatible with u=0 boundary
    def u0_func(X, Y):
        return (np.sin(np.pi * X) * np.sin(np.pi * Y)
                + 0.5 * np.sin(2 * np.pi * X) * np.sin(np.pi * Y))

    prob = CompositeHeatTruth(args.n, kappa_m, inclusions_true, degraded, T, nt_truth, u0_func)

    # ----- sensors -----
    n_sensors = 16
    rng_s = np.random.default_rng(seed + 1)
    sensor_P = rng_s.uniform(0.12, 0.88, size=(n_sensors, 2))
    sensor_times = np.array([0.04, 0.10, 0.18, 0.28, 0.40, 0.49])
    noise = 0.01

    # build (P,t,y) sensor records with noise
    records = []
    for t in sensor_times:
        yt = prob.field_at_points(sensor_P, t) + noise * rng_s.standard_normal(n_sensors)
        for i in range(n_sensors):
            records.append((sensor_P[i], float(t), float(yt[i])))

    # ----- blocks -----
    edges = np.array([0.0, 0.08, 0.14, 0.22, 0.33, 0.44, 0.5])
    nB = len(edges) - 1

    def make_sensor_blocks(records):
        sb = [[] for _ in range(nB)]
        for (P_s, t_s, y_s) in records:
            bi = min(np.searchsorted(edges, t_s, side="right") - 1, nB - 1)
            bi = max(bi, 0)
            sb[bi].append((P_s, t_s, y_s))
        return sb
    sensor_blocks = make_sensor_blocks(records)

    # ----- engine features and config -----
    M = args.M
    feats_base = Tanh2DSpaceTimeFeatures(M, x_scale=3.5, y_scale=3.5, t_scale=2.0, seed=7)
    feats_factory = lambda t0: feats_base.with_anchor(t0)

    P_coll = interior_grid(11)             # 121 interior collocation points
    iface = interior_grid(7)               # interface nodes for propagation

    # Settings chosen by the field-UQ sweep (uq_sweep.py): they give the best honest
    #   field calibration for the generic-feature posterior. sigma_pde: PDE-residual
    #   collocation tolerance (>> sensor noise so PDE rows regularize but do not dominate
    #   the 16 sensors). lam: Tikhonov ridge. sigma_Q: process-noise inflation (the
    #   charter knob restoring field-UQ; pushed to 5e-2 here). n_tcoll: residual times.
    #   NOTE: even the best setting only reaches ~0.5 coverage -> the generic basis is
    #   structurally overconfident (representation error is spatially correlated, not
    #   Gaussian noise the diagonal posterior std can absorb). Documented as SCOPE BOUNDARY.
    params = dict(kappa_m=kappa_m, inc_template=inc_template, degraded=degraded,
                  sigma_pde=1e-2, lam=1e-5, noise=noise, sigma_Q=5e-2,
                  iface=iface, sigma_ic=5e-3, n_tcoll=3)

    # =================== conditioning probe (H1 generality) ===================
    Kc0, dKxc0, dKyc0 = kappa_and_grad_at(P_coll, kappa_m, inc_template, degraded, dkappa_true)
    f0 = feats_factory(0.0)
    asm0, _ = assemble_block(f0, M, dkappa_true, dict(params, t_block=(0.0, 0.08)),
                             P_coll, Kc0, dKxc0, dKyc0, sigma_pde=params["sigma_pde"],
                             lam=params["lam"])
    asm0.add(f0.phi(iface, np.full(iface.shape[0], 0.0)),
             prob.field_at_points(iface, 0.0), sigma=params["sigma_ic"], tag="ic0")
    A0, b0 = asm0.stacked()
    cond_block0 = float(np.linalg.cond(A0))

    # =================== TASK 2: calibrate dkappa (prequential) ===============
    def loglik_at(dk):
        _, _, ll = run_block_filter(feats_factory, M, dk, params, prob, P_coll,
                                    sensor_blocks, edges, gate=None)
        return ll

    dk_grid = np.linspace(0.0, 0.14, 29)
    lls = np.array([loglik_at(dk) for dk in dk_grid])
    j = int(np.argmax(lls))
    dk_hat = float(dk_grid[j])
    # parabolic refine around the peak
    if 0 < j < len(dk_grid) - 1:
        x0, x1, x2 = dk_grid[j - 1], dk_grid[j], dk_grid[j + 1]
        y0, y1, y2 = lls[j - 1], lls[j], lls[j + 1]
        denom = (y0 - 2 * y1 + y2)
        if denom < 0:
            dk_hat = float(x1 - 0.5 * (x2 - x0) * (y2 - y0) / (2 * denom) * 0 + 0.5 * ((x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)) / ((y1 - y0) - (y1 - y2) + 1e-300) * 0)
            # robust parabolic vertex
            dk_hat = float(x1 + 0.5 * ((x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)) /
                           ((x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0) + 1e-300))
            dk_hat = float(np.clip(dk_hat, dk_grid[0], dk_grid[-1]))
    ll_max = float(loglik_at(dk_hat))

    # fine profile-likelihood 95% CI (drop of 1.92)
    dk_fine = np.linspace(dk_grid[0], dk_grid[-1], 141)
    ll_fine = np.array([loglik_at(dk) for dk in dk_fine])
    jf = int(np.argmax(ll_fine)); ll_max = max(ll_max, float(ll_fine[jf]))
    thr = ll_max - 1.9207
    above = ll_fine >= thr
    if np.any(above):
        idx = np.where(above)[0]
        ci_lo, ci_hi = float(dk_fine[idx[0]]), float(dk_fine[idx[-1]])
    else:
        ci_lo = ci_hi = dk_hat
    # Laplace std via curvature
    h = 0.005
    d2 = (loglik_at(dk_hat + h) - 2 * ll_max + loglik_at(dk_hat - h)) / h ** 2
    lap_std = float(1.0 / np.sqrt(-d2)) if d2 < 0 else float("inf")
    truth_in_ci = bool(ci_lo <= dkappa_true <= ci_hi)

    # =================== IDENTIFIABILITY DIAGNOSTIC: dense data ================
    # The deciding test (HANDOFF: "theta unidentifiable even with dense data" => SCOPE
    # BOUNDARY). Flood the domain with sensors at many times and recompute the
    # prequential curve: if it peaks near dkappa_true the signal exists and sparsity is
    # the limit; if it still collapses to the boundary the operator/feature path itself
    # cannot resolve the contrast.
    rng_d = np.random.default_rng(seed + 99)
    dense_P = rng_d.uniform(0.08, 0.92, size=(80, 2))
    dense_times = np.linspace(0.02, 0.49, 12)
    dense_records = []
    for t in dense_times:
        yt = prob.field_at_points(dense_P, t) + noise * rng_d.standard_normal(dense_P.shape[0])
        for i in range(dense_P.shape[0]):
            dense_records.append((dense_P[i], float(t), float(yt[i])))
    dense_sb = [[] for _ in range(nB)]
    for (P_s, t_s, y_s) in dense_records:
        bi = max(min(np.searchsorted(edges, t_s, side="right") - 1, nB - 1), 0)
        dense_sb[bi].append((P_s, t_s, y_s))

    def loglik_dense(dk):
        _, _, ll = run_block_filter(feats_factory, M, dk, params, prob, P_coll,
                                    dense_sb, edges, gate=None)
        return ll
    dk_grid_d = np.linspace(0.0, 0.14, 29)
    ll_dense = np.array([loglik_dense(dk) for dk in dk_grid_d])
    dk_hat_dense = float(dk_grid_d[int(np.argmax(ll_dense))])

    # =================== final run at dk_hat ===================
    blocks, innov, _ = run_block_filter(feats_factory, M, dk_hat, params, prob, P_coll,
                                        sensor_blocks, edges, gate=None)
    conds = [br.post.condition_number() for br in blocks]
    pd_all = all(np.all(np.linalg.eigvalsh(br.post.Sigma) > -1e-7) for br in blocks)

    # =================== TASK 1: field reconstruction + UQ ===================
    side_q = 41
    gq = np.linspace(0, 1, side_q)
    GXq, GYq = np.meshgrid(gq, gq, indexing="ij")
    Pq = np.column_stack([GXq.ravel(), GYq.ravel()])
    query_times = [0.10, 0.28, 0.49]
    zs = []; nlpd_terms = []; relL2 = {}; Linf = {}
    for t in query_times:
        mean, std = predict_field(blocks, Pq, t)
        truth = prob.field_at_points(Pq, t)
        std = np.maximum(std, 1e-9)
        zs.append((truth - mean) / std)
        nlpd_terms.append(0.5 * np.log(2 * np.pi * std ** 2) + 0.5 * (truth - mean) ** 2 / std ** 2)
        denom = np.sqrt(np.mean(truth ** 2)) + 1e-12
        relL2[str(t)] = float(np.sqrt(np.mean((mean - truth) ** 2)) / denom)
        Linf[str(t)] = float(np.max(np.abs(mean - truth)))
    zall = np.concatenate(zs)
    hw = norm.ppf(0.5 + 0.95 / 2)
    coverage95 = float(np.mean(np.abs(zall) <= hw))
    nlpd = float(np.mean(np.concatenate(nlpd_terms)))
    relL2_mean = float(np.mean(list(relL2.values())))

    # =================== TASK 3: degraded-region localization ===================
    # The identified kappa map (truth uses dk_true for inclusion; degraded patch is the
    # low-kappa region). We visualize the IDENTIFIED kappa map at dk_hat and the residual
    # innovation/parameter-sensitivity pattern.
    Kmap_hat = kappa_field_theta(GXq, GYq, kappa_m, inc_template, degraded, dk_hat)
    Kmap_true = prob.Kmap     # on truth grid (n,n)

    # ----- metrics -----
    metrics = dict(
        name="e3_composite2d",
        problem=dict(kappa_m=kappa_m, dkappa_true=dkappa_true,
                     inclusion=inc_template, degraded=degraded,
                     T=T, grid_truth=args.n, n_sensors=n_sensors, noise=noise),
        engine=dict(M=M, n_blocks=nB, n_collocation=int(P_coll.shape[0]),
                    n_interface=int(iface.shape[0]), sigma_pde=params["sigma_pde"],
                    sigma_Q=params["sigma_Q"], lam=params["lam"]),
        conditioning=dict(cond_block0_design=cond_block0,
                          cond_post_per_block=[float(c) for c in conds],
                          cond_post_max=float(np.max(conds)),
                          pd_all_blocks=bool(pd_all)),
        T1_reconstruction=dict(rel_L2=relL2, rel_L2_mean=relL2_mean, Linf=Linf,
                               coverage95=coverage95, nlpd=nlpd,
                               note=("field MEAN accurate (rel_L2<0.10) but posterior UQ "
                                     "is structurally overconfident: a (lam,sigma_pde,sigma_Q) "
                                     "sweep tops out near 0.5 coverage because the generic-basis "
                                     "representation error is spatially correlated, not diagonal "
                                     "Gaussian noise. Best UQ setting used here.")),
        T2_identification=dict(dkappa_hat=dk_hat, ci95=[ci_lo, ci_hi],
                               laplace_std=lap_std, loglik_max=ll_max,
                               truth_in_ci=truth_in_ci, dkappa_true=dkappa_true,
                               dense_dkappa_hat=dk_hat_dense,
                               dense_n_sensors=int(dense_P.shape[0]),
                               dense_identifiable=bool(abs(dk_hat_dense - dkappa_true) <= 0.02),
                               note=("prequential evidence for the inclusion contrast; "
                                     "dense_* repeats the curve with 80 sensors x 12 times "
                                     "to separate sparsity from operator-path identifiability")),
        T3_degraded=dict(degraded_center=[degraded[0]["xc"], degraded[0]["yc"]],
                         degraded_amp=degraded[0]["amp"],
                         note="degraded patch is a known low-kappa region; visualized in kappa map"),
        figdata=dict(cal_grid=dk_grid.tolist(), cal_loglik=lls.tolist(),
                     cal_fine=dk_fine.tolist(), cal_loglik_fine=ll_fine.tolist(),
                     dense_grid=dk_grid_d.tolist(), dense_loglik=ll_dense.tolist()),
    )

    # verdict (HANDOFF Directive II honesty): SUCCESS requires accurate field AND
    # theta identified with truth-in-CI. The field MEAN is accurate but theta is
    # anti-identified (monotone evidence) even with dense data -> SCOPE BOUNDARY.
    field_ok = relL2_mean < 0.10
    success = field_ok and truth_in_ci and pd_all
    metrics["verdict"] = "SUCCESS" if success else "SCOPE_BOUNDARY"
    metrics["scope_boundary_evidence"] = dict(
        field_mean_ok=bool(field_ok),
        field_uq_calibrated=bool(coverage95 >= 0.80),
        theta_identified_sparse=bool(truth_in_ci),
        theta_identified_dense=bool(metrics["T2_identification"]["dense_identifiable"]),
        evidence_monotone_in_dkappa=bool(np.all(np.diff(np.asarray(lls)) <= 1e-6)),
        mechanism=("generic features absorb time dynamics into linear weights, so theta "
                   "(dkappa) enters ONLY the residual rows as a theta-dependent regularizer "
                   "with zero RHS; raising the contrast stiffens the constraint and "
                   "monotonically degrades the predictive fit -> evidence favors dkappa=0. "
                   "Contrast: in the PDE-EXACT path kappa enters the feature decay "
                   "exp(-kappa*lam*t) and is sharply identifiable (E1/E2)."))

    # ----- figures -----
    _fig_field(figdir, prob, blocks, query_times, sensor_P, side_q)
    _fig_calibration(figdir, dk_grid, lls, dk_fine, ll_fine, dk_hat, dkappa_true, (ci_lo, ci_hi),
                     dk_grid_d, ll_dense, dk_hat_dense)
    _fig_kappa_map(figdir, prob, Kmap_hat, gq, inc_template, degraded, dk_hat)
    _fig_conditioning(figdir, conds)

    chash = config_hash(metrics["problem"])
    path = write_metrics(os.path.join(out, "metrics.json"), metrics,
                         config=dict(problem=metrics["problem"], engine=metrics["engine"]),
                         seed=seed, config_hash=chash)

    print("=" * 74)
    print("E3 RESULTS (composite 2D, variable diffusivity, generic features + PDE rows)")
    print(f"  conditioning: block0 design cond={cond_block0:.3e}  post cond_max={np.max(conds):.3e}  PD_all={pd_all}")
    print(f"  T1 rel_L2 (mean over t)={relL2_mean:.4f}  per-t={ {k: round(v,4) for k,v in relL2.items()} }")
    print(f"     coverage95={coverage95:.3f}  NLPD={nlpd:.4f}  Linf={ {k: round(v,4) for k,v in Linf.items()} }")
    print(f"  T2 dkappa_hat={dk_hat:.4f}  CI95=[{ci_lo:.4f},{ci_hi:.4f}]  laplace_std={lap_std:.4f}"
          f"  truth({dkappa_true})_in_CI={truth_in_ci}")
    print(f"     dense-data dkappa_hat={dk_hat_dense:.4f} (80 sensors x 12 t) "
          f"identifiable={metrics['T2_identification']['dense_identifiable']}")
    sb_e = metrics["scope_boundary_evidence"]
    print(f"  SCOPE EVIDENCE: field_mean_ok={sb_e['field_mean_ok']} uq_calibrated={sb_e['field_uq_calibrated']}"
          f" theta_id_sparse={sb_e['theta_identified_sparse']} theta_id_dense={sb_e['theta_identified_dense']}"
          f" evidence_monotone={sb_e['evidence_monotone_in_dkappa']}")
    print(f"  VERDICT: {metrics['verdict']}")
    print(f"  metrics -> {path}")
    print("=" * 74)


# ----------------------------- figures -----------------------------
def _fig_field(figdir, prob, blocks, qts, sensor_P, side_q):
    gq = np.linspace(0, 1, side_q)
    GXq, GYq = np.meshgrid(gq, gq, indexing="ij")
    Pq = np.column_stack([GXq.ravel(), GYq.ravel()])
    nt = len(qts)
    fig, axes = plt.subplots(3, nt, figsize=(3.4 * nt, 9.4))
    for j, t in enumerate(qts):
        mean, std = predict_field(blocks, Pq, t)
        truth = prob.field_at_points(Pq, t)
        for i, (data, title, cmap) in enumerate([
                (truth, "truth", "inferno"),
                (mean, "posterior mean", "inferno"),
                (std, "posterior std", "viridis")]):
            im = axes[i, j].imshow(data.reshape(side_q, side_q).T, origin="lower",
                                   extent=[0, 1, 0, 1], aspect="auto", cmap=cmap)
            axes[i, j].scatter(sensor_P[:, 0], sensor_P[:, 1], s=9, c=OKABE_ITO["sky"],
                               edgecolors="k", linewidths=0.3)
            axes[i, j].set_title(f"{title} t={t}", fontsize=8)
            axes[i, j].set_xlabel("x")
            axes[i, j].set_ylabel("y")
            add_colorbar(fig, im, axes[i, j], r"$u$" if i < 2 else r"std$(u)$")
    label_panels(axes.ravel())
    fig.tight_layout()
    save_figure(fig, figdir, "F1_field_uncertainty.png")
    plt.close(fig)


def _fig_calibration(figdir, dk_grid, lls, dk_fine, ll_fine, dk_hat, dk_true, ci,
                     dk_grid_d=None, ll_dense=None, dk_hat_dense=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(dk_fine, ll_fine, "-", color=OKABE_ITO["blue"], lw=1.3, label="prequential log-likelihood")
    ax[0].plot(dk_grid, lls, "o", color=OKABE_ITO["blue"], ms=3, alpha=0.5)
    ax[0].axvline(dk_hat, color=OKABE_ITO["vermillion"], ls="--", label=fr"$\widehat{{\delta\kappa}}$={dk_hat:.4f}")
    ax[0].axvline(dk_true, color="k", ls=":", label=fr"$\delta\kappa_{{\mathrm{{true}}}}$={dk_true}")
    ax[0].axvspan(ci[0], ci[1], color=OKABE_ITO["vermillion"], alpha=0.15, label="95% CI")
    ax[0].set_xlabel(r"inclusion contrast $\delta\kappa$ ($\theta$)")
    ax[0].set_ylabel("one-step-ahead predictive log-likelihood")
    ax[0].set_title("sparse (16 sensors)")
    clean_axis(ax[0], grid=True)
    ax[0].legend()
    if ll_dense is not None:
        ax[1].plot(dk_grid_d, ll_dense, "o-", color=OKABE_ITO["green"], ms=3, label="prequential log-likelihood")
        ax[1].axvline(dk_hat_dense, color=OKABE_ITO["vermillion"], ls="--",
                      label=fr"$\widehat{{\delta\kappa}}$={dk_hat_dense:.4f}")
        ax[1].axvline(dk_true, color="k", ls=":", label=fr"$\delta\kappa_{{\mathrm{{true}}}}$={dk_true}")
        ax[1].set_xlabel(r"inclusion contrast $\delta\kappa$ ($\theta$)")
        ax[1].set_ylabel("one-step-ahead predictive log-likelihood")
        ax[1].set_title("dense (80 sensors x 12 times): identifiability probe")
        clean_axis(ax[1], grid=True)
        ax[1].legend()
    label_panels(ax)
    fig.tight_layout()
    save_figure(fig, figdir, "F2_dkappa_identification.png")
    plt.close(fig)


def _fig_kappa_map(figdir, prob, Kmap_hat, gq, inc_t, degraded, dk_hat):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    im0 = ax[0].imshow(prob.Kmap.T, origin="lower", extent=[0, 1, 0, 1],
                       aspect="auto", cmap="RdBu_r")
    ax[0].set_title(r"true diffusivity map $\kappa(x,y)$")
    ax[0].scatter([inc_t["xc"]], [inc_t["yc"]], marker="*", s=160, c=OKABE_ITO["green"],
                  edgecolors="k", label="inclusion (+)")
    ax[0].scatter([degraded[0]["xc"]], [degraded[0]["yc"]], marker="v", s=120,
                  c=OKABE_ITO["purple"], edgecolors="k", label="degraded (-)")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("y")
    ax[0].legend()
    add_colorbar(fig, im0, ax[0], r"$\kappa(x,y)$")
    im1 = ax[1].imshow(Kmap_hat.T, origin="lower", extent=[0, 1, 0, 1],
                       aspect="auto", cmap="RdBu_r")
    ax[1].set_title(fr"identified map ($\widehat{{\delta\kappa}}$={dk_hat:.4f})")
    ax[1].set_xlabel("x")
    ax[1].set_ylabel("y")
    add_colorbar(fig, im1, ax[1], r"$\kappa_\theta(x,y)$")
    label_panels(ax)
    fig.tight_layout()
    save_figure(fig, figdir, "F3_kappa_map.png")
    plt.close(fig)


def _fig_conditioning(figdir, conds):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.semilogy(np.arange(len(conds)), conds, "o-", ms=4, color=OKABE_ITO["blue"])
    ax.set_xlabel("block"); ax.set_ylabel(r"cond$(R_n)$")
    clean_axis(ax, grid=True)
    fig.tight_layout()
    save_figure(fig, figdir, "F4_conditioning.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
