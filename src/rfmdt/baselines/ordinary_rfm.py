"""Ordinary Random-Feature Method (RFM) baseline — deterministic collocation solver.

This is an *honest* non-Bayesian baseline for the 1D heat reconstruction problem
of experiment E1 (HANDOFF Phase 6). It is the "plain" random-feature collocation
solver that the literature calls the Random Feature Method (Chen, Chi, E, Yang 2022):
a single **global** least-squares fit of generic random features over the whole
space-time slab, with **no** recursive Bayesian filter, **no** block propagation,
and **no** calibrated uncertainty layer.

    d_t u = kappa d_xx u ,  x in [0,1], t in [0,T],
    u(0,t) = u(1,t) = 0 ,   u(x,0) = u0(x) given,
    plus sparse noisy sensor readings  u(sx_i, st_i) ~= sy_i.

Field model (frozen random tanh features, drawn once):
    u(x,t) = sum_j c_j * phi_j(x,t),   phi_j(x,t) = tanh(w_j x + v_j t + b_j).

Because these features do NOT individually satisfy the PDE/BCs, the assembled
least-squares system carries four kinds of rows:

  * PDE-residual collocation   L[u] = d_t u - kappa d_xx u = 0   (interior slab)
  * Boundary-condition rows    u(0,t) = 0 ,  u(1,t) = 0
  * Initial-condition rows     u(x,0) = u0(x)
  * Sensor data rows           u(sx_i, st_i) = sy_i

All rows are weighted so the PDE block does not numerically dominate the data
rows (HANDOFF §2.1). We then solve one Tikhonov-regularised normal-equations /
lstsq problem for the weight vector c. kappa is either fixed at the calibrated
value or estimated by a cheap 1-D scan that minimises the **sensor data misfit**
of the refit field (a deterministic, non-Bayesian point estimate).

There is no calibrated posterior here. We expose an *optional* residual-based
homoscedastic variance (the sensor-fit RMS) purely so a rough, **uncalibrated**
coverage/NLPD can be reported for context; it is not a probabilistic guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from ..features.generic import RandomTanhFeatures


@dataclass
class OrdinaryRFMConfig:
    M: int = 200                  # number of random features (global expressivity)
    x_scale: float = 6.0          # spatial frequency spread of random weights
    t_scale: float = 3.0          # temporal frequency spread of random weights
    n_coll_x: int = 60            # interior PDE collocation nodes in x
    n_coll_t: int = 40            # PDE collocation nodes in t (over [0,T])
    n_bc_t: int = 40              # boundary-condition nodes in t (each wall)
    n_ic_x: int = 60             # initial-condition nodes in x
    lam: float = 1e-8             # Tikhonov ridge on feature weights
    w_pde: float = 1.0            # base weight for PDE-residual rows (pre operator-scale)
    w_bc: float = 1.0             # weight for BC rows
    w_ic: float = 1.0             # weight for IC rows
    w_data: float = 1.0           # weight for sensor rows (relative to per-noise weighting)
    seed: int = 0


@dataclass
class OrdinaryRFMFit:
    """Result of a single ordinary-RFM fit (frozen features + solved weights)."""
    feats: RandomTanhFeatures
    c: np.ndarray                 # solved feature weights, shape (M,)
    kappa: float
    sensor_rmse: float            # RMS sensor-fit residual (data misfit)
    pde_residual_rms: float       # RMS PDE-residual over collocation points
    cond: float                   # condition number of the (weighted) design
    resid_std: float              # homoscedastic residual std for *uncalibrated* UQ
    cfg: OrdinaryRFMConfig = field(repr=False, default=None)

    def predict(self, x, t) -> np.ndarray:
        """Field mean at query (x, t). Single global model -> no block routing."""
        Phi = self.feats.phi(x, t)
        return Phi @ self.c

    def predict_with_std(self, x, t) -> Tuple[np.ndarray, np.ndarray]:
        """Mean + a flat (uncalibrated) residual-based std. NOT a calibrated posterior."""
        mean = self.predict(x, t)
        std = np.full_like(mean, self.resid_std)
        return mean, std


class OrdinaryRFM:
    """Deterministic global random-feature collocation solver for 1D heat.

    Parameters
    ----------
    prob : object exposing `.field(x,t)` and `.T` (e.g. rfmdt.pdes.Heat1DProblem).
           Only used for the *known* initial condition u0(x)=field(x,0) and T.
    cfg  : OrdinaryRFMConfig
    """

    def __init__(self, prob, cfg: OrdinaryRFMConfig):
        self.prob = prob
        self.cfg = cfg
        self.T = float(prob.T)
        # frozen random feature bank (drawn once, reused for every kappa/refit)
        self.feats = RandomTanhFeatures(
            M=cfg.M, x_scale=cfg.x_scale, t_scale=cfg.t_scale, seed=cfg.seed)
        self._build_collocation()

    # ------------------------------------------------------------------ setup
    def _build_collocation(self):
        c = self.cfg
        # interior PDE collocation (tensor grid, interior in x; t in (0, T])
        xs = np.linspace(0.0, 1.0, c.n_coll_x + 2)[1:-1]
        ts = np.linspace(0.0, self.T, c.n_coll_t + 1)[1:]
        XX, TT = np.meshgrid(xs, ts, indexing="ij")
        self.xc = XX.ravel()
        self.tc = TT.ravel()
        # BC nodes on each wall over time
        tb = np.linspace(0.0, self.T, c.n_bc_t + 1)[1:]
        self.x_bc = np.concatenate([np.zeros_like(tb), np.ones_like(tb)])
        self.t_bc = np.concatenate([tb, tb])
        # IC nodes at t=0 over interior x
        self.x_ic = np.linspace(0.0, 1.0, c.n_ic_x + 2)[1:-1]
        self.t_ic = np.zeros_like(self.x_ic)
        self.u_ic = np.asarray(self.prob.field(self.x_ic, self.t_ic), float)

    # ---------------------------------------------------------------- assembly
    def _assemble(self, kappa: float, sx, st, sy, ss):
        """Build the weighted (A, b) least-squares system for a given kappa."""
        c = self.cfg
        feats = self.feats
        rows_A = []
        rows_b = []

        # --- PDE-residual rows: L[phi] c = 0, operator-scale compensated ---
        L = feats.heat_residual(self.xc, self.tc, kappa)          # (Nc, M)
        op_scale = feats.operator_scale(self.xc, self.tc, kappa)  # (M,)
        # row weight: spread total PDE weight across the collocation count so it
        # is comparable to the (far fewer) sensor rows
        n_pde = L.shape[0]
        wpde = c.w_pde / np.sqrt(max(n_pde, 1))
        # divide columns by operator scale so no single feature's operator blows up
        L = L / op_scale[None, :]
        rows_A.append(wpde * L)
        rows_b.append(np.zeros(n_pde))

        # --- BC rows: phi(0,t) c = 0 and phi(1,t) c = 0 ---
        Phi_bc = feats.phi(self.x_bc, self.t_bc) / op_scale[None, :]
        n_bc = Phi_bc.shape[0]
        wbc = c.w_bc / np.sqrt(max(n_bc, 1))
        rows_A.append(wbc * Phi_bc)
        rows_b.append(np.zeros(n_bc))

        # --- IC rows: phi(x,0) c = u0(x) ---
        Phi_ic = feats.phi(self.x_ic, self.t_ic) / op_scale[None, :]
        n_ic = Phi_ic.shape[0]
        wic = c.w_ic / np.sqrt(max(n_ic, 1))
        rows_A.append(wic * Phi_ic)
        rows_b.append(wic * self.u_ic)

        # --- sensor data rows: phi(sx,st) c = sy, weighted by 1/noise ---
        if sx is not None and np.size(sx) > 0:
            Phi_d = feats.phi(sx, st) / op_scale[None, :]
            n_d = Phi_d.shape[0]
            # inverse-noise weighting (like a WLS data block), then global w_data
            inv_sigma = 1.0 / np.maximum(np.asarray(ss, float), 1e-12)
            wd = c.w_data / np.sqrt(max(n_d, 1))
            rows_A.append((wd * inv_sigma)[:, None] * Phi_d)
            rows_b.append((wd * inv_sigma) * np.asarray(sy, float))

        A = np.vstack(rows_A)
        b = np.concatenate(rows_b)
        return A, b, op_scale

    def fit_kappa(self, kappa: float, sx, st, sy, ss) -> OrdinaryRFMFit:
        """Fit the field weights for a *fixed* kappa via regularised least squares."""
        A, b, op_scale = self._assemble(kappa, sx, st, sy, ss)
        # Tikhonov-regularised normal equations:  (A^T A + lam I) c = A^T b
        M = A.shape[1]
        AtA = A.T @ A
        Atb = A.T @ b
        reg = self.cfg.lam * np.trace(AtA) / max(M, 1)   # scale ridge to design size
        c_scaled = np.linalg.solve(AtA + reg * np.eye(M), Atb)
        # undo the operator-scale column normalisation: phi was divided by op_scale,
        # so the weights acting on the *raw* features are c_scaled / op_scale
        c = c_scaled / op_scale

        # diagnostics
        cond = float(np.linalg.cond(AtA + reg * np.eye(M)))
        if sx is not None and np.size(sx) > 0:
            pred = self.feats.phi(sx, st) @ c
            res = pred - np.asarray(sy, float)
            sensor_rmse = float(np.sqrt(np.mean(res ** 2)))
            # uncalibrated residual std: max of sensor-fit RMS and assumed noise floor
            resid_std = float(max(sensor_rmse, np.mean(np.asarray(ss, float))))
        else:
            sensor_rmse = float("nan")
            resid_std = float(np.mean(np.asarray(ss, float))) if ss is not None else 0.01
        pde_res = self.feats.heat_residual(self.xc, self.tc, kappa) @ c
        pde_rms = float(np.sqrt(np.mean(pde_res ** 2)))

        return OrdinaryRFMFit(
            feats=self.feats, c=c, kappa=float(kappa), sensor_rmse=sensor_rmse,
            pde_residual_rms=pde_rms, cond=cond, resid_std=resid_std, cfg=self.cfg)

    def estimate_kappa(self, sx, st, sy, ss,
                       bounds: Tuple[float, float] = (0.005, 0.2),
                       n_grid: int = 41) -> Tuple[float, np.ndarray, np.ndarray]:
        """1-D scan: pick kappa minimising the refit **sensor data misfit**.

        This is the deterministic, non-Bayesian analogue of the engine's
        prequential calibration: for each candidate kappa we refit the field and
        score how well it reproduces the (held-in) sensor readings. Returns
        (kappa_hat, grid_kappa, grid_misfit).
        """
        grid = np.linspace(bounds[0], bounds[1], int(n_grid))
        misfit = np.empty_like(grid)
        for i, k in enumerate(grid):
            fit = self.fit_kappa(float(k), sx, st, sy, ss)
            misfit[i] = fit.sensor_rmse
        i_best = int(np.argmin(misfit))
        return float(grid[i_best]), grid, misfit


def build_ordinary_rfm(prob, cfg: Optional[OrdinaryRFMConfig] = None) -> OrdinaryRFM:
    """Convenience constructor."""
    return OrdinaryRFM(prob, cfg or OrdinaryRFMConfig())
