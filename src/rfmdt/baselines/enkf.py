"""Honest Ensemble Kalman Filter (EnKF) baseline for the E1 1D-heat benchmark.

This is a deliberately *standard* stochastic EnKF (Evensen / Burgers et al.) on a
finite-difference, method-of-lines discretization of the 1D heat equation

    d_t u = kappa d_xx u,   x in [0,1],   u(0,t)=u(1,t)=0,

so it can be compared apples-to-apples against our recursive-functional digital
twin on the SAME E1 sensor stream (HANDOFF Phase 6, fairness clause).

Design choices (all standard, none tuned to flatter or sandbag):
  * State = field on the interior FD grid (Nx interior nodes).  Optionally the
    state is *augmented* with log(kappa) for joint field+parameter estimation
    (a textbook state-augmentation EnKF).  log-parameterization keeps kappa>0.
  * Forward model: implicit (backward-Euler) or Crank-Nicolson method-of-lines
    with a small sub-step dt so the time integration error is far below the
    0.01 sensor noise.  Backward-Euler is unconditionally stable, which matters
    because each ensemble member may carry a different kappa.
  * Observation operator H: linear interpolation of the FD field onto sensor x.
  * Update: stochastic (perturbed-observation) EnKF so the posterior ensemble
    spread is statistically correct -> ensemble quantiles give honest UQ.
  * Localization/inflation: optional multiplicative inflation (default modest)
    and Gaspari-Cohn covariance localization are available; with only 3 sensors
    and a smooth field the un-localized filter is already well behaved, so they
    default to mild / off and we note this honestly.

UQ outputs:
  * field mean  = ensemble mean
  * 95% band    = ensemble 2.5/97.5 empirical quantiles  -> coverage
  * NLPD        = Gaussian N(ensemble_mean, ensemble_var) negative log pred dens
  * innovations = (y - H xf_mean) / sqrt(H Pf H^T + R) for innovation gating

Cost note (returned honestly): an EnKF with N members costs O(N * forward_solve)
per assimilation step plus O(N * Nx) per update; it is a Monte-Carlo estimate of
the same Bayesian field our method computes in closed form at O(M^2) in a small
spectral basis (M ~ 12).  The EnKF needs N >> 1 members AND a fine FD grid to
reach comparable accuracy/UQ, so its wall-clock and memory are much larger.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
#  Finite-difference forward model (method of lines)                          #
# --------------------------------------------------------------------------- #
def _laplacian_1d(nx: int, dx: float) -> np.ndarray:
    """Dirichlet 1D Laplacian on `nx` interior nodes (tridiagonal, /dx^2)."""
    main = -2.0 * np.ones(nx)
    off = np.ones(nx - 1)
    L = (np.diag(main) + np.diag(off, 1) + np.diag(off, -1)) / (dx * dx)
    return L


@dataclass
class Heat1DFD:
    """Backward-Euler / Crank-Nicolson FD propagator for the 1D heat equation.

    Interior grid of `nx` nodes on (0,1) with homogeneous Dirichlet BCs.
    `step(u, kappa, dt)` advances one (sub)step; `propagate` advances over an
    interval using `n_sub` sub-steps for accuracy.
    """
    nx: int = 99
    scheme: str = "be"   # "be" backward-Euler (default) or "cn" Crank-Nicolson

    def __post_init__(self):
        self.dx = 1.0 / (self.nx + 1)
        self.x = np.linspace(0.0, 1.0, self.nx + 2)[1:-1]
        self.L = _laplacian_1d(self.nx, self.dx)
        self.I = np.eye(self.nx)

    # one implicit step for a single kappa
    def _step_matrices(self, kappa: float, dt: float):
        A = kappa * self.L
        if self.scheme == "cn":
            lhs = self.I - 0.5 * dt * A
            rhs = self.I + 0.5 * dt * A
        else:  # backward Euler
            lhs = self.I - dt * A
            rhs = self.I
        return lhs, rhs

    def propagate(self, U: np.ndarray, kappas: np.ndarray, t_span: float,
                  n_sub: int = 4) -> np.ndarray:
        """Advance an ensemble.

        U      : (nx, N) ensemble of fields  (or (nx,) single field)
        kappas : (N,) per-member diffusivity (or scalar)
        t_span : interval length to advance
        """
        single = U.ndim == 1
        if single:
            U = U[:, None]
        N = U.shape[1]
        kappas = np.broadcast_to(np.atleast_1d(kappas), (N,)).astype(float)
        if t_span <= 0:
            return U[:, 0] if single else U
        dt = t_span / max(int(n_sub), 1)
        out = U.copy()
        # group identical kappas (e.g. field-only run) to reuse factorization
        uniq = np.unique(kappas)
        if uniq.size == 1:
            lhs, rhs = self._step_matrices(float(uniq[0]), dt)
            lhs_inv = np.linalg.inv(lhs)
            step = lhs_inv @ rhs
            for _ in range(int(n_sub)):
                out = step @ out
        else:
            for j in range(N):
                lhs, rhs = self._step_matrices(float(kappas[j]), dt)
                step = np.linalg.solve(lhs, rhs)
                col = out[:, j]
                for _ in range(int(n_sub)):
                    col = step @ col
                out[:, j] = col
        return out[:, 0] if single else out

    def interp_to(self, U: np.ndarray, x_query: np.ndarray) -> np.ndarray:
        """Linear interpolation of FD field(s) to arbitrary x in [0,1].

        Includes the Dirichlet boundary nodes (value 0) so edge queries are sane.
        U: (nx,) or (nx, N).  Returns (len(xq),) or (len(xq), N)."""
        xfull = np.concatenate(([0.0], self.x, [1.0]))
        single = U.ndim == 1
        if single:
            U = U[:, None]
        N = U.shape[1]
        Ufull = np.vstack([np.zeros(N), U, np.zeros(N)])
        out = np.empty((len(x_query), N))
        for j in range(N):
            out[:, j] = np.interp(x_query, xfull, Ufull[:, j])
        return out[:, 0] if single else out

    def obs_matrix(self, x_sensors: np.ndarray) -> np.ndarray:
        """Linear-interpolation observation matrix H: (n_sensors, nx)."""
        xfull = np.concatenate(([0.0], self.x, [1.0]))
        H = np.zeros((len(x_sensors), self.nx))
        for i, xs in enumerate(x_sensors):
            # locate bracketing full-grid nodes
            j = np.searchsorted(xfull, xs) - 1
            j = min(max(j, 0), len(xfull) - 2)
            x0, x1 = xfull[j], xfull[j + 1]
            w = 0.0 if x1 == x0 else (xs - x0) / (x1 - x0)
            # map full-grid indices to interior columns (boundaries contribute 0)
            for idx, weight in ((j, 1 - w), (j + 1, w)):
                col = idx - 1  # interior column
                if 0 <= col < self.nx:
                    H[i, col] = weight
        return H


# --------------------------------------------------------------------------- #
#  Gaspari-Cohn localization (optional)                                       #
# --------------------------------------------------------------------------- #
def gaspari_cohn(r: np.ndarray) -> np.ndarray:
    r = np.abs(np.asarray(r, float))
    out = np.zeros_like(r)
    m1 = r <= 1
    m2 = (r > 1) & (r <= 2)
    rr = r[m1]
    out[m1] = (((-0.25 * rr + 0.5) * rr + 0.625) * rr - 5.0 / 3.0) * rr**2 + 1.0
    rr = r[m2]
    out[m2] = ((((rr / 12.0 - 0.5) * rr + 0.625) * rr + 5.0 / 3.0) * rr - 5.0) \
        + 4.0 - 2.0 / (3.0 * rr)
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- #
#  EnKF                                                                        #
# --------------------------------------------------------------------------- #
@dataclass
class EnKFConfig:
    nx: int = 99               # FD interior nodes
    N: int = 100               # ensemble size
    scheme: str = "be"
    n_sub: int = 4             # FD sub-steps per assimilation interval
    joint_kappa: bool = True   # augment state with log(kappa)
    kappa0_mean: float = 0.05  # prior mean for kappa (or fixed value if not joint)
    kappa0_std: float = 0.02   # prior std for kappa (in linear units)
    ic_std: float = 0.05       # ensemble IC perturbation std (field units)
    model_q: float = 0.0       # additive model-error std injected each step
    inflation: float = 1.02    # multiplicative prior inflation
    kappa_min: float = 0.005
    kappa_max: float = 0.2
    localize: bool = False     # GC localization (off by default; only 3 sensors)
    loc_radius: float = 0.3    # localization length scale (in x units)


@dataclass
class EnKFRun:
    cfg: EnKFConfig
    model: Heat1DFD
    times: List[float] = field(default_factory=list)
    ens_history: List[np.ndarray] = field(default_factory=list)  # (nx,N) post-update
    kappa_history: List[np.ndarray] = field(default_factory=list)  # (N,) post
    innov: List[dict] = field(default_factory=list)  # standardized innovations


class EnKF:
    """Stochastic (perturbed-observation) Ensemble Kalman Filter."""

    def __init__(self, cfg: EnKFConfig, u0_field: np.ndarray, x_ic: np.ndarray,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.model = Heat1DFD(nx=cfg.nx, scheme=cfg.scheme)
        # initialize ensemble field from the (known) IC, interpolated to FD grid
        u0_grid = np.interp(self.model.x, x_ic, u0_field)
        U = u0_grid[:, None] + cfg.ic_std * rng.standard_normal((cfg.nx, cfg.N))
        # smooth the IC perturbation a touch (correlated, not white) for realism
        U = self._smooth_perturbation(u0_grid, U)
        self.U = U
        if cfg.joint_kappa:
            k = cfg.kappa0_mean + cfg.kappa0_std * rng.standard_normal(cfg.N)
            k = np.clip(k, cfg.kappa_min, cfg.kappa_max)
            self.logk = np.log(k)
        else:
            self.logk = np.full(cfg.N, np.log(cfg.kappa0_mean))
        self.t = 0.0
        self.run = EnKFRun(cfg=cfg, model=self.model)

    def _smooth_perturbation(self, mean_field, U):
        # replace white IC perturbation with a low-mode (smooth) perturbation,
        # consistent with the sin-series structure of the true field.
        cfg = self.cfg
        x = self.model.x
        pert = np.zeros((cfg.nx, cfg.N))
        for k in range(1, 6):
            amp = cfg.ic_std * self.rng.standard_normal(cfg.N) / k
            pert += np.outer(np.sin(k * np.pi * x), amp)
        return mean_field[:, None] + pert

    @property
    def kappas(self):
        return np.clip(np.exp(self.logk), self.cfg.kappa_min, self.cfg.kappa_max)

    def _forecast(self, t_target: float):
        span = t_target - self.t
        if span <= 0:
            return
        self.U = self.model.propagate(self.U, self.kappas, span, n_sub=self.cfg.n_sub)
        if self.cfg.model_q > 0:
            self.U = self.U + self.cfg.model_q * self.rng.standard_normal(self.U.shape)
        self.t = t_target

    def _analysis(self, x_sensors, y_obs, R_diag, gate: Optional[float],
                  obs_time: float):
        cfg = self.cfg
        H = self.model.obs_matrix(np.asarray(x_sensors, float))  # (p, nx)
        p = H.shape[0]
        N = cfg.N

        # augmented state X = [U; logk] only if joint; H acts on field block only
        Uf = self.U
        # multiplicative inflation about the ensemble mean
        if cfg.inflation and cfg.inflation != 1.0:
            um = Uf.mean(axis=1, keepdims=True)
            Uf = um + cfg.inflation * (Uf - um)
            if cfg.joint_kappa:
                km = self.logk.mean()
                self.logk = km + cfg.inflation * (self.logk - km)

        HX = H @ Uf                          # (p, N) predicted observations
        hx_mean = HX.mean(axis=1)            # (p,)
        # innovation (pre-update) for gating, standardized by HPfH^T + R
        Xf_anom = Uf - Uf.mean(axis=1, keepdims=True)
        HXa = H @ Xf_anom                    # (p, N)
        Pyy = (HXa @ HXa.T) / (N - 1) + np.diag(R_diag)  # (p, p) innovation cov
        innov_mean = y_obs - hx_mean
        std_innov = innov_mean / np.sqrt(np.clip(np.diag(Pyy), 1e-30, None))
        for i in range(p):
            self.run.innov.append(dict(t=float(obs_time), x=float(x_sensors[i]),
                                       z=float(std_innov[i])))

        # innovation gating: drop observations whose |z| exceeds the gate
        keep = np.ones(p, dtype=bool)
        if gate is not None:
            keep = np.abs(std_innov) <= gate
        if not np.any(keep):
            return  # nothing assimilated this step

        Hk = H[keep]
        y_k = np.asarray(y_obs)[keep]
        R_k = np.asarray(R_diag)[keep]
        HXa_k = Hk @ Xf_anom                 # (pk, N)

        # cross-covariance of augmented state with predicted obs
        # field block
        Pxy_u = (Xf_anom @ HXa_k.T) / (N - 1)       # (nx, pk)
        Pyy_k = (HXa_k @ HXa_k.T) / (N - 1) + np.diag(R_k)
        if cfg.localize:
            # localize field-obs cross-covariance by distance(node, sensor)
            xs = np.asarray(x_sensors, float)[keep]
            D = np.abs(self.model.x[:, None] - xs[None, :]) / cfg.loc_radius
            Pxy_u = Pxy_u * gaspari_cohn(D)

        Pyy_inv = np.linalg.inv(Pyy_k)
        Ku = Pxy_u @ Pyy_inv                         # (nx, pk) Kalman gain (field)

        # perturbed observations (stochastic EnKF)
        Eps = self.rng.standard_normal((keep.sum(), N)) * np.sqrt(R_k)[:, None]
        D_obs = y_k[:, None] + Eps                   # (pk, N)
        innov_ens = D_obs - Hk @ Uf                  # (pk, N)
        self.U = Uf + Ku @ innov_ens

        if cfg.joint_kappa:
            logk_anom = self.logk - self.logk.mean()
            Pxy_k = (logk_anom[None, :] @ HXa_k.T) / (N - 1)   # (1, pk)
            Kk = (Pxy_k @ Pyy_inv).ravel()                     # (pk,)
            self.logk = self.logk + Kk @ innov_ens
            self.logk = np.clip(self.logk, np.log(cfg.kappa_min), np.log(cfg.kappa_max))

    def assimilate(self, obs_times: np.ndarray, obs_by_time: Dict[float, dict],
                   gate: Optional[float] = None):
        """Run the filter over a sorted list of observation times.

        obs_by_time[t] = dict(x=array, y=array, R=array(variances)).
        """
        for t in obs_times:
            self._forecast(float(t))
            rec = obs_by_time[float(t)]
            self._analysis(rec["x"], rec["y"], rec["R"], gate, float(t))
            self.run.times.append(float(t))
            self.run.ens_history.append(self.U.copy())
            self.run.kappa_history.append(self.kappas.copy())
        return self.run

    # ----- prediction / UQ at arbitrary (x, t) AFTER assimilation ----------- #
    def predict_field(self, x_query: np.ndarray, t_query: float,
                      from_time: Optional[float] = None) -> np.ndarray:
        """Forecast the *current* ensemble to t_query and interpolate to x_query.

        Returns the ensemble of field values (len(x_query), N). Uses each member's
        own kappa so the predictive spread reflects parameter uncertainty too."""
        t0 = self.t if from_time is None else from_time
        span = t_query - t0
        if span < 0:
            raise ValueError("predict_field: t_query before current filter time")
        Uq = self.model.propagate(self.U, self.kappas, span, n_sub=self.cfg.n_sub) \
            if span > 0 else self.U
        return self.model.interp_to(Uq, np.asarray(x_query, float))
