"""Gaussian-process regression baseline for 1D-heat field reconstruction + UQ.

HANDOFF Phase 6 baseline. This is a physics-agnostic (or optionally
physics-informed-mean) GP over the (x, t) input space with a closed-form
posterior. It is implemented from scratch on top of numpy/scipy so it does
*not* require scikit-learn (sklearn may be present but is not imported here).

Design choices (kept honest / tuned fairly, not sandbagged):

  * Kernel: separable product kernel over space and time. Either a squared
    exponential (RBF) or a Matern-3/2 / Matern-5/2 in each coordinate. The
    space and time dimensions get independent lengthscales because the heat
    field varies on very different scales in x vs t.
  * Signal variance  sigma_f^2  is a free hyperparameter.
  * Observation noise  sigma_n  is a free hyperparameter (initialised at the
    known sensor noise but free to move, since model misfit acts like extra
    noise -- this is the fair thing to give a GP).
  * Hyperparameters are tuned by maximising the exact log marginal likelihood
    (type-II MLE) with multi-start L-BFGS-B in log-space.
  * Posterior mean / variance use the standard Cholesky-based GP equations.
    The predictive variance reported for UQ is the *latent* function variance
    (no observation-noise inflation) because the comparison evaluates the
    reconstructed field u(x,t), not a noisy sensor reading. This is the same
    quantity our method's credible band targets, so it is apples-to-apples.

Optional physics-informed mean:
  A truncated sine-series solution  u(x,t)=sum_k b_k sin(k pi x) exp(-kappa (k pi)^2 t)
  is fit to the (noisy) training data by ridge least-squares over the
  coefficients b_k, with kappa taken from a small 1-D grid search on the same
  marginal-fit residual. The GP then models the *residual* around this mean.
  This is the "physics-informed GP" variant; pass mean='zero' for the pure,
  fully physics-agnostic GP.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

_JITTER = 1e-10


# --------------------------------------------------------------------------- #
#  1-D stationary kernels (operate on a scalar coordinate)                      #
# --------------------------------------------------------------------------- #
def _pairwise_abs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a_i - b_j| matrix for 1-D coordinate vectors a, b."""
    return np.abs(a[:, None] - b[None, :])


def _kern1d(a: np.ndarray, b: np.ndarray, ell: float, kind: str) -> np.ndarray:
    r = _pairwise_abs(a, b) / max(ell, 1e-12)
    if kind == "rbf":
        return np.exp(-0.5 * r * r)
    if kind == "matern32":
        s = np.sqrt(3.0) * r
        return (1.0 + s) * np.exp(-s)
    if kind == "matern52":
        s = np.sqrt(5.0) * r
        return (1.0 + s + (5.0 / 3.0) * r * r) * np.exp(-s)
    raise ValueError(f"unknown kernel kind {kind!r}")


# --------------------------------------------------------------------------- #
#  physics-informed mean: truncated sine series fit                             #
# --------------------------------------------------------------------------- #
@dataclass
class _SineMean:
    coeffs: np.ndarray  # b_k, k=1..M
    kappa: float

    def __call__(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        t = np.asarray(t, float)
        out = np.zeros(np.broadcast(x, t).shape)
        for k, b in enumerate(self.coeffs, start=1):
            out = out + b * np.sin(k * np.pi * x) * np.exp(-self.kappa * (k * np.pi) ** 2 * t)
        return out


def _fit_sine_mean(x, t, y, M: int = 6, ridge: float = 1e-6,
                   kappa_grid=None) -> _SineMean:
    """Ridge least-squares fit of u=sum_k b_k sin(k pi x) exp(-kappa (k pi)^2 t).

    kappa is chosen on a small grid to minimise the residual; b_k are then the
    ridge-LS solution at that kappa. Purely a *prior mean* -- the GP carries UQ.
    """
    x = np.asarray(x, float)
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if kappa_grid is None:
        kappa_grid = np.linspace(0.005, 0.2, 40)
    best = None
    for kap in kappa_grid:
        cols = [np.sin(k * np.pi * x) * np.exp(-kap * (k * np.pi) ** 2 * t)
                for k in range(1, M + 1)]
        Phi = np.stack(cols, axis=1)
        A = Phi.T @ Phi + ridge * np.eye(M)
        b = np.linalg.solve(A, Phi.T @ y)
        resid = y - Phi @ b
        sse = float(resid @ resid)
        if best is None or sse < best[0]:
            best = (sse, b, kap)
    _, b, kap = best
    return _SineMean(coeffs=b, kappa=kap)


# --------------------------------------------------------------------------- #
#  the GP                                                                       #
# --------------------------------------------------------------------------- #
@dataclass
class GPField:
    """Closed-form GP for u(x,t) trained on flat sensor records.

    Parameters
    ----------
    kernel : {"rbf","matern32","matern52"}
    mean   : {"zero","sine"}  -- physics-informed prior mean if "sine".
    noise  : known sensor noise std (used as init for sigma_n).
    """
    kernel: str = "rbf"
    mean: str = "zero"
    noise: float = 0.01
    sine_M: int = 6
    sigma_f_floor: float = 0.3  # lower bound on sigma_f as a fraction of residual std

    # fitted state (populated by .fit)
    _Xx: np.ndarray = field(default=None, repr=False)
    _Xt: np.ndarray = field(default=None, repr=False)
    _alpha: np.ndarray = field(default=None, repr=False)
    _L: np.ndarray = field(default=None, repr=False)
    _theta: dict = field(default=None, repr=False)
    _mean_fn: Optional[_SineMean] = field(default=None, repr=False)
    _yres: np.ndarray = field(default=None, repr=False)
    nlml: float = field(default=np.nan)

    # ----- covariance assembly ----------------------------------------- #
    def _K(self, xa, ta, xb, tb, sigma_f, ell_x, ell_t) -> np.ndarray:
        Kx = _kern1d(xa, xb, ell_x, self.kernel)
        Kt = _kern1d(ta, tb, ell_t, self.kernel)
        return (sigma_f ** 2) * Kx * Kt

    # ----- exact negative log marginal likelihood ----------------------- #
    def _nlml(self, log_theta) -> float:
        sigma_f, ell_x, ell_t, sigma_n = np.exp(log_theta)
        x, t, y = self._Xx, self._Xt, self._yres
        n = y.size
        K = self._K(x, t, x, t, sigma_f, ell_x, ell_t)
        K[np.diag_indices_from(K)] += sigma_n ** 2 + _JITTER
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e25
        a = solve_triangular(L, y, lower=True)
        alpha = solve_triangular(L.T, a, lower=False)
        # -log p(y) = 0.5 y^T K^-1 y + sum log diag(L) + n/2 log 2pi
        nll = 0.5 * float(y @ alpha) + float(np.sum(np.log(np.diag(L)))) + 0.5 * n * np.log(2 * np.pi)
        return nll

    # ----- type-II MLE -------------------------------------------------- #
    def fit(self, x, t, y, n_restarts: int = 8, rng: Optional[np.random.Generator] = None):
        x = np.asarray(x, float).ravel()
        t = np.asarray(t, float).ravel()
        y = np.asarray(y, float).ravel()
        self._Xx, self._Xt = x, t

        if self.mean == "sine":
            self._mean_fn = _fit_sine_mean(x, t, y, M=self.sine_M)
            self._yres = y - self._mean_fn(x, t)
        elif self.mean == "zero":
            self._mean_fn = None
            self._yres = y - 0.0
        else:
            raise ValueError(f"unknown mean {self.mean!r}")

        if rng is None:
            rng = np.random.default_rng(0)

        # sensible data-driven scales for the multi-start
        res_std = max(np.std(self._yres), 1e-3)   # post-mean residual std
        sig_std = max(np.std(y), 1e-3)            # raw signal amplitude
        x_span = max(np.ptp(x), 1e-2)
        t_span = max(np.ptp(t), 1e-2)
        # init: signal std ~ residual std; ell_x ~ half x-span; ell_t ~ half t-span
        base = np.log(np.array([res_std, 0.4 * x_span, 0.4 * t_span, max(self.noise, 1e-4)]))
        # Fair floor on the signal std. With a physics-informed mean the type-II
        # MLE drives sigma_f -> 0 (the mean already fits the *training* data), which
        # yields a degenerate, wildly over-confident posterior on the dense query grid
        # where the mean's extrapolation error is real and far larger than its training
        # residual. We therefore bound sigma_f from below at a fraction of the *signal*
        # amplitude so the GP still carries honest latent uncertainty about the field.
        # This is the fair physics-informed-GP variant; the unbounded (degenerate)
        # behaviour is reported separately as the floor~0 ablation.
        sf_floor = max(self.sigma_f_floor * sig_std, 1e-3)
        bounds = [
            (np.log(sf_floor), np.log(10.0)),  # sigma_f
            (np.log(1e-2), np.log(5.0)),       # ell_x
            (np.log(1e-3), np.log(5.0)),       # ell_t
            (np.log(1e-4), np.log(1.0)),       # sigma_n
        ]

        best = None
        starts = [base] + [
            base + rng.normal(0.0, 0.7, size=4) for _ in range(n_restarts - 1)
        ]
        for s0 in starts:
            s0 = np.clip(s0, [b[0] for b in bounds], [b[1] for b in bounds])
            try:
                res = minimize(self._nlml, s0, method="L-BFGS-B", bounds=bounds)
            except Exception:
                continue
            if not np.isfinite(res.fun):
                continue
            if best is None or res.fun < best.fun:
                best = res
        if best is None:
            raise RuntimeError("GP hyperparameter optimisation failed for all restarts")

        sigma_f, ell_x, ell_t, sigma_n = np.exp(best.x)
        self._theta = dict(sigma_f=float(sigma_f), ell_x=float(ell_x),
                           ell_t=float(ell_t), sigma_n=float(sigma_n))
        self.nlml = float(best.fun)

        # cache the Cholesky factorisation for prediction
        K = self._K(x, t, x, t, sigma_f, ell_x, ell_t)
        K[np.diag_indices_from(K)] += sigma_n ** 2 + _JITTER
        self._L = np.linalg.cholesky(K)
        a = solve_triangular(self._L, self._yres, lower=True)
        self._alpha = solve_triangular(self._L.T, a, lower=False)
        return self

    # ----- closed-form posterior --------------------------------------- #
    def predict(self, xq, tq, return_std: bool = True):
        """Posterior mean and (latent) std of u at query points (xq, tq)."""
        xq = np.asarray(xq, float).ravel()
        tq = np.asarray(tq, float).ravel()
        th = self._theta
        Ks = self._K(xq, tq, self._Xx, self._Xt,
                     th["sigma_f"], th["ell_x"], th["ell_t"])     # (q, n)
        mean = Ks @ self._alpha
        if self._mean_fn is not None:
            mean = mean + self._mean_fn(xq, tq)
        if not return_std:
            return mean
        # latent variance: k** - ks^T K^-1 ks
        v = solve_triangular(self._L, Ks.T, lower=True)            # (n, q)
        kss = th["sigma_f"] ** 2  # diag of self-kernel (Kx=Kt=1 on diagonal)
        var = kss - np.sum(v * v, axis=0)
        var = np.maximum(var, 1e-12)
        return mean, np.sqrt(var)

    # convenience for the experiment ------------------------------------ #
    @property
    def theta(self) -> dict:
        return dict(self._theta) if self._theta else {}


def fit_gp_from_sample(sample: dict, kernel: str = "rbf", mean: str = "zero",
                       noise: Optional[float] = None, n_restarts: int = 8,
                       seed: int = 0) -> GPField:
    """Convenience: build + fit a GPField from a Heat1DProblem.sample() record."""
    noise = float(sample["ssigma"][0]) if noise is None else float(noise)
    gp = GPField(kernel=kernel, mean=mean, noise=noise)
    gp.fit(sample["sx"], sample["st"], sample["sy"],
           n_restarts=n_restarts, rng=np.random.default_rng(seed))
    return gp
