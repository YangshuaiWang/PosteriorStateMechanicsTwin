"""Closed-form Gaussian posterior via QR — the function-space square-root
information filter (HANDOFF §2.1).

We assemble a weighted least-squares system from whitened rows (initial condition,
sensor observations, Tikhonov / Gaussian prior; PDE-residual rows only for
non-exact features). After whitening, the reduced QR factorisation A = Q R gives

    mu    = R^{-1} Q^T b          (posterior mean of the feature weights c)
    Sigma = (R^T R)^{-1}          (posterior covariance)

R is the upper-triangular square root of the information matrix A^T A; carrying R
(rather than forming normal equations A^T A) is what makes this a *square-root*
information filter and is numerically far better conditioned.

Prediction at query rows Phi (shape (Nq, M)):
    field mean  = Phi @ mu
    field var   = diag(Phi Sigma Phi^T)      (+ obs noise^2 for a predicted datum)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np
from scipy.linalg import solve_triangular


@dataclass
class GaussianPosterior:
    mu: np.ndarray          # (M,)
    Sigma: np.ndarray       # (M, M)
    R: np.ndarray | None = None   # (M, M) upper-triangular information square root

    @property
    def M(self) -> int:
        return self.mu.shape[0]

    def predict(self, Phi: np.ndarray, obs_noise: float | np.ndarray | None = None):
        """Return (mean, var) at query feature rows Phi (Nq, M).

        var is the diagonal of Phi Sigma Phi^T (predictive variance of the field).
        If obs_noise is given, it is added in quadrature (predictive variance of a datum).
        """
        Phi = np.atleast_2d(Phi)
        mean = Phi @ self.mu
        # diag(Phi Sigma Phi^T) without forming the full product
        var = np.einsum("ij,jk,ik->i", Phi, self.Sigma, Phi)
        var = np.maximum(var, 0.0)
        if obs_noise is not None:
            var = var + np.asarray(obs_noise) ** 2
        return mean, var

    def predict_cov(self, Phi: np.ndarray) -> np.ndarray:
        """Full predictive covariance Phi Sigma Phi^T (Nq, Nq)."""
        Phi = np.atleast_2d(Phi)
        return Phi @ self.Sigma @ Phi.T

    def condition_number(self) -> float:
        """Condition number of the whitened design (= cond of R, the info square root)."""
        if self.R is None:
            return float(np.linalg.cond(self.Sigma))
        return float(np.linalg.cond(self.R))


class WLSAssembler:
    """Accumulate whitened weighted-least-squares rows, then solve by QR."""

    def __init__(self, M: int):
        self.M = M
        self._A: List[np.ndarray] = []
        self._b: List[np.ndarray] = []
        self._tags: List[str] = []

    def add(self, A: np.ndarray, b, sigma, tag: str = "") -> "WLSAssembler":
        """Add rows  A c = b  with per-row noise std `sigma` (scalar or (n,)).
        Rows are whitened by 1/sigma so the stacked system is unit-variance.
        """
        A = np.atleast_2d(np.asarray(A, float))
        b = np.atleast_1d(np.asarray(b, float))
        if A.shape[0] != b.shape[0]:
            raise ValueError(f"row count mismatch: A {A.shape} vs b {b.shape}")
        if A.shape[1] != self.M:
            raise ValueError(f"feature-dim mismatch: A has {A.shape[1]} cols, M={self.M}")
        sigma = np.broadcast_to(np.asarray(sigma, float), b.shape)
        if np.any(sigma <= 0):
            raise ValueError("sigma must be positive")
        w = 1.0 / sigma
        self._A.append(A * w[:, None])
        self._b.append(b * w)
        self._tags.append(tag)
        return self

    def add_tikhonov(self, lam: float, mu0: np.ndarray | None = None) -> "WLSAssembler":
        """Tikhonov / zero-mean Gaussian prior  c ~ N(mu0, lam^{-1} I)."""
        s = np.sqrt(lam)
        A = s * np.eye(self.M)
        b = np.zeros(self.M) if mu0 is None else s * np.asarray(mu0, float)
        self._A.append(A)
        self._b.append(b)
        self._tags.append("tikhonov")
        return self

    def add_prior_sqrt(self, R0: np.ndarray, mu0: np.ndarray) -> "WLSAssembler":
        """General Gaussian prior with information square root R0 (precision = R0^T R0):
        adds the whitened rows  R0 c = R0 mu0. Used for block propagation."""
        R0 = np.atleast_2d(np.asarray(R0, float))
        mu0 = np.asarray(mu0, float)
        self._A.append(R0)
        self._b.append(R0 @ mu0)
        self._tags.append("prior_sqrt")
        return self

    def stacked(self):
        A = np.vstack(self._A)
        b = np.concatenate(self._b)
        return A, b

    def solve(self) -> GaussianPosterior:
        A, b = self.stacked()
        return solve_qr(A, b)


def solve_qr(A: np.ndarray, b: np.ndarray) -> GaussianPosterior:
    """Solve the (already whitened) LS system A c = b in the closed-form Bayesian sense.

    Returns posterior mean mu = R^{-1} Q^T b and covariance Sigma = (R^T R)^{-1},
    carrying the upper-triangular information square root R.
    """
    A = np.atleast_2d(np.asarray(A, float))
    b = np.atleast_1d(np.asarray(b, float))
    M = A.shape[1]
    Q, R = np.linalg.qr(A, mode="reduced")     # A (M_rows, M) -> Q (M_rows, M), R (M, M)
    # Fix sign convention so diag(R) > 0 (unique R-T R = A-T A square root).
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    R = signs[:, None] * R
    Q = Q * signs[None, :]
    qtb = Q.T @ b
    mu = solve_triangular(R, qtb, lower=False)
    Rinv = solve_triangular(R, np.eye(M), lower=False)
    Sigma = Rinv @ Rinv.T
    Sigma = 0.5 * (Sigma + Sigma.T)            # symmetrise against round-off
    return GaussianPosterior(mu=mu, Sigma=Sigma, R=R)
