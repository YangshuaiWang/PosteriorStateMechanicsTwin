"""Generic (non-PDE-exact) space-time random features with PDE-residual support.

Used for (a) the H1 conditioning comparison vs. PDE-exact features, and (b) the
ordinary-RFM baseline, and (c) PDEs where no closed-form eigenbasis is available.

Feature:  phi_j(x,t) = tanh(w_j*x + v_j*t + b_j)
Random parameters (w_j, v_j, b_j) drawn once and frozen. Because these do NOT
satisfy the PDE, assembly must include PDE-residual collocation rows. We expose the
spatial/temporal derivatives needed to form the heat residual  L[u] = d_t u - kappa d_xx u
and a per-feature operator scale  ||L phi_j||  for row/operator-scale compensation
(HANDOFF §2.1: "PDE rows do not dominate sensor rows").
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class RandomTanhFeatures:
    M: int
    x_scale: float = 4.0       # spatial frequency spread
    t_scale: float = 2.0       # temporal frequency spread
    seed: int = 0
    w: np.ndarray = field(default=None, repr=False)
    v: np.ndarray = field(default=None, repr=False)
    b: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        if self.w is None:
            rng = np.random.default_rng(self.seed)
            self.w = rng.normal(0.0, self.x_scale, self.M)
            self.v = rng.normal(0.0, self.t_scale, self.M)
            self.b = rng.uniform(-np.pi, np.pi, self.M)

    def _z(self, x, t):
        x = np.atleast_1d(np.asarray(x, float))
        t = np.atleast_1d(np.asarray(t, float))
        x, t = np.broadcast_arrays(x, t)
        return x[:, None] * self.w[None, :] + t[:, None] * self.v[None, :] + self.b[None, :]

    def phi(self, x, t) -> np.ndarray:
        return np.tanh(self._z(x, t))

    def dt_phi(self, x, t) -> np.ndarray:
        z = self._z(x, t)
        return self.v[None, :] * (1.0 - np.tanh(z) ** 2)

    def dxx_phi(self, x, t) -> np.ndarray:
        z = self._z(x, t)
        th = np.tanh(z)
        sech2 = 1.0 - th ** 2
        # d2/dx2 tanh(z) = w^2 * (-2 tanh)(1-tanh^2)
        return (self.w[None, :] ** 2) * (-2.0 * th * sech2)

    def heat_residual(self, x, t, kappa: float) -> np.ndarray:
        """L[phi_j] = d_t phi_j - kappa d_xx phi_j evaluated at (x,t). Shape (N, M)."""
        return self.dt_phi(x, t) - kappa * self.dxx_phi(x, t)

    def operator_scale(self, x_coll, t_coll, kappa: float) -> np.ndarray:
        """Per-feature ||L phi_j|| over collocation points, for operator-scale compensation."""
        L = self.heat_residual(x_coll, t_coll, kappa)
        s = np.sqrt(np.mean(L ** 2, axis=0))
        s[s < 1e-12] = 1.0
        return s
