"""PDE-exact random features for a 1D heat equation with mixed boundary conditions.

We use the homogeneous Neumann--Dirichlet problem

    d_t u = kappa d_xx u,  x in [0, 1],
    u_x(0, t) = 0,         u(1, t) = 0.

The eigenfunctions are

    phi_k(x, t) = cos((k - 1/2) pi x)
                  exp(-kappa ((k - 1/2) pi)^2 (t - t0)),

for k = 1, 2, ... . They satisfy the PDE and both boundary conditions exactly.
This provides a small non-Dirichlet positive case for the manuscript's generality
claim without changing the recursive assimilation engine.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Heat1DMixedBCExactFeatures:
    M: int
    kappa: float
    t0: float = 0.0
    modes: np.ndarray | None = None

    def __post_init__(self):
        if self.modes is None:
            self.k = np.arange(1, self.M + 1, dtype=float)
        else:
            self.k = np.asarray(self.modes, dtype=float)
            self.M = self.k.size
        self.alpha = (self.k - 0.5) * np.pi

    def with_kappa(self, kappa: float) -> "Heat1DMixedBCExactFeatures":
        return Heat1DMixedBCExactFeatures(
            M=self.M, kappa=kappa, t0=self.t0, modes=self.k.copy()
        )

    def with_anchor(self, t0: float) -> "Heat1DMixedBCExactFeatures":
        return Heat1DMixedBCExactFeatures(
            M=self.M, kappa=self.kappa, t0=t0, modes=self.k.copy()
        )

    def phi(self, x, t) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        t = np.atleast_1d(np.asarray(t, dtype=float))
        x, t = np.broadcast_arrays(x, t)
        spatial = np.cos(np.outer(x, self.alpha))
        decay = np.exp(-self.kappa * (self.alpha ** 2)[None, :] * (t[:, None] - self.t0))
        return spatial * decay

    def phi_at_block_start(self, x) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return np.cos(np.outer(x, self.alpha))
