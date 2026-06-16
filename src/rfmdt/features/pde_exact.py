"""PDE-exact random features for the 1D heat equation (HANDOFF §2.1).

For  d_t u = kappa * d_xx u  on x in [0,1] with homogeneous Dirichlet BCs
u(0,t)=u(1,t)=0, the separable eigenmodes

    phi_k(x,t; kappa) = sin(k*pi*x) * exp(-kappa * (k*pi)^2 * (t - t0))

satisfy the PDE and BCs *exactly* for every k. A truncated bank {phi_1..phi_M}
therefore needs **no** PDE-residual rows and **no** BC rows in the least-squares
assembly: only initial-condition, sensor, and Tikhonov-prior rows remain. This is
the cleanest test of the H1 conditioning claim.

`t0` is the block anchor time t_{n-1}: within a block the exponential equals 1 at
t = t0, so initial-condition rows reduce to the plain sine Gram block.

The wavenumbers are k = 1..M by default ("eigen" mode). An optional random subset
of integer wavenumbers is supported to mimic a *random* feature bank while staying
PDE-exact.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Heat1DExactFeatures:
    M: int                     # number of features
    kappa: float               # diffusivity parameter (theta)
    t0: float = 0.0            # block anchor time t_{n-1}
    wavenumbers: np.ndarray | None = None   # integer k's; default 1..M

    def __post_init__(self):
        if self.wavenumbers is None:
            self.k = np.arange(1, self.M + 1, dtype=float)
        else:
            self.k = np.asarray(self.wavenumbers, dtype=float)
            self.M = self.k.size

    def with_kappa(self, kappa: float) -> "Heat1DExactFeatures":
        """Return a copy with a new kappa (for calibration replay)."""
        return Heat1DExactFeatures(M=self.M, kappa=kappa, t0=self.t0,
                                   wavenumbers=self.k.copy())

    def with_anchor(self, t0: float) -> "Heat1DExactFeatures":
        return Heat1DExactFeatures(M=self.M, kappa=self.kappa, t0=t0,
                                   wavenumbers=self.k.copy())

    # ----- feature evaluation -----
    def phi(self, x, t) -> np.ndarray:
        """Feature matrix Phi[i, j] = phi_{k_j}(x_i, t_i; kappa).

        x, t are broadcastable arrays of equal length N (or scalars). Returns (N, M).
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        t = np.atleast_1d(np.asarray(t, dtype=float))
        x, t = np.broadcast_arrays(x, t)
        kpi = self.k * np.pi                      # (M,)
        spatial = np.sin(np.outer(x, kpi))        # (N, M)
        decay = np.exp(-self.kappa * (kpi ** 2)[None, :] * (t[:, None] - self.t0))
        return spatial * decay

    def phi_at_block_start(self, x) -> np.ndarray:
        """Phi at t = t0 (decay == 1): the pure sine block, used for IC/interface rows."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        kpi = self.k * np.pi
        return np.sin(np.outer(x, kpi))           # (N, M)
