"""PDE-exact random features for the 2D heat equation with sources (HANDOFF Phase 4).

    d_t u = kappa (u_xx + u_yy) + Q(x,y,t),   (x,y) in [0,1]^2,  u=0 on the boundary,
    Q(x,y,t) = sum_m q_m g_m(x,y) h_m(t)      (g_m a spatial Gaussian bump).

Field representation per block, anchored at t0:

  u(x,y,t) = sum_{k,l} c_{kl} sin(k pi x) sin(l pi y) exp(-kappa lambda_{kl} (t-t0))   [homogeneous, PDE-exact]
           + sum_m q_m psi_m(x,y,t)                                                    [source response]

with lambda_{kl} = (k pi)^2 + (l pi)^2 and, for a source switched on with constant h_m over the block,
the closed-form Duhamel particular solution (zero at t=t0)

  psi_m(x,y,t) = sum_{kl} G^m_{kl} * (1 - exp(-kappa lambda_{kl} (t-t0))) / (kappa lambda_{kl})
                 * sin(k pi x) sin(l pi y),     G^m_{kl} = <g_m, sin(k..)sin(l..)>  (spatial projection).

Both the homogeneous coefficients c_{kl} and the source intensities q_m are LINEAR weights, so the
posterior stays closed-form linear-Gaussian. psi_m satisfies d_t psi_m = kappa lap psi_m + g_m exactly,
so u satisfies the full PDE with source sum_m q_m g_m. The source projection G^m is kappa-independent
(computed once); kappa enters only through the Duhamel decay factor.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


def gaussian_bump(P, cx, cy, width):
    """Spatial Gaussian source shape g(x,y) = exp(-((x-cx)^2+(y-cy)^2)/(2 width^2))."""
    x = P[:, 0]; y = P[:, 1]
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * width ** 2))


@dataclass
class Heat2DExactFeatures:
    K: int                       # modes per dimension (homogeneous part has K*K modes)
    kappa: float
    t0: float = 0.0
    sources: Optional[List[dict]] = None     # each: dict(x, y, width, h)
    n_quad: int = 80                         # quadrature resolution for source projection
    _G: np.ndarray = field(default=None, repr=False)   # (n_src, K*K) projections, cached

    def __post_init__(self):
        kk = np.arange(1, self.K + 1)
        self.kx, self.ly = np.meshgrid(kk, kk, indexing="ij")
        self.kx = self.kx.ravel().astype(float)      # (K*K,)
        self.ly = self.ly.ravel().astype(float)
        self.lam = (self.kx * np.pi) ** 2 + (self.ly * np.pi) ** 2   # (K*K,)
        self.n_src = len(self.sources) if self.sources else 0
        if self.n_src and self._G is None:
            self._G = self._project_sources()

    @property
    def M(self) -> int:
        return self.K * self.K + self.n_src

    def _project_sources(self) -> np.ndarray:
        nq = self.n_quad
        g = np.linspace(0, 1, nq + 2)[1:-1]
        X, Y = np.meshgrid(g, g, indexing="ij")
        P = np.column_stack([X.ravel(), Y.ravel()])
        dx = g[1] - g[0]
        # basis values sin(k pi x) sin(l pi y) at quad points -> (nq^2, K*K)
        SX = np.sin(np.outer(P[:, 0], np.arange(1, self.K + 1) * np.pi))   # (Nq, K)
        SY = np.sin(np.outer(P[:, 1], np.arange(1, self.K + 1) * np.pi))   # (Nq, K)
        basis = (SX[:, :, None] * SY[:, None, :]).reshape(P.shape[0], -1)  # (Nq, K*K)
        G = np.zeros((self.n_src, self.K * self.K))
        norm = 4.0  # 1/<sin^2 sin^2> = 1/(1/2*1/2) = 4 ; projection coeff = 4 * integral
        for m, s in enumerate(self.sources):
            gm = gaussian_bump(P, s["x"], s["y"], s["width"])
            G[m] = norm * (basis * gm[:, None]).sum(axis=0) * (dx * dx)
        return G

    def with_kappa(self, kappa: float) -> "Heat2DExactFeatures":
        f = Heat2DExactFeatures(K=self.K, kappa=kappa, t0=self.t0, sources=self.sources,
                                n_quad=self.n_quad, _G=self._G)
        return f

    def with_anchor(self, t0: float) -> "Heat2DExactFeatures":
        f = Heat2DExactFeatures(K=self.K, kappa=self.kappa, t0=t0, sources=self.sources,
                                n_quad=self.n_quad, _G=self._G)
        return f

    def _SS(self, P):
        """sin(k pi x) sin(l pi y) at points P -> (N, K*K)."""
        SX = np.sin(np.outer(P[:, 0], np.arange(1, self.K + 1) * np.pi))
        SY = np.sin(np.outer(P[:, 1], np.arange(1, self.K + 1) * np.pi))
        return (SX[:, :, None] * SY[:, None, :]).reshape(P.shape[0], -1)

    def phi(self, P, t) -> np.ndarray:
        """Design matrix at points P (N,2) and times t (N,) -> (N, K*K + n_src)."""
        P = np.atleast_2d(np.asarray(P, float))
        t = np.atleast_1d(np.asarray(t, float))
        if t.size == 1:
            t = np.full(P.shape[0], float(t.item()))
        SS = self._SS(P)                                    # (N, K*K)
        dtt = (t - self.t0)[:, None]                        # (N,1)
        decay = np.exp(-self.kappa * self.lam[None, :] * dtt)   # (N, K*K)
        homog = SS * decay
        if not self.n_src:
            return homog
        # Duhamel factor D_kl(t) = (1 - exp(-k lam (t-t0)))/(k lam)
        Dk = (1.0 - decay) / (self.kappa * self.lam[None, :])   # (N, K*K)
        src_cols = np.zeros((P.shape[0], self.n_src))
        for m, s in enumerate(self.sources):
            h = s.get("h", 1.0)
            src_cols[:, m] = h * np.sum(self._G[m][None, :] * Dk * SS, axis=1)
        return np.column_stack([homog, src_cols])

    def phi_at_block_start(self, P) -> np.ndarray:
        """At t=t0: homogeneous = sin*sin (decay 1), source response = 0."""
        P = np.atleast_2d(np.asarray(P, float))
        SS = self._SS(P)
        if not self.n_src:
            return SS
        return np.column_stack([SS, np.zeros((P.shape[0], self.n_src))])
