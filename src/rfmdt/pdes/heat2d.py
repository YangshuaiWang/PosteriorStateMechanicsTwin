"""2D heat equation with Gaussian sources: analytic reference + synthetic sensor data.

    d_t u = kappa (u_xx + u_yy) + sum_m q_m g_m(x,y),  (x,y) in [0,1]^2, u=0 on boundary.

Analytic solution (anchor t=0, sources switched on at t=0 with constant intensity):
    u(x,y,t) = sum_{kl} A_{kl}(t) sin(k pi x) sin(l pi y),
    A_{kl}(t) = b_{kl} e^{-kappa lam_{kl} t} + sum_m q_m G^m_{kl} (1 - e^{-kappa lam_{kl} t})/(kappa lam_{kl}),
where b_{kl} are IC mode coefficients and G^m_{kl} the spatial projection of g_m onto the sine basis.

This is the flagship E2 truth (HANDOFF Phase 4). Supports fault injection (drifting sensor)
and *unmodeled* extra sources (an unknown hot spot the engine's basis does not contain).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from ..engine_nd import BlockDataND, ICSpecND


def project_gaussians(K: int, sources: List[dict], n_quad: int = 100):
    """G[m, kl] = 4 <g_m, sin(k..)sin(l..)> for k,l in 1..K. Returns (G (n_src,K*K), lam (K*K,))."""
    g = np.linspace(0, 1, n_quad + 2)[1:-1]
    X, Y = np.meshgrid(g, g, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel()])
    dx = g[1] - g[0]
    SX = np.sin(np.outer(P[:, 0], np.arange(1, K + 1) * np.pi))
    SY = np.sin(np.outer(P[:, 1], np.arange(1, K + 1) * np.pi))
    basis = (SX[:, :, None] * SY[:, None, :]).reshape(P.shape[0], -1)   # (Nq, K*K)
    kk = np.arange(1, K + 1)
    KX, LY = np.meshgrid(kk, kk, indexing="ij")
    lam = (KX.ravel() * np.pi) ** 2 + (LY.ravel() * np.pi) ** 2
    G = np.zeros((len(sources), K * K))
    for m, s in enumerate(sources):
        gm = np.exp(-((P[:, 0] - s["x"]) ** 2 + (P[:, 1] - s["y"]) ** 2) / (2.0 * s["width"] ** 2))
        G[m] = 4.0 * (basis * gm[:, None]).sum(axis=0) * (dx * dx)
    return G, lam


@dataclass
class Heat2DProblem:
    kappa_true: float = 0.05
    ic_coeffs: Dict = field(default_factory=lambda: {(1, 1): 0.6, (2, 1): 0.2, (1, 2): 0.2})
    sources: List[dict] = field(default_factory=lambda: [
        dict(x=0.3, y=0.3, width=0.08, intensity=4.0),
        dict(x=0.7, y=0.6, width=0.08, intensity=3.0)])
    T: float = 0.5
    K_truth: int = 16

    def __post_init__(self):
        self._G, self._lam = project_gaussians(self.K_truth, self.sources)
        kk = np.arange(1, self.K_truth + 1)
        KX, LY = np.meshgrid(kk, kk, indexing="ij")
        self._kx = KX.ravel(); self._ly = LY.ravel()
        self._b = np.zeros(self.K_truth * self.K_truth)
        for (k, l), amp in self.ic_coeffs.items():
            idx = (k - 1) * self.K_truth + (l - 1)
            self._b[idx] = amp

    def _SS(self, P):
        SX = np.sin(np.outer(P[:, 0], np.arange(1, self.K_truth + 1) * np.pi))
        SY = np.sin(np.outer(P[:, 1], np.arange(1, self.K_truth + 1) * np.pi))
        return (SX[:, :, None] * SY[:, None, :]).reshape(P.shape[0], -1)

    def field(self, P, t, extra_sources: Optional[List[dict]] = None):
        """Analytic field at points P (N,2), times t (N,) or scalar."""
        P = np.atleast_2d(np.asarray(P, float))
        t = np.atleast_1d(np.asarray(t, float))
        if t.size == 1:
            t = np.full(P.shape[0], float(t.item()))
        SS = self._SS(P)                                   # (N, Kt^2)
        dec = np.exp(-self.kappa_true * self._lam[None, :] * t[:, None])
        A = self._b[None, :] * dec
        q = np.array([s["intensity"] for s in self.sources])
        duh = (1.0 - dec) / (self.kappa_true * self._lam[None, :])
        A = A + (duh * (self._G.T @ q)[None, :])
        if extra_sources:
            Ge, _ = project_gaussians(self.K_truth, extra_sources)
            qe = np.array([s["intensity"] for s in extra_sources])
            A = A + duh * (Ge.T @ qe)[None, :]
        return np.sum(A * SS, axis=1)

    def ic_spec(self, n_side: int = 11, sigma: float = 1e-3) -> ICSpecND:
        g = np.linspace(0, 1, n_side + 2)[1:-1]
        X, Y = np.meshgrid(g, g, indexing="ij")
        P = np.column_stack([X.ravel(), Y.ravel()])
        return ICSpecND(P=P, u0=self.field(P, np.zeros(P.shape[0])), sigma=sigma)

    def sample(self, sensor_P, times, noise, rng, faults=None, extra_sources=None):
        sensor_P = np.atleast_2d(np.asarray(sensor_P, float))
        times = np.atleast_1d(np.asarray(times, float))
        P = np.repeat(sensor_P, times.size, axis=0)
        st = np.tile(times, sensor_P.shape[0])
        clean = self.field(P, st, extra_sources=extra_sources)
        y = clean + rng.normal(0.0, noise, clean.shape)
        faulty = np.zeros(P.shape[0], dtype=bool)
        if faults:
            for f in faults:
                t_end = f.get("t_end", np.inf)
                m = (np.hypot(P[:, 0] - f["x"], P[:, 1] - f["y"]) < 1e-6) & \
                    (st >= f["t_start"] - 1e-12) & (st <= t_end + 1e-12)
                y = y + m * f["bias"]; faulty |= m
        return dict(P=P, st=st, sy=y, ssigma=np.full(P.shape[0], noise), clean=clean, faulty=faulty)


def make_blocks_nd(t_edges, sample: dict, sigma_override: Optional[float] = None) -> List[BlockDataND]:
    t_edges = np.asarray(t_edges, float)
    P, st, sy, ss = sample["P"], sample["st"], sample["sy"], sample["ssigma"]
    if sigma_override is not None:
        ss = np.full_like(ss, float(sigma_override))
    blocks = []
    for n in range(len(t_edges) - 1):
        t0, t1 = float(t_edges[n]), float(t_edges[n + 1])
        if n == 0:
            m = (st >= t0 - 1e-12) & (st <= t1 + 1e-12)
        else:
            m = (st > t0 + 1e-12) & (st <= t1 + 1e-12)
        blocks.append(BlockDataND(t0=t0, t1=t1, P=P[m], t=st[m], y=sy[m], sigma=ss[m]))
    return blocks
