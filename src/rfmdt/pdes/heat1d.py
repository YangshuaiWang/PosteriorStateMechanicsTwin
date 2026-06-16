"""1D heat equation: analytic reference solution + synthetic sensor data.

    d_t u = kappa d_xx u,  x in [0,1],  u(0,t)=u(1,t)=0,
    u(x,0) = sum_k b_k sin(k pi x)   =>   u(x,t) = sum_k b_k sin(k pi x) exp(-kappa (k pi)^2 t).

This provides the controlled benchmark of HANDOFF Phase 3 (E1): commissioning
calibration of kappa, sparse online assimilation, fault injection, gated-vs-ungated.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from ..engine import BlockData, ICSpec


@dataclass
class Heat1DProblem:
    kappa_true: float = 0.05
    ic_coeffs: Dict[int, float] = field(
        default_factory=lambda: {1: 1.0, 2: -0.5, 3: 0.4, 4: 0.2, 5: 0.15})
    T: float = 0.5

    # ---- exact field ----
    def field(self, x, t) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, float))
        t = np.atleast_1d(np.asarray(t, float))
        x, t = np.broadcast_arrays(x, t)
        out = np.zeros(np.shape(x))
        for k, b in self.ic_coeffs.items():
            out = out + b * np.sin(k * np.pi * x) * np.exp(-self.kappa_true * (k * np.pi) ** 2 * t)
        return out

    def ic_spec(self, n_nodes: int = 41, sigma: float = 1e-3) -> ICSpec:
        """Initial condition sampled on an interior grid at t=0."""
        x = np.linspace(0.0, 1.0, n_nodes + 2)[1:-1]
        u0 = self.field(x, np.zeros_like(x))
        return ICSpec(x=x, u0=u0, sigma=sigma)

    # ---- sensor sampling ----
    def sample(self, x_sensors, times, noise: float, rng: np.random.Generator,
               faults: Optional[List[dict]] = None):
        """Sample sensors at the cartesian product (x_sensors x times) with i.i.d. noise.

        faults: list of dict(x, t_start, bias[, t_end]) -> additive bias applied to that
        sensor's readings for t >= t_start (and t <= t_end if given). Returns a flat record
        dict with arrays sx, st, sy, ssigma, clean, faulty(bool).
        """
        x_sensors = np.atleast_1d(np.asarray(x_sensors, float))
        times = np.atleast_1d(np.asarray(times, float))
        XX, TT = np.meshgrid(x_sensors, times, indexing="ij")
        sx = XX.ravel(); st = TT.ravel()
        clean = self.field(sx, st)
        y = clean + rng.normal(0.0, noise, clean.shape)
        faulty = np.zeros(sx.shape, dtype=bool)
        if faults:
            for f in faults:
                t_end = f.get("t_end", np.inf)
                m = (np.isclose(sx, f["x"])) & (st >= f["t_start"] - 1e-12) & (st <= t_end + 1e-12)
                y = y + m * f["bias"]
                faulty |= m
        ssigma = np.full(sx.shape, noise)
        return dict(sx=sx, st=st, sy=y, ssigma=ssigma, clean=clean, faulty=faulty)


def make_blocks(t_edges, sample: dict, sigma_override: float | None = None) -> List[BlockData]:
    """Bin a flat sensor sample into BlockData over the block time-edges t_edges (len N+1).

    sigma_override: assumed measurement noise std the engine uses for assimilation,
    decoupled from the data-generation noise (must be > 0). When data is generated
    noiseless for an accuracy test, pass a small positive floor here.
    """
    t_edges = np.asarray(t_edges, float)
    sx, st, sy, ss = sample["sx"], sample["st"], sample["sy"], sample["ssigma"]
    if sigma_override is not None:
        ss = np.full_like(ss, float(sigma_override))
    blocks = []
    for n in range(len(t_edges) - 1):
        t0, t1 = float(t_edges[n]), float(t_edges[n + 1])
        # right-closed bins except the first which is left-closed at t0
        if n == 0:
            m = (st >= t0 - 1e-12) & (st <= t1 + 1e-12)
        else:
            m = (st > t0 + 1e-12) & (st <= t1 + 1e-12)
        blocks.append(BlockData(t0=t0, t1=t1, sx=sx[m], st=st[m], sy=sy[m], ssigma=ss[m]))
    return blocks
