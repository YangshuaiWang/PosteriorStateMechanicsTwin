"""RecursiveTwin — the closed-form recursive Bayesian assimilation driver.

Ties together: PDE-exact (or generic) features, the QR closed-form prior posterior,
block-to-block covariance propagation, the rank-1 online Kalman update, gating, and
the prequential (one-step-ahead) likelihood used for calibration.

Per block n = 0..N-1:
  1. Build features anchored at t0 = t_{n-1}.
  2. Assemble the *prior* posterior from {IC (n=0) OR propagated covariance (n>0)} + Tikhonov,
     solved in closed form by QR.
  3. Assimilate this block's sensor data by sequential rank-1 updates, scoring each datum's
     one-step-ahead predictive density (prequential log-likelihood) BEFORE assimilating it,
     and optionally gating on |z_i|.
  4. Propagate the final posterior to seed block n+1.

The same standardized innovation z_i is exposed for calibration (its likelihood),
assimilation (the update) and monitoring (the gate) — the single-statistic claim (H4).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional
import numpy as np

from .assimilation import WLSAssembler, rank1_update, propagate_block
from .assimilation.qr_posterior import GaussianPosterior


@dataclass
class ICSpec:
    """Initial-condition constraint for block 0."""
    x: np.ndarray           # nodes
    u0: np.ndarray          # field values at nodes (at t0 of block 0)
    sigma: float = 1e-3     # IC noise std


@dataclass
class BlockData:
    """Sensor observations falling inside block [t0, t1]."""
    t0: float
    t1: float
    sx: np.ndarray          # sensor x coords
    st: np.ndarray          # sensor times
    sy: np.ndarray          # observed values
    ssigma: np.ndarray      # per-observation noise std

    @property
    def n_obs(self) -> int:
        return int(np.size(self.sy))


@dataclass
class EngineConfig:
    M: int
    lam: float = 1e-6               # Tikhonov ridge on feature weights
    sigma_Q: float = 1e-3           # process / model-error inflation (mandatory)
    gate: Optional[float] = None    # |z| gate; None = assimilate all
    n_interface: int = 0            # interface nodes for propagation (0 -> 2*M+1 interior)
    interface_covariance: object | None = None  # optional structured/dense replacement for sigma_Q^2 I


@dataclass
class BlockResult:
    n: int
    t0: float
    t1: float
    post: GaussianPosterior         # final posterior after assimilating block sensors
    feats: object                   # features for this block (for prediction/propagation)
    innov: List[dict] = field(default_factory=list)   # per-sensor innovation records


@dataclass
class RunResult:
    blocks: List[BlockResult]
    loglik: float                   # total prequential log-likelihood over sensors
    innov: List[dict]               # flattened innovation records (t, x, z, nu, s2, accepted)
    kappa: float


class RecursiveTwin:
    """feature_factory(t0, kappa) -> a features object exposing .phi(x,t)."""

    def __init__(self, feature_factory: Callable[[float, float], object], cfg: EngineConfig):
        self.ff = feature_factory
        self.cfg = cfg

    def _interface_nodes(self) -> np.ndarray:
        m = self.cfg.n_interface or (2 * self.cfg.M + 1)
        # interior uniform nodes in (0,1); avoid endpoints where Dirichlet modes vanish
        return np.linspace(0.0, 1.0, m + 2)[1:-1]

    def run(self, ic: ICSpec, blocks: List[BlockData], kappa: float,
            gate: Optional[float] = "cfg") -> RunResult:
        cfg = self.cfg
        gate_val = cfg.gate if gate == "cfg" else gate
        X_iface = self._interface_nodes()

        results: List[BlockResult] = []
        flat_innov: List[dict] = []
        loglik = 0.0
        post: Optional[GaussianPosterior] = None
        feats_prev = None

        for n, blk in enumerate(blocks):
            feats = self.ff(blk.t0, kappa)
            asm = WLSAssembler(cfg.M)

            if n == 0:
                t_ic = np.full_like(np.atleast_1d(ic.x, ), blk.t0, dtype=float)
                Phi_ic = feats.phi(ic.x, t_ic)             # at anchor -> sine block
                asm.add(Phi_ic, ic.u0, ic.sigma, tag="ic")
            else:
                covariance_spec = cfg.interface_covariance
                if covariance_spec is None:
                    covariance_spec = cfg.sigma_Q
                A_ic, b_ic = propagate_block(post, feats_prev, feats,
                                             X_iface, blk.t0, covariance_spec)
                asm.add(A_ic, b_ic, sigma=1.0, tag="propagated_ic")

            asm.add_tikhonov(cfg.lam)
            post = asm.solve()                              # closed-form prior posterior

            innov_block: List[dict] = []
            if blk.n_obs > 0:
                sx = np.atleast_1d(blk.sx); st = np.atleast_1d(blk.st)
                sy = np.atleast_1d(blk.sy); ss = np.atleast_1d(blk.ssigma)
                order = np.argsort(st)                      # assimilate in time order
                for i in order:
                    a = feats.phi(np.array([sx[i]]), np.array([st[i]])).ravel()
                    res = rank1_update(post, a, float(sy[i]), float(ss[i]), gate=gate_val)
                    loglik += res.log_pred
                    rec = dict(block=n, t=float(st[i]), x=float(sx[i]),
                               z=res.z, nu=res.nu, s2=res.s2,
                               accepted=bool(res.accepted), log_pred=res.log_pred)
                    innov_block.append(rec)
                    flat_innov.append(rec)

            results.append(BlockResult(n=n, t0=blk.t0, t1=blk.t1,
                                       post=post, feats=feats, innov=innov_block))
            feats_prev = feats

        return RunResult(blocks=results, loglik=loglik, innov=flat_innov, kappa=kappa)

    def predict(self, run: RunResult, x: np.ndarray, t: np.ndarray):
        """Predict field mean and std at query (x, t) using each point's owning block."""
        x = np.atleast_1d(np.asarray(x, float))
        t = np.atleast_1d(np.asarray(t, float))
        mean = np.full(x.shape, np.nan)
        std = np.full(x.shape, np.nan)
        for br in run.blocks:
            sel = (t >= br.t0 - 1e-12) & (t <= br.t1 + 1e-12)
            if not np.any(sel):
                continue
            Phi = br.feats.phi(x[sel], t[sel])
            m, v = br.post.predict(Phi)
            mean[sel] = m
            std[sel] = np.sqrt(v)
        return mean, std
