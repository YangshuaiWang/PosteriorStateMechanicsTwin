"""RecursiveTwinND — dimension-agnostic recursive Bayesian assimilation driver.

Identical method to engine.RecursiveTwin (closed-form QR prior, rank-1 online updates,
block covariance propagation with sigma_Q, prequential scoring + gating), but spatial
location is a generic point array P of shape (N, d), so it serves 2D (E2 chip), 2D
composite (E3) and beyond. The verified 1D engine is left untouched.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional
import numpy as np

from .assimilation import WLSAssembler, rank1_update
from .assimilation.qr_posterior import GaussianPosterior
from .assimilation.propagation import whiten_interface_rows


@dataclass
class ICSpecND:
    P: np.ndarray            # (n, d) nodes
    u0: np.ndarray           # (n,) field at t0 of block 0
    sigma: float = 1e-3


@dataclass
class BlockDataND:
    t0: float
    t1: float
    P: np.ndarray            # (n, d) sensor locations
    t: np.ndarray            # (n,) sensor times
    y: np.ndarray            # (n,) observations
    sigma: np.ndarray        # (n,) noise std

    @property
    def n_obs(self) -> int:
        return int(np.size(self.y))


@dataclass
class EngineConfigND:
    M: int
    interface_points: np.ndarray             # (Ni, d) propagation nodes
    lam: float = 1e-6
    sigma_Q: float = 5e-3
    gate: Optional[float] = None
    interface_covariance: object | None = None


@dataclass
class BlockResultND:
    n: int
    t0: float
    t1: float
    post: GaussianPosterior
    feats: object
    innov: List[dict] = field(default_factory=list)


@dataclass
class RunResultND:
    blocks: List[BlockResultND]
    loglik: float
    innov: List[dict]
    kappa: float


def _propagate_nd(post, feats_curr, feats_next, P_iface, t_iface, sigma_Q):
    t_vec = np.full(P_iface.shape[0], t_iface)
    Phi_curr = feats_curr.phi(P_iface, t_vec)
    u_bar = Phi_curr @ post.mu
    Phi_next = feats_next.phi(P_iface, t_vec)
    return whiten_interface_rows(post, Phi_curr, Phi_next, u_bar, P_iface, sigma_Q)


class RecursiveTwinND:
    def __init__(self, feature_factory: Callable[[float, float], object], cfg: EngineConfigND):
        self.ff = feature_factory
        self.cfg = cfg

    def run(self, ic: ICSpecND, blocks: List[BlockDataND], kappa: float,
            gate: Optional[float] = "cfg") -> RunResultND:
        cfg = self.cfg
        gate_val = cfg.gate if gate == "cfg" else gate
        P_iface = np.atleast_2d(cfg.interface_points)

        results: List[BlockResultND] = []
        flat: List[dict] = []
        loglik = 0.0
        post = None
        feats_prev = None

        for n, blk in enumerate(blocks):
            feats = self.ff(blk.t0, kappa)
            asm = WLSAssembler(cfg.M)
            if n == 0:
                Phi_ic = feats.phi(ic.P, np.full(ic.P.shape[0], blk.t0))
                asm.add(Phi_ic, ic.u0, ic.sigma, tag="ic")
            else:
                covariance_spec = cfg.interface_covariance
                if covariance_spec is None:
                    covariance_spec = cfg.sigma_Q
                A_ic, b_ic = _propagate_nd(post, feats_prev, feats, P_iface, blk.t0, covariance_spec)
                asm.add(A_ic, b_ic, sigma=1.0, tag="propagated_ic")
            asm.add_tikhonov(cfg.lam)
            post = asm.solve()

            innov_block = []
            if blk.n_obs > 0:
                order = np.argsort(blk.t)
                for i in order:
                    a = feats.phi(blk.P[i:i + 1], np.array([blk.t[i]])).ravel()
                    res = rank1_update(post, a, float(blk.y[i]), float(blk.sigma[i]), gate=gate_val)
                    loglik += res.log_pred
                    rec = dict(block=n, t=float(blk.t[i]),
                               x=float(blk.P[i, 0]), y=float(blk.P[i, 1]) if blk.P.shape[1] > 1 else 0.0,
                               z=res.z, nu=res.nu, s2=res.s2,
                               accepted=bool(res.accepted), log_pred=res.log_pred)
                    innov_block.append(rec); flat.append(rec)

            results.append(BlockResultND(n=n, t0=blk.t0, t1=blk.t1, post=post,
                                         feats=feats, innov=innov_block))
            feats_prev = feats

        return RunResultND(blocks=results, loglik=loglik, innov=flat, kappa=kappa)

    def predict(self, run: RunResultND, P: np.ndarray, t: np.ndarray):
        P = np.atleast_2d(np.asarray(P, float))
        t = np.atleast_1d(np.asarray(t, float))
        mean = np.full(P.shape[0], np.nan)
        std = np.full(P.shape[0], np.nan)
        for br in run.blocks:
            sel = (t >= br.t0 - 1e-12) & (t <= br.t1 + 1e-12)
            if not np.any(sel):
                continue
            Phi = br.feats.phi(P[sel], t[sel])
            m, v = br.post.predict(Phi)
            mean[sel] = m; std[sel] = np.sqrt(v)
        return mean, std

    def source_estimate(self, br: BlockResultND, n_modes: int):
        """Posterior mean/std of source intensities q_m (the last n_src weights)."""
        n_src = br.post.M - n_modes
        if n_src <= 0:
            return None
        mu = br.post.mu[n_modes:]
        var = np.diag(br.post.Sigma)[n_modes:]
        return mu, np.sqrt(np.maximum(var, 0.0))
