"""Block-to-block posterior propagation (HANDOFF §2.1).

At the interface time t_n between block n and block n+1, evaluate the current
posterior field at interface nodes X_m:

    u_bar = Phi_n(X_m, t_n) mu_n                                  (carried field mean)
    K     = Phi_n(X_m, t_n) Sigma_n Phi_n(X_m, t_n)^T + sigma_Q^2 I   (carried covariance)

Cholesky K = L L^T, then feed *whitened* initial-condition rows into block n+1:

    L^{-1} Phi_{n+1}(X_m, t_n) c_{n+1} = L^{-1} u_bar.

Because block n+1 is anchored at t0 = t_n, Phi_{n+1}(X_m, t_n) is the pure sine
(decay = 1) block. sigma_Q (process / model-error inflation) is MANDATORY: it
absorbs RFM truncation, model error, unmodelled disturbance and numerical
propagation error, and prevents covariance collapse / overconfidence (guards H3).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular, cholesky
from .qr_posterior import GaussianPosterior, WLSAssembler
from .interface_covariance import (
    ComponentAwareInterfaceCovariance,
    StructuredInterfaceCovariance,
    coerce_interface_covariance,
    inverse_sqrt_lowrank_action,
)


def propagate_block(post: GaussianPosterior, feats_curr, feats_next,
                    X_interface: np.ndarray, t_interface: float, sigma_Q):
    """Return whitened IC rows (A_ic, b_ic) for the next block (add with sigma=1).

    feats_curr : features of the current block (anchored at t_{n-1}).
    feats_next : features of the next block (anchored at t_n == t_interface).
    """
    X_interface = np.atleast_1d(np.asarray(X_interface, float))
    t_vec = np.full_like(X_interface, t_interface)

    Phi_curr = feats_curr.phi(X_interface, t_vec)          # (m, M) at interface time
    u_bar = Phi_curr @ post.mu                              # (m,)
    Phi_next = feats_next.phi(X_interface, t_vec)           # (m, M) at next anchor (decay=1)
    return whiten_interface_rows(post, Phi_curr, Phi_next, u_bar, X_interface, sigma_Q)


def whiten_interface_rows(post: GaussianPosterior, Phi_curr: np.ndarray,
                          Phi_next: np.ndarray, u_bar: np.ndarray,
                          interface_points: np.ndarray, covariance_spec,
                          components: np.ndarray | None = None):
    """Return whitened interface rows for scalar, structured, or dense covariance.

    A structured specification uses the low-rank factor of both the pushed-forward
    coefficient covariance and the correlated discrepancy.  A component-aware
    specification additionally scales the correlated factor per displacement
    component, and requires ``components`` (one component index per interface row).
    An explicit dense covariance falls back to the robust Cholesky route.
    """
    points = np.asarray(interface_points, dtype=float)
    spec = coerce_interface_covariance(covariance_spec, points)
    Phi_curr = np.asarray(Phi_curr, dtype=float)
    Phi_next = np.asarray(Phi_next, dtype=float)
    u_bar = np.asarray(u_bar, dtype=float)

    if isinstance(spec, (StructuredInterfaceCovariance, ComponentAwareInterfaceCovariance)):
        L_sigma = _safe_chol(0.5 * (post.Sigma + post.Sigma.T))
        field_factor = Phi_curr @ L_sigma
        discrepancy_factor = spec.lowrank_factor(points, components)
        W = np.hstack([field_factor, discrepancy_factor])
        rhs = np.column_stack([Phi_next, u_bar])
        whitened = inverse_sqrt_lowrank_action(spec.diag_sigma, W, rhs)
        return whitened[:, :Phi_next.shape[1]], whitened[:, -1]

    K = Phi_curr @ post.Sigma @ Phi_curr.T + spec
    K = 0.5 * (K + K.T)
    L = _safe_chol(K)
    A_ic = solve_triangular(L, Phi_next, lower=True)
    b_ic = solve_triangular(L, u_bar, lower=True)
    return A_ic, b_ic


def _safe_chol(K: np.ndarray) -> np.ndarray:
    scale = np.trace(K) / K.shape[0] + 1e-12
    for jit in [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4]:
        try:
            return cholesky(K + jit * scale * np.eye(K.shape[0]), lower=True)
        except np.linalg.LinAlgError:
            continue
    # last resort: eigenvalue floor
    w, V = np.linalg.eigh(K)
    w = np.clip(w, 1e-10 * scale, None)
    return cholesky((V * w) @ V.T, lower=True)


@dataclass
class BlockPropagator:
    """Convenience wrapper: builds the next block's assembler seeded with propagated IC rows."""
    sigma_Q: float

    def seed_next(self, M: int, post: GaussianPosterior, feats_curr, feats_next,
                  X_interface: np.ndarray, t_interface: float) -> WLSAssembler:
        A_ic, b_ic = propagate_block(post, feats_curr, feats_next,
                                     X_interface, t_interface, self.sigma_Q)
        asm = WLSAssembler(M)
        asm.add(A_ic, b_ic, sigma=1.0, tag="propagated_ic")   # already whitened
        return asm
