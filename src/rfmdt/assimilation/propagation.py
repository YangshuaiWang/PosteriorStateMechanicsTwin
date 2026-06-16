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


def propagate_block(post: GaussianPosterior, feats_curr, feats_next,
                    X_interface: np.ndarray, t_interface: float, sigma_Q: float):
    """Return whitened IC rows (A_ic, b_ic) for the next block (add with sigma=1).

    feats_curr : features of the current block (anchored at t_{n-1}).
    feats_next : features of the next block (anchored at t_n == t_interface).
    """
    X_interface = np.atleast_1d(np.asarray(X_interface, float))
    t_vec = np.full_like(X_interface, t_interface)

    Phi_curr = feats_curr.phi(X_interface, t_vec)          # (m, M) at interface time
    u_bar = Phi_curr @ post.mu                              # (m,)
    K = Phi_curr @ post.Sigma @ Phi_curr.T                  # (m, m)
    K = 0.5 * (K + K.T) + (sigma_Q ** 2) * np.eye(K.shape[0])

    # robust Cholesky (jitter up if needed)
    L = _safe_chol(K)

    Phi_next = feats_next.phi(X_interface, t_vec)           # (m, M) at next anchor (decay=1)
    A_ic = solve_triangular(L, Phi_next, lower=True)        # L^{-1} Phi_next
    b_ic = solve_triangular(L, u_bar, lower=True)           # L^{-1} u_bar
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
