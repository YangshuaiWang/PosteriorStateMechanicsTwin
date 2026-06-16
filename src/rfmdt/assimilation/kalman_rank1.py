"""Online rank-1 Kalman / recursive-least-squares update (HANDOFF §2.1).

For a sensor datum y_i with feature row a_i and current posterior N(mu, Sigma):

    nu_i = y_i - a_i^T mu                      (innovation)
    s2_i = a_i^T Sigma a_i + sigma_i^2          (innovation variance)
    z_i  = nu_i / s_i                           (standardized innovation; the ONE statistic)

If accepted:
    mu    <- mu + (Sigma a_i / s2_i) nu_i
    Sigma <- Sigma - (Sigma a_i)(Sigma a_i)^T / s2_i

Cost O(M^2), no re-factorisation. Applying these updates sequentially from a prior
posterior reproduces the batch QR solve that includes the same rows — verified by a
regression test (HANDOFF §6.3).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .qr_posterior import GaussianPosterior


@dataclass
class UpdateResult:
    nu: float        # innovation
    s2: float        # innovation variance
    z: float         # standardized innovation
    accepted: bool
    log_pred: float  # one-step-ahead predictive log-density of the datum (prequential term)


def rank1_update(post: GaussianPosterior, a: np.ndarray, y: float, sigma: float,
                 gate: float | None = None, downweight: float = 1.0,
                 in_place: bool = True) -> UpdateResult:
    """One rank-1 Bayesian update. Returns innovation diagnostics; mutates `post` if accepted.

    gate:       if set, reject (do not assimilate) when |z| > gate.
    downweight: optional factor (>=1) inflating sigma^2 for a suspect-but-kept datum.
    """
    if sigma <= 0:
        raise ValueError("rank1_update requires a positive measurement sigma "
                         "(a closed-form Gaussian filter cannot ingest zero-noise data "
                         "without driving the covariance singular). Use a small noise floor.")
    a = np.asarray(a, float).ravel()
    mu, Sigma = post.mu, post.Sigma
    Sa = Sigma @ a                          # (M,)
    nu = float(y - a @ mu)
    eff_var = (sigma * downweight) ** 2
    s2 = float(a @ Sa + eff_var)
    s2 = max(s2, 1e-300)
    s = np.sqrt(s2)
    z = nu / s
    # one-step-ahead predictive log density N(nu; 0, s2)
    log_pred = -0.5 * (np.log(2.0 * np.pi * s2) + nu * nu / s2)

    accepted = True if gate is None else (abs(z) <= gate)
    if accepted:
        if in_place:
            post.mu = mu + (Sa / s2) * nu
            post.Sigma = Sigma - np.outer(Sa, Sa) / s2
            post.Sigma = 0.5 * (post.Sigma + post.Sigma.T)
            post.R = None       # R no longer matches Sigma after a rank-1 step
    return UpdateResult(nu=nu, s2=s2, z=z, accepted=accepted, log_pred=log_pred)


def sequential_update(post: GaussianPosterior, A: np.ndarray, y: np.ndarray,
                      sigma, gate: float | None = None):
    """Apply rank-1 updates for a batch of rows A (n, M), data y (n,). Returns list[UpdateResult]."""
    A = np.atleast_2d(np.asarray(A, float))
    y = np.atleast_1d(np.asarray(y, float))
    sigma = np.broadcast_to(np.asarray(sigma, float), y.shape)
    results = []
    for i in range(A.shape[0]):
        results.append(rank1_update(post, A[i], float(y[i]), float(sigma[i]), gate=gate))
    return results
