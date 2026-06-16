"""Prequential / marginal-likelihood calibration (HANDOFF §2.1).

For a candidate theta (e.g. kappa) we rebuild the PDE-consistent features, replay the
recursive filter, and accumulate the one-step-ahead predictive log-likelihood of the
sensor innovations:

    log p(y_{1:N} | theta) = sum_i log N(nu_i(theta); 0, s_i^2(theta))
                           = -1/2 sum_i [ log(2 pi s_i^2) + nu_i^2 / s_i^2 ].

theta_hat = argmax_theta log p(y_{1:N} | theta). Gating is disabled during calibration
so every datum contributes to the evidence.
"""
from __future__ import annotations
import numpy as np


def loglik_at(twin, ic, blocks, kappa: float) -> float:
    """Total prequential log-likelihood at a single kappa (gating off)."""
    run = twin.run(ic, blocks, kappa, gate=None)
    return float(run.loglik)


def loglik_curve(twin, ic, blocks, kappas) -> np.ndarray:
    """Vector of prequential log-likelihoods over a kappa grid."""
    kappas = np.atleast_1d(np.asarray(kappas, float))
    return np.array([loglik_at(twin, ic, blocks, float(k)) for k in kappas])
