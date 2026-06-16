"""Asset-level risk from the Gaussian predictive (HANDOFF §2.1 Decide).

P(u(x, t) > u_crit | D) = 1 - Phi((u_crit - mean)/std) for the closed-form Gaussian
predictive at a query point. Drives alarm/derate/maintain decisions.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


def exceedance_probability(mean, std, u_crit: float) -> np.ndarray:
    """P(field > u_crit) under N(mean, std^2), elementwise."""
    mean = np.asarray(mean, float)
    std = np.maximum(np.asarray(std, float), 1e-300)
    return 1.0 - norm.cdf((u_crit - mean) / std)


def field_exceedance_map(twin, run, x_grid, t_query: float, u_crit: float):
    """Exceedance probability over a spatial grid at a fixed query time."""
    x_grid = np.atleast_1d(np.asarray(x_grid, float))
    t_vec = np.full_like(x_grid, t_query)
    mean, std = twin.predict(run, x_grid, t_vec)
    return exceedance_probability(mean, std, u_crit)
