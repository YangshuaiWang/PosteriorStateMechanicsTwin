"""Evidence optimisation for a scalar PDE parameter (e.g. kappa).

Strategy: coarse grid scan over a bounded range -> parabolic refine of the maximum
-> 95% confidence interval from the profile likelihood (log-likelihood drop of 1.92,
i.e. chi^2_1 / 2) plus a Laplace standard deviation from the curvature at the peak.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from scipy.optimize import minimize_scalar

from .prequential import loglik_at, loglik_curve


@dataclass
class CalibrationResult:
    kappa_hat: float
    loglik_max: float
    ci95: tuple                  # (lo, hi) from profile likelihood
    laplace_std: float           # 1/sqrt(-d2 logL/dkappa2)
    grid_kappa: np.ndarray
    grid_loglik: np.ndarray
    profile_kappa: Optional[np.ndarray] = None
    profile_loglik: Optional[np.ndarray] = None


def calibrate_scalar(twin, ic, blocks, bounds=(1e-3, 0.5), n_grid: int = 41,
                     refine: bool = True) -> CalibrationResult:
    lo, hi = bounds
    grid = np.linspace(lo, hi, n_grid)
    ll = loglik_curve(twin, ic, blocks, grid)
    j = int(np.argmax(ll))
    k_hat = float(grid[j])
    ll_max = float(ll[j])

    if refine:
        a = grid[max(j - 1, 0)]
        b = grid[min(j + 1, n_grid - 1)]
        res = minimize_scalar(lambda k: -loglik_at(twin, ic, blocks, float(k)),
                              bounds=(a, b), method="bounded",
                              options={"xatol": 1e-5})
        if -res.fun > ll_max:
            k_hat = float(res.x)
            ll_max = float(-res.fun)

    # Laplace std from local curvature (finite difference around k_hat)
    h = max(1e-4, 0.01 * k_hat)
    f0 = ll_max
    fp = loglik_at(twin, ic, blocks, k_hat + h)
    fm = loglik_at(twin, ic, blocks, k_hat - h)
    d2 = (fp - 2.0 * f0 + fm) / (h * h)
    laplace_std = float(1.0 / np.sqrt(-d2)) if d2 < 0 else float("inf")

    # profile-likelihood 95% CI: loglik >= ll_max - 1.92
    fine = np.linspace(lo, hi, 2001)
    llf = loglik_curve(twin, ic, blocks, fine)
    thr = ll_max - 1.9207
    above = llf >= thr
    if np.any(above):
        idx = np.where(above)[0]
        ci_lo, ci_hi = float(fine[idx[0]]), float(fine[idx[-1]])
    else:
        ci_lo, ci_hi = k_hat, k_hat

    return CalibrationResult(kappa_hat=k_hat, loglik_max=ll_max, ci95=(ci_lo, ci_hi),
                             laplace_std=laplace_std, grid_kappa=grid, grid_loglik=ll,
                             profile_kappa=fine, profile_loglik=llf)
