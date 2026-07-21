"""Calibration diagnostics beyond a single nominal coverage number.

A marginal 95% coverage count saturates at 1.000 as soon as every standardised
residual falls inside +-1.96, which hides *how much* the intervals are wider
than they need to be.  ``reliability_report`` therefore returns the coverage at
several nominal levels together with the dispersion of the standardised
residuals and the realised interval width, so that calibration and sharpness can
be read separately.

Interpretation of ``rms_z``:

* ``rms_z`` close to 1      -> intervals are the right size
* ``rms_z`` clearly below 1 -> conservative (over-dispersed) intervals
* ``rms_z`` above 1         -> over-confident intervals
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95, 0.99)


def reliability_report(z, sigma, levels=NOMINAL_LEVELS) -> dict:
    """Return a reliability curve and sharpness summary.

    Parameters
    ----------
    z : array_like
        Standardised residuals ``(reference - mean) / sigma``.
    sigma : array_like
        Predictive standard deviations matching ``z``.
    """
    z = np.asarray(z, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    return {
        "coverage_by_level": {
            f"{level:.2f}": float(np.mean(np.abs(z) <= norm.ppf(0.5 + level / 2.0)))
            for level in levels
        },
        "rms_z": float(np.sqrt(np.mean(z**2))),
        "mad_z": float(np.median(np.abs(z))),
        "mean_halfwidth_95": float(np.mean(norm.ppf(0.975) * sigma)),
        "median_sigma": float(np.median(sigma)),
        "dispersion_ratio": float(np.sqrt(np.mean(z**2))),
    }
