"""CUSUM on standardized innovations for slow-drift fault detection (HANDOFF §2.1)."""
from __future__ import annotations
import numpy as np


def cusum_scores(z: np.ndarray, k: float = 0.5, h: float = 5.0):
    """Two-sided tabular CUSUM on a standardized-innovation stream.

    z : sequence of standardized innovations (ideally ~ N(0,1) under H0).
    k : reference (slack) value, typically half the shift to detect (in sigmas).
    h : decision threshold; alarm when S_high > h or S_low > h.
    Returns dict(S_high, S_low, alarm, first_alarm_index).
    """
    z = np.asarray(z, float).ravel()
    sh = np.zeros(z.size)
    sl = np.zeros(z.size)
    for i in range(z.size):
        prev_h = sh[i - 1] if i else 0.0
        prev_l = sl[i - 1] if i else 0.0
        sh[i] = max(0.0, prev_h + z[i] - k)
        sl[i] = max(0.0, prev_l - z[i] - k)
    alarm = (sh > h) | (sl > h)
    first = int(np.argmax(alarm)) if np.any(alarm) else -1
    return dict(S_high=sh, S_low=sl, alarm=alarm, first_alarm_index=first, k=k, h=h)
