"""Fault isolation: per-sensor scores and spatial innovation patterns (HANDOFF §2.1)."""
from __future__ import annotations
from typing import List
import numpy as np


def per_sensor_scores(innov: List[dict]) -> dict:
    """Aggregate |z| statistics per sensor location -> isolate the offending sensor.

    Returns {x: dict(mean_abs_z, max_abs_z, frac_alarm, n)} sorted by mean_abs_z desc.
    """
    by_x = {}
    for r in innov:
        by_x.setdefault(round(float(r["x"]), 6), []).append(r)
    out = {}
    for x, recs in by_x.items():
        az = np.abs([r["z"] for r in recs])
        out[x] = dict(mean_abs_z=float(np.mean(az)),
                      max_abs_z=float(np.max(az)),
                      frac_alarm=float(np.mean(az > 3.0)),
                      n=len(recs))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["mean_abs_z"]))


def spatial_innovation_pattern(innov: List[dict], t_window=None):
    """Return (x, z) pairs (optionally within a time window) for spatial pattern analysis."""
    xs, zs = [], []
    for r in innov:
        if t_window is not None and not (t_window[0] <= r["t"] <= t_window[1]):
            continue
        xs.append(float(r["x"]))
        zs.append(float(r["z"]))
    return np.array(xs), np.array(zs)
