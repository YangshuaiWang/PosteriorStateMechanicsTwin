"""Innovation gating + detection metrics (HANDOFF §2.1 Monitor).

The same standardized innovation z_i that drives calibration and assimilation drives
monitoring:  |z_i| <= thr -> assimilate;  |z_i| > thr -> alarm + reject/downweight.
"""
from __future__ import annotations
from typing import List
import numpy as np


def gate_innovation(z: float, thr: float = 3.0) -> bool:
    """True = accept (assimilate); False = alarm/reject."""
    return abs(z) <= thr


def apply_gate(innov: List[dict], thr: float = 3.0):
    """Annotate innovation records with an 'alarm' flag (|z| > thr)."""
    out = []
    for r in innov:
        r = dict(r)
        r["alarm"] = abs(r["z"]) > thr
        out.append(r)
    return out


def detection_metrics(innov: List[dict], is_fault_fn, thr: float = 3.0) -> dict:
    """Detection / false-alarm rates given a ground-truth fault predicate.

    is_fault_fn(record) -> bool : True if the datum is genuinely faulty.
    Returns counts and rates (TP/FP/TN/FN, detection_rate, false_alarm_rate).
    """
    tp = fp = tn = fn = 0
    for r in innov:
        alarm = abs(r["z"]) > thr
        fault = bool(is_fault_fn(r))
        if fault and alarm:
            tp += 1
        elif fault and not alarm:
            fn += 1
        elif (not fault) and alarm:
            fp += 1
        else:
            tn += 1
    det = tp / (tp + fn) if (tp + fn) else float("nan")
    far = fp / (fp + tn) if (fp + tn) else float("nan")
    return dict(TP=tp, FP=fp, TN=tn, FN=fn,
                detection_rate=det, false_alarm_rate=far,
                n=len(innov), thr=thr)
