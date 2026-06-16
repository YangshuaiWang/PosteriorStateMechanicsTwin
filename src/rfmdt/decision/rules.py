"""Decision rules: data-, model-, and asset-level actions (HANDOFF §2.1 Decide)."""
from __future__ import annotations
from typing import Optional


def decide(z: float, exceed_prob: Optional[float] = None,
           z_gate: float = 3.0, p_alarm: float = 0.5) -> dict:
    """Map current innovation z and (optional) exceedance probability to an action.

    Returns dict(level, action, reason).
      data-level : reject/downweight a faulty datum (|z| large).
      asset-level: alarm/derate if exceedance probability exceeds p_alarm.
      otherwise  : assimilate / nominal.
    """
    if abs(z) > z_gate:
        return dict(level="data", action="reject_or_downweight",
                    reason=f"|z|={abs(z):.2f} > gate {z_gate}")
    if exceed_prob is not None and exceed_prob > p_alarm:
        return dict(level="asset", action="alarm_derate_maintain",
                    reason=f"P(exceed)={exceed_prob:.3f} > {p_alarm}")
    return dict(level="data", action="assimilate", reason="nominal")
