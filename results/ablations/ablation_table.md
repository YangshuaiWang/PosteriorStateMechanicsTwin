# Ablation table — E1 (1D heat), seed 20260616

Each row removes ONE component from the full method (sigma_Q=5e-3, calibrated kappa, gating, PDE-exact
features, full covariance, real covariance handoff). Clean-run coverage/NLPD/L2 on the shared grid; fault
behaviour from the drifting-sensor scenario.

| Variant | cov95 | NLPD | L2 | fault L2 (gated) | takeaway |
|---|---|---|---|---|---|
| **full** | 0.923 | -4.50 | 0.0025 | 0.0022 | reference |
| − sigma_Q (1e-9) | 0.106 | 215.4 | 0.0028 | 0.0028 | **UQ collapses to overconfidence** (coverage 0.92→0.11) |
| − calibration (kappa=0.08) | 0.064 | 543.7 | 0.072 | 0.088 | wrong kappa wrecks accuracy AND UQ; false-alarm rate 0.30 |
| − gating (fault assimilated) | 0.923 | -4.50 | 0.0025 | 0.0164 | fault field error unprotected (0.0164 vs 0.0022) |
| − PDE-exact (generic features) | 0.067 | 123.5 | 0.068 | 0.072 | **PDE-exact basis is the single biggest accuracy lever**; FAR 0.59 |
| diagonal covariance | 0.928 | -4.50 | 0.0025 | 0.0022 | off-diagonals add little to *pointwise* prediction (honest non-universal) |
| mean-only handoff (no cov. prop.) | 0.997 | 7.43 | 0.072 | 0.172 | **faults undetectable** (max|z|→0.001, detection→0); cov. propagation essential |

## Takeaways (does each component earn its place?)
- **sigma_Q** — YES, decisively: it is the sole knob calibrating field UQ; without it the posterior is wildly overconfident (NLPD 215).
- **Calibration** — YES: a wrong kappa degrades L2 by ~30x and produces false alarms.
- **PDE-exact features** — YES: the generic fallback raises L2 ~27x and destroys coverage (and triggers a 59% false-alarm rate).
- **Covariance propagation** — YES, and for monitoring specifically: mean-only handoff makes the drifting sensor invisible (detection 1.0 → 0.0). The single-innovation reuse (H4) depends on propagating covariance.
- **Gating** — YES, but only under faults: it protects field accuracy when a sensor drifts (8x on E1) at no cost on clean data.
- **Full vs diagonal covariance** — NEARLY TIED for pointwise field prediction in this 1D regime; the off-diagonal structure matters for propagation/detection, not for clean pointwise reconstruction here. Reported honestly as a component that is not universally decisive.

Source: `results/ablations/ablation_table.json`.
