# DIFFERENTIATION.md — Prior-Art Ledger (binding guardrail)

For every novelty token in HANDOFF §1.2, name the nearest prior work and the precise delta.
Seeded from the handoff; **Phase 1 literature audit enriches/verifies this** (2024–2026 priority).

## Novelty tokens (from §1.2) → defended deltas

| # | Novelty token | Nearest prior work | Our precise delta |
|---|---|---|---|
| N1 | PDE-consistent random-feature representation | Chen, Chi, E, Yang 2022 (RFM for PDEs); Chen-E-Luo (RFM time-dependent) | We are **not** a new solver; we add a Bayesian/UQ layer on top of (their) representation. |
| N2 | Closed-form Gaussian posterior via QR (square-root information filter) | Square-root / information Kalman filters (Bierman, Kaminski) | We instantiate the SRIF in a **PDE random-feature function space**, not a finite-dim state space. |
| N3 | Block-to-block covariance propagation | Chen-E-Luo block time-marching (deterministic) | We propagate the **full posterior covariance** (not just the field) across blocks with `sigma_Q` inflation. |
| N4 | Prequential-likelihood parameter calibration | Dawid prequential; Bayesian evidence/ELM | We use one-step-ahead predictive likelihood of the **innovations** to identify PDE params `theta`. |
| N5 | Single innovation statistic reused for calibrate/assimilate/monitor | EnKF innovations; CUSUM fault detection | The **same** `z_i` drives all three roles in one closed-form engine. |
| N6 | O(M²) ensemble-free online UQ for digital twins | RAFDA (Gottwald-Reich, EnKF+random features); Kapteyn-Willcox DT (PGM) | Closed-form linear-Gaussian (no ensemble); field-level UQ; `theta` in outer evidence loop. |

## Hard Integrity-Stop condition (HANDOFF §3)
If any search finds a paper combining **closed-form RFM posterior + block covariance propagation +
prequential calibration + unified-innovation monitoring for a twin** → Integrity Stop.

> Status: SEED (pre-Phase-1). To be replaced by the audited ledger with 2024–2026 citations + `refs.bib` keys.
