# Positioning (Intro spine)

## The gap

Digital twins increasingly require *online, field-level* uncertainty quantification: as sensor data
stream in, the twin must update a continuous estimate of the governing PDE field, calibrate its own
noise/model hyperparameters, and flag when the physical asset has departed from its modeled behavior â€?all fast enough for real-time decision-making. Today the necessary ingredients exist, but they live in
**disjoint communities** and have never been assembled into a single mechanism:

- **Random-feature methods for PDEs** (`chen2022rfm`, `chen2023rfmtime`, `dong2021locelm`, `liao2025rfmpde`)
  give a PDE-consistent, linear-in-coefficients representation and a block time-marching skeleton â€?but
  they are **deterministic least squares**: a point estimate, no posterior, no covariance, no calibration,
  no monitoring. Even the QR that appears in this literature (`vanbeek2025localfilter`) is used for
  *conditioning/feature pruning*, not for inference.
- **Random-feature data assimilation** (`gottwald2021rafda`, `goswami2023kaltesn`, `novoa2025daresvoir`,
  `novoa2024thermoacoustictwin`) couples random features/reservoirs with Bayesian updating â€?but it is
  **ensemble-based (EnKF)** and **physics-agnostic**, precisely because it targets nonlinear data-driven
  propagators where no closed form exists.
- **Bayesian / randomized PINNs** (`yang2021bpinn`, `zong2024rpinn`, `pensoneault2024ekibpinn`,
  `pilar2025repinn`) quantify inverse-PDE uncertainty â€?but via **sampling or ensembles over non-convex
  networks**, exactly the cost we want to avoid.
- **Bayesian-updating digital twins** (`kapteyn2021pgm`, `kapteyn2022library`, `varetti2025adaptivedt`,
  `henneking2025tsunamitwin`, `berman2026filteredng`) realize "twin = Bayesian state estimation" â€?but
  over **discrete PGM/DBN states**, or with a **closed form that comes from problem linearity / a trained
  neural ROM**, not from a general PDE-consistent random-feature posterior.
- **Square-root / information filtering** (`bierman1977factorization`, `kaminski1971discrete`,
  `tracy2022qrsqkf`) and **function-space basis filtering** (`sarkka2013infinitedim`, `solin2020hilbertgp`,
  `viset2022localbasis`, `menzen2025tnsqkf`) supply the recursive-estimation machinery â€?but on generic
  state-space or **kernel/GP** bases, not on PDE-residual-consistent features, and without prequential
  calibration or a unified monitoring statistic.

The closed-form Bayesian updating of random-feature output weights *itself* is prior art
(`koselm2015`, `liu2023bpielm`), so the novelty is **not** any single ingredient.

## Our specific synthesis

We convert the deterministic block RFM backbone into a **closed-form Bayesian filter** with four
tightly coupled pillars:

1. **PDE-consistent closed-form Gaussian posterior via QR** â€?the RFM collocation system (PDE residual +
   BC/IC + measurement rows) is assembled as a *function-space square-root information array* and updated
   by QR, yielding mean **and** covariance over the field with no ensembles and no non-convex training.
2. **Block-to-block covariance propagation** â€?the information square root is marched across the
   Chenâ€“Eâ€“Luo space-time partition-of-unity blocks, so each block is conditioned on a propagated prior
   rather than re-solved from scratch.
3. **Prequential-likelihood calibration** â€?noise/feature hyperparameters are calibrated single-pass by
   cumulative one-step-ahead predictive log-loss (`dawid1984prequential`), not by iterative EM or
   ensemble Desroziers tuning.
4. **One unified innovation statistic** â€?the same whitened innovation produced by the QR update drives
   calibration, assimilation, **and** CUSUM/whiteness-style monitoring/gating
   (`page1954cusum`, `bernal2007whitenessshm`), with gate-bias caveats noted (`or2025gatedinnovationbias`).

The whole loop runs **online at O(MÂ²) per update**, ensemble-free.

## Why it matters for digital twins

A twin built this way needs no Monte Carlo ensemble and no retraining: it ingests data, reports a
calibrated field posterior, and raises a principled alarm â€?all from one statistic, at quadratic cost in
the number of random features. This makes field-level UQ + health gating tractable for real-time twins of
linear (and locally linearized) PDE-governed assets, filling the gap between deterministic RFM solvers
and ensemble/sampling-based Bayesian twins.

## What we honestly do **not** claim
Not the first RFM for PDEs, not the first block/time-marching RFM, not the first Bayesian-updating twin,
not the first closed-form Bayesian updating of random-feature weights, not the first innovation-based
monitoring or calibration, and no rigorous convergence theorems. The contribution is the **specific
integration**, defended token-by-token in `DIFFERENTIATION.md`.
