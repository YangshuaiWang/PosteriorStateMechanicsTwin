# DIFFERENTIATION — Prior-Art Ledger

**Project:** PDE-consistent random-feature digital twin with a closed-form Gaussian posterior via QR
(function-space square-root information filter), block-to-block covariance propagation, prequential
calibration, and a single reused innovation statistic.

**Date:** 2026-06-16 · **Audit scope:** 6 topic clusters, deduplicated.

For every novelty token in HANDOFF 1.2, this ledger names the nearest prior work (with bibkey from
`paper/refs.bib`) and the precise defended delta. It is a binding guardrail.

---

## 0. Integrity-Stop Verdict

> **NOT TRIGGERED.**

No single paper in the audited literature combines **all** of our four load-bearing pillars
— (P1) closed-form PDE-consistent random-feature Gaussian posterior via QR / square-root information filter,
(P2) block-to-block covariance propagation tied to a space-time partition-of-unity backbone,
(P3) prequential one-step-ahead predictive-likelihood calibration of noise/feature hyperparameters,
(P4) a single innovation statistic reused for calibration + assimilation + monitoring/gating —
into one method for a digital twin.

**Evidence that the synthesis is unpublished (each pillar exists, but in disjoint communities):**

| Where a piece lives | Representative prior art | What it is MISSING vs. our synthesis |
|---|---|---|
| PDE-consistent RFM backbone (deterministic) | `chen2022rfm`, `chen2023rfmtime`, `dong2021locelm`, `liao2025rfmpde`, `vanbeek2025localfilter` | No posterior, no covariance, no calibration, no monitoring. Point estimates only. |
| Closed-form Bayesian random-feature / last-layer | `koselm2015`, `liu2023bpielm`, `fiedler2023bll`, `harrison2024vbll` | Offline/single-batch OR physics-agnostic; no block propagation, no prequential calib, no twin. |
| Random features + data assimilation | `gottwald2021rafda`, `gottwald2020elmda`, `goswami2023kaltesn`, `novoa2025daresvoir`, `novoa2024thermoacoustictwin` | Ensemble (EnKF), physics-agnostic; no closed-form QR posterior, no PDE-consistency. |
| Closed-form Bayesian PDE twins | `henneking2025tsunamitwin`, `berman2026filteredng` | Closed form from problem linearity / neural ROM; no RFM, no SRIF, no calib/monitor pillars. |
| Square-root / information filters | `kaminski1971discrete`, `bierman1977factorization`, `tracy2022qrsqkf` | Generic finite-dim state-space; no PDE/RFM model, no twin layer. |
| Function-space basis filtering | `sarkka2013infinitedim`, `solin2020hilbertgp`, `viset2022localbasis`, `menzen2025tnsqkf` | Kernel/GP basis, not PDE-residual-consistent; no prequential calib, no gating. |
| Innovation-based calibration / SHM monitoring | `dawid1984prequential`, `page1954cusum`, `bernal2007whitenessshm`, `chen2023kfautotune`, `tandeo2020innovationcov`, `grewal2015adaptivekf`, `or2025gatedinnovationbias` | Generic/iterative/ensemble; no closed-form RFM field posterior, no unification with assimilation. |
| Bayesian-updating twins (discrete) | `kapteyn2021pgm`, `kapteyn2022library`, `varetti2025adaptivedt`, `torzoni2024learnableshm` | Discrete PGM/DBN state or MCMC+deep surrogate; no continuous field RFM posterior. |

**Two sharpest honesty caveats (must be carried into the paper):**
1. **Closed-form recursive Bayesian updating of random-feature output weights is prior art** (`koselm2015` OS-ELM Kalman/RLS; `liu2023bpielm` for the physics-informed single-batch case). We therefore do **not** claim first-ever Bayesian RFM; we claim the *PDE-consistent function-space square-root-information instantiation with block propagation + prequential calibration + unified innovation*.
2. **QR already appears inside RFM** (`vanbeek2025localfilter`) — but as **rank-revealing QR for conditioning/feature pruning** in a static deterministic solve, **not** as a square-root information filter producing a Gaussian posterior. Same tool, different purpose.

---

## 1. Novelty-Token Ledger

Six novelty tokens (N1–N6). For each: the **nearest** prior work, its bibkey, and the **defended delta**.

### N1 — PDE-consistent random-feature representation
- **Nearest prior art:** `chen2022rfm` (static RFM for PDEs), `chen2023rfmtime` (space-time / block time-marching), `dong2021locelm` (local ELM + domain decomposition). Function-space view: `nelsen2024operatorrf`.
- **Status of token:** **NOT our novelty — explicitly credited as backbone.**
- **Defended delta:** These supply the residual-collocation random-feature representation and the block time-marching skeleton we build on. They are purely deterministic least squares (point estimate, no probabilistic interpretation). Our contribution is *not* the representation but the Bayesian/UQ/twin layer wrapped around it. We do **not** claim first RFM for PDEs or first block/space-time RFM.

### N2 — Closed-form Gaussian posterior via QR (square-root information filter)
- **Nearest prior art:** `liu2023bpielm` (closed-form physics-informed RFM posterior, single batch); `koselm2015` (recursive Kalman/RLS update of RF output weights w/ covariance); SRIF mechanics `bierman1977factorization`, `kaminski1971discrete`, `tracy2022qrsqkf`; QR-for-conditioning in RFM `vanbeek2025localfilter`.
- **Defended delta:** The *closed-form Gaussian posterior over RF weights* idea exists (`liu2023bpielm`, `koselm2015`), and SRIF/QR linear algebra is classical (`bierman1977factorization`, `tracy2022qrsqkf`). Our delta is the **integration**: casting the PDE-consistent RFM least-squares system (PDE-residual + BC/IC + measurement rows) as a **function-space square-root information array** updated by QR, yielding mean **and** covariance over the field. Distinguish sharply from `vanbeek2025localfilter`: their QR is rank-revealing for conditioning; ours is a square-root **information filter** producing a posterior. We claim no novelty in SRIF mechanics themselves.

### N3 — Block-to-block covariance propagation
- **Nearest prior art:** `chen2023rfmtime` (block **solution** marching, deterministic); `sarkka2013infinitedim` (function-space Kalman time-marching, kernel/SDE prior); `berman2026filteredng` (ensemble-free mean+covariance propagation, neural ROM, IC-uncertainty only).
- **Defended delta:** `chen2023rfmtime` marches *solutions* block-to-block with **no** covariance/information carried across blocks; `sarkka2013infinitedim` marches a Gaussian forward but on a kernel/SDE prior (not PDE-residual-consistent features) in covariance form (not square-root); `berman2026filteredng` propagates covariance but only forward IC-uncertainty (no measurement-conditioning update) on a non-convex neural ROM via EKF-style moment closure. Our delta: propagate the **information square root** block-to-block over the Chen–E–Luo space-time partition of unity, with a measurement-conditioning posterior update each block.

### N4 — Prequential-likelihood calibration
- **Nearest prior art:** `dawid1984prequential` (the principle); `grewal2015adaptivekf` and `tandeo2020innovationcov` (innovation-based / ML-EM covariance calibration); `chen2023kfautotune` (NIS/NEES chi-squared enforced via Bayesian optimization); evidence-tuning `fiedler2023bll`, `harrison2024vbll`.
- **Defended delta:** Calibration-from-innovations is mature, but existing methods are **iterative/offline** (EM multi-pass, `grewal2015adaptivekf`), **ensemble** (`tandeo2020innovationcov`), **non-convex black-box** (`chen2023kfautotune`), or **single-batch evidence maximization** on physics-agnostic models (`fiedler2023bll`, `harrison2024vbll`). Our delta: a **single-pass prequential** (cumulative one-step-ahead predictive log-loss) calibration of noise/feature hyperparameters, computed closed-form per block at O(M²), on a **PDE-consistent RFM** posterior — and using the **same** innovation that drives assimilation (see N5). We do not claim novelty for marginal-likelihood/innovation calibration in isolation.

### N5 — Single innovation reused for calibrate / assimilate / monitor
- **Nearest prior art:** `bernal2007whitenessshm` (innovation whiteness for SHM monitoring); `page1954cusum` (CUSUM change detection); `ruah2023bayesiandt` (one predictive-likelihood statistic reused for monitoring + control in a non-PDE twin); caveat `or2025gatedinnovationbias` (gating biases NIS).
- **Defended delta:** Innovation-based monitoring (`bernal2007whitenessshm`) and the "reuse one statistic" philosophy (`ruah2023bayesiandt`) exist, but never inside a closed-form RFM PDE field filter. Our delta: the **identical whitened innovation** produced by the RFM square-root information update is reused, with no separate machinery, for (i) prequential calibration, (ii) measurement assimilation, and (iii) CUSUM/whiteness-style monitoring and gating. We cite `or2025gatedinnovationbias` as a correctness caveat (gate-conditioned innovation statistics must be de-biased). We do not claim first innovation-based SHM monitoring.

### N6 — O(M²), ensemble-free, online twin field-level UQ
- **Nearest prior art (application axis):** `kapteyn2021pgm` / `kapteyn2022library` (twin = Bayesian state estimation, discrete state); `henneking2025tsunamitwin` (closed-form real-time linear-PDE twin); `berman2026filteredng` (ensemble-free PDE-twin covariance propagation); `gottwald2021rafda`, `novoa2025daresvoir`, `novoa2024thermoacoustictwin` (random-feature/reservoir + EnKF twins); `chen2025dtinvmap` (amortized inverse-map twin); `solin2020hilbertgp` / `menzen2025tnsqkf` (O(m²)-class function-space Bayesian UQ).
- **Defended delta:** "Twin as Bayesian state estimation" is established (`kapteyn2021pgm`) — we do **not** claim the first Bayesian-updating twin. But existing twins are discrete-state PGM/DBN, ensemble-based (`gottwald2021rafda`, `novoa2025daresvoir`), closed-form-from-linearity (`henneking2025tsunamitwin`), or non-convex neural ROM (`berman2026filteredng`). Our delta: **ensemble-free, no non-convex training**, closed-form continuous **field-level** Gaussian UQ at **O(M²)/update**, via the RFM square-root information filter, with calibration + assimilation + gating unified by one innovation.

---

## 2. Closest-Neighbor Heat Map (which neighbor is sharpest per token)

| Token | Sharpest single neighbor | bibkey | Same axis | Our distinguishing move |
|---|---|---|---|---|
| N1 | Time-dependent block RFM | `chen2023rfmtime` | PDE-consistent block RFM | We add the Bayesian/covariance layer (theirs is deterministic) |
| N2 | Bayesian physics-informed ELM | `liu2023bpielm` | Closed-form RFM posterior | We make it recursive (SRIF/QR) + block-propagating; theirs is single-batch |
| N2′ | RRQR for RFM conditioning | `vanbeek2025localfilter` | QR inside RFM | Their QR = conditioning; ours = square-root **information filter** |
| N3 | Filtered Neural Galerkin | `berman2026filteredng` | Ensemble-free covariance propagation, PDE twin | We do measurement-update posterior + convex RFM (theirs: IC-only, neural ROM) |
| N4 | Adaptive-KF ML/EM calibration | `grewal2015adaptivekf` | Innovation-likelihood calibration | We do single-pass **prequential**, same statistic as assimilation |
| N5 | Bayesian wireless twin | `ruah2023bayesiandt` | One statistic reused | We do it inside a closed-form RFM PDE field filter |
| N6 | RAFDA | `gottwald2021rafda` | Random features + assimilation twin | We are ensemble-free, closed-form QR, PDE-consistent |

**Highest residual reviewer-confusion risk:** `liu2023bpielm` (N2 core), `vanbeek2025localfilter` (QR axis), `berman2026filteredng` and `henneking2025tsunamitwin` (2026 JCP closed-form PDE twins), `koselm2015` (prior recursive Bayesian RF). All are cited and explicitly distinguished above.

---

## 3. Honesty Disclaimers (do not violate)
- Not the first RFM for PDEs (`chen2022rfm`, `dong2021locelm`).
- Not the first block / time-marching RFM (`chen2023rfmtime`, `dong2021locelm`).
- Not the first Bayesian-updating digital twin (`kapteyn2021pgm`).
- Not the first closed-form Bayesian updating of random-feature weights (`koselm2015`, `liu2023bpielm`).
- Not the first QR inside RFM (`vanbeek2025localfilter` — but for conditioning, not as a filter).
- Not the first innovation-based monitoring / calibration (`bernal2007whitenessshm`, `tandeo2020innovationcov`, `grewal2015adaptivekf`).
- No rigorous convergence theorems claimed.
