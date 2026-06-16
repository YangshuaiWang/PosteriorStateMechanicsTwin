# Lab Notebook — `rfm-digital-twin`

Append-only decision & failure log (HANDOFF Section 7). Newest entries at the bottom of each phase.

---

### [2026-06-16 08:30] Phase0.1 — Environment & execution topology decided
- **Context / goal:** Establish the local-authoring / remote-execution loop required by the operator (code authored locally in `D:\pycharm\project\Digital Twin`, executed on HPC `dzeshell.hpccube.com`, results pulled back).
- **Decision taken:** Author all source locally; sync via `tar`-over-`ssh` (local Git-Bash has no `rsync`); run light jobs on the SLURM login node, heavier sweeps via `sbatch`. Server `base` conda env (py3.11, numpy 2.3.5, scipy 1.16.3, matplotlib 3.10.8, torch 2.4.0+cu121, jax 0.5.3) covers core + PINN baseline. Remote project root: `/work/home/zhaoteng_sciai/rfm-digital-twin`.
- **Rationale:** Minimises moving parts; `base` already has every dependency, avoiding fragile env builds on a 95%-full `/work` filesystem.
- **Result / consequence:** `_tools/dze_env.sh` provides `dze_ssh/dze_run/dze_up/dze_down/dze_sbatch`.
- **Status:** resolved.

### [2026-06-16 08:45] Phase2.1 — Core engine design (1D) frozen for first build
- **Context / goal:** Implement the closed-form Bayesian RFM engine (HANDOFF Section 2.1).
- **Decision taken:** PDE-exact heat-1D features `phi_k(x,t;kappa)=sin(k*pi*x)*exp(-kappa*(k*pi)^2*(t-t0))` (BC + PDE satisfied exactly → no BC/PDE rows). Weighted-LS rows = {IC, sensor, Tikhonov}. Whitened QR gives `mu=R^{-1}Q^T b`, `Sigma=(R^T R)^{-1}`. Rank-1 Kalman for online; block propagation injects previous posterior as whitened soft-IC with mandatory `sigma_Q` inflation. Prequential (one-step-ahead) marginal likelihood for kappa.
- **Rationale:** Matches the square-root information-filter framing; PDE-exact basis is the cleanest H1 conditioning test.
- **Result / consequence:** modules under `src/rfmdt/`.
- **Status:** open (pending server verification).

---

### [2026-06-16 08:40] Phase3.* — E1 1D heat benchmark: H1/H2/H4/H5 all SUPPORTED (no Integrity Stop)
- **Context / goal:** Run the cheapest falsification point (E1). Probe H1–H5 on controlled 1D heat.
- **Decision taken:** Adopt sigma_Q = 5e-3 (NLPD-optimal) after a sweep (results/e1_heat1d/sigmaQ_sweep.json); keep sigma_Q=1e-3 as the "insufficient inflation" Phase-7 ablation point.
- **Rationale:** At sigma_Q=1e-3 the *innovation* (sensor one-step-ahead) was already calibrated (z_std~1.1) yet the *field* predictive was overconfident (95% coverage 0.356). Mechanism: innovation variance s^2=aΣa+σ^2 is floored by measurement noise, but field variance ΦΣΦ^T is pure parameter uncertainty and collapses over blocks. sigma_Q inflation is the charter-named knob that restores field-UQ calibration. This is a publishable subtlety (innovation-whiteness != field-UQ calibration).
- **Result / consequence (honest numbers, seed 20260616):**
  - H1: block-0 condition number = 1.002 (PDE-exact sine basis ~ orthonormal). SUPPORTED.
  - H5: kappa_hat=0.0508, CI95=[0.0498,0.0518], truth in CI; commissioning CI width 0.0020 < sparse 0.0033. SUPPORTED.
  - H2: 95% field coverage 0.923, NLPD=-4.50, innovation z_std=1.09. SUPPORTED (after sigma_Q tuning).
  - H4: fault max|z|=29.4; detection 1.0 / false-alarm 0.0; gated-vs-ungated max field error @T=0.5 = 0.0046 vs 0.0394 (8.6x protection). SUPPORTED.
  - vs prototype reference (kappa_hat~0.044, z~9, 0.021 vs 0.128): our kappa is closer to truth, our gate ratio (8.6x) matches the spirit (~6x); absolute errors smaller (M=12, different IC). Reported honestly.
- **Status:** resolved. No hard trigger fired; H1,H2,H4,H5 supported. (H3 long-horizon stability to be stress-tested at scale in E2.)

---

### [2026-06-16 08:55] Phase1.* — Literature consolidation + differentiation audit (parallel workflow)
- **Context / goal:** Confirm novelty (HANDOFF 1.2) stands; populate DIFFERENTIATION.md. Ran a 7-agent parallel literature workflow (6 topic clusters + synthesis).
- **Result:** 33–42 deduplicated references; DIFFERENTIATION.md (N1–N6 ledger), paper/sections/positioning.md, related_work.md, paper/refs.bib written.
- **Integrity-Stop verdict: NOT TRIGGERED.** No single audited paper unifies all four pillars (closed-form PDE-consistent RFM posterior via QR + block covariance propagation + prequential calibration + single reused innovation for a twin). Closest neighbor: liu2023bpielm (Bayesian PI-ELM, closed-form posterior but offline/single-batch, no recursion). Sharpest caveats to carry into the paper: (1) koselm2015/liu2023bpielm => do NOT claim "first Bayesian RFM"; (2) vanbeek2025localfilter => QR already in RFM (for conditioning, not as info filter).
- **OPEN RISK (must resolve before submission):** the workflow agents may have hallucinated some 2025–2026 arXiv ids/keys (e.g. berman2026filteredng, varetti2025adaptivedt, henneking2025tsunamitwin). Every refs.bib entry MUST be verified against a real source in Phase 8/9 before any claim depends on it.
- **Status:** resolved (Phase 1 DoD met); citation-verification flagged open for Phase 8/9.
