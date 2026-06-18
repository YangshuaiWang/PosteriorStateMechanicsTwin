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

---

### [2026-06-16 09:00] Phase4.* — E2 2D chip thermal twin (FLAGSHIP): all 5 tasks + H3 SUPPORTED
- **Context / goal:** Submission-grade 2D example; stress-test H3 (recursive stability) at scale.
- **Decision/method:** Field = K*K homogeneous PDE-exact sine eigenmodes + one analytic Duhamel source-response column per known source location (unit intensity); source intensities q_m become linear, closed-form-estimable weights with UQ. Unmodeled extra sources used to test hot-spot detection. Engine K=8 (64 modes)+2 src; interface grid 17x17; sigma_Q=5e-3.
- **Result (honest, seed 20260616):**
  - T2: kappa_hat=0.0502, CI95=[0.0472,0.0533], truth in CI. Source intensities true[4,3] -> est[4.56,2.38] (sd~0.5; both truths inside 95% CI but point estimates biased -- sparse-sensor source identifiability is limited; UQ is honest).
  - T1: relative L2 @ t=0.5 = 1.6%; 95% field coverage = 0.963 (UQ well-calibrated AT SCALE -> H2 holds in 2D).
  - T3: drifting-sensor detection 1.0 / FAR 0.043; gated-vs-ungated field error 0.0163 vs 0.0544 (3.3x protection).
  - T4: unknown (unmodeled) hot spot detected (max|z|=32); isolated to within 0.13 of true location.
  - T5: max-temperature risk forecast P(max>u_crit)=1.0 at t=0.6 (decision demo).
  - H3: 40 blocks over T=4.0 -> covariance positive-definite throughout, NO divergence/collapse; final field L2=3.2e-3. cond grows to ~1e7 (high modes' information vanishes under long decay; Tikhonov+sigma_Q keep it invertible) but stays bounded. **H3 (highest-risk hypothesis) SUPPORTED.**
- **Limitations noted:** sparse-sensor source-intensity identifiability is weak (wide posteriors); long-horizon conditioning grows as high-mode information decays (handled by regularization). Both -> manuscript Limitations.
- **Status:** resolved. E2 DoD met (all 5 tasks quantified + UQ; recursion stable over full horizon).

---

### [2026-06-16 09:55] Phase5.* — E3 GENERALITY: 2D composite, variable diffusivity (generic features + PDE rows) -> SCOPE BOUNDARY (honest)
- **Context / goal:** Test whether the closed-form recursive engine GENERALIZES off the PDE-exact eigenbasis to a 2D composite material `d_t u = div(kappa(x,y) grad u)` with spatially variable diffusivity (smooth inclusion at (0.65,0.65) contrast `dkappa`, degraded lower-kappa patch at (0.30,0.35)), using generic space-time tanh random features + row-scaled PDE-residual collocation rows. theta = inclusion contrast `dkappa` (truth 0.06).
- **Decision/method (self-contained driver, shared engine UNTOUCHED):** Truth = variable-coefficient Crank-Nicolson FD solver, flux form with harmonic face averages (61x61, t in [0,0.5]); 16 sparse sensors x 6 times, noise 0.01. Own `Tanh2DSpaceTimeFeatures` (phi=e(x,y)tanh(wx x+wy y+wt(t-t0)+b) with boundary envelope e=16x(1-x)y(1-y) so u=0 on the boundary EXACTLY; exposes d_t, d_x, d_y, laplacian; FD-verified to 1e-10). Variable-coefficient residual `L_theta[phi]=d_t phi - kappa lap phi - (d_x kappa) d_x phi - (d_y kappa) d_y phi`, collocated at 121 interior pts x 3 times/block, column-normalized by per-feature operator norm and whitened by sigma_pde so PDE rows do not dominate sensors. Block loop reused PRIMITIVES only: WLSAssembler + solve_qr (QR posterior), rank1_update (sensor assimilation), propagation._safe_chol for the Phi Sigma Phi^T + sigma_Q^2 I propagated-IC whitening. dkappa calibrated by the prequential one-step-ahead predictive log-likelihood. M=120, 6 blocks. (run_e3.py, smoke_e3.py FD checks, uq_sweep.py 24-cell UQ calibration sweep.)
- **Result (honest, seed 20260616) -> SCOPE BOUNDARY:**
  - **Field reconstruction PARTIAL:** rel_L2 mean over t in {0.1,0.28,0.49} = ~0.06 (< 0.10 target); Linf ~0.08. The posterior MEAN tracks the variable-coefficient field well — the generic-feature + PDE-row path DOES reconstruct the composite field. BUT the UQ is structurally OVERCONFIDENT: a full (lam,sigma_pde,sigma_Q) sweep tops out at ~0.51 95%-coverage (best NLPD driven slightly negative at sigma_Q=5e-2). Coverage saturates ~0.5 because the generic-basis REPRESENTATION error is spatially correlated, not the diagonal Gaussian noise the per-point posterior std can absorb. Unlike E1/E2 (PDE-exact), sigma_Q inflation cannot fully restore field-UQ calibration here.
  - **theta (dkappa) ANTI-IDENTIFIED (the decisive failure):** prequential evidence is STRICTLY MONOTONE DECREASING in dkappa for BOTH sparse (16 sensors) AND dense data (80 sensors x 12 times); dk_hat pegs at the 0.0 boundary in both regimes (dense ll: 682 at dk=0 vs 207 at truth 0.06). Truth (0.06) NOT in CI. So this is NOT data-starvation — it is a structural property of the row-scaled-PDE path.
  - **Conditioning:** block-0 design cond ~3e6 (vs 1.0 for the PDE-exact sine basis in E1); posterior info-sqrt cond ~1e13 (kept PD by Tikhonov+sigma_Q, PD_all=True). Generic features are orders of magnitude worse conditioned than the eigenbasis, as HANDOFF Directive II anticipated.
- **MECHANISM (publishable, for Limitations):** With generic features the linear weights `c` absorb ALL the temporal dynamics, so theta enters ONLY the residual rows — and those have RHS=0, acting as a theta-DEPENDENT REGULARIZER. Raising the inclusion contrast merely stiffens `L_theta[phi]c=0` and monotonically WORSENS the data fit, so the evidence always prefers the smoothest (dkappa=0) model. In the PDE-EXACT path kappa instead enters the feature decay `exp(-kappa lam (t-t0))`, giving it direct predictive leverage and sharp identifiability (E1 kappa CI width 0.002, E2 truth-in-CI). The contrast is the clean scientific point: PDE-CONSISTENT (eigenbasis) features make the PDE parameter identifiable; GENERIC features + residual-penalty rows do not, even with dense data.
- **HONESTY (Directive II):** NOT faked as success. Field-mean accuracy is real and reported; the theta non-identifiability and UQ overconfidence are characterized cleanly WITH EVIDENCE (monotone evidence curves sparse+dense, condition numbers, 24-cell UQ sweep) for the manuscript Limitations / scope statement. Verdict logged as SCOPE_BOUNDARY in metrics.json.
- **Deliverables:** results/e3_composite2d/metrics.json + figures/ (F1 field truth/mean/std snapshots, F2 dkappa identification sparse-vs-dense evidence curves, F3 true-vs-identified kappa map / degraded-region, F4 conditioning over blocks).
- **Status:** resolved. E3 DoD met as an HONEST scope-boundary deliverable: generality of the FIELD-RECONSTRUCTION machinery shown off-eigenbasis (rel_L2~0.06); generality of closed-form PARAMETER IDENTIFICATION does NOT extend to the row-scaled-PDE path (theta anti-identified). Both bound the method's scope for the paper.

---

### [2026-06-16 09:20] Phase6/7 — Baselines + ablations + H1 conditioning (parallel workflow W2)
- **Context/goal:** Head-to-head comparison (Phase 6) + ablation suite (Phase 7) + H1 conditioning study (Phase 2 verification), run on HPC.
- **Result (E1, shared grid, seed 20260616):**
  - **Comparison:** OURS L2=0.0025/cov0.923/NLPD-4.50/0.39s; EnKF L2=0.0037/cov0.979/NLPD-4.39 (genuinely competitive, reported honestly); GP L2=0.060/cov0.995/NLPD-0.49 (physics-agnostic); ordinary RFM L2=0.042/cov0.603/NLPD+5.05 (no UQ). PINN module implemented but run NOT completed this session (Claude session limit) -- flagged honestly, not faked.
  - **Ablations:** removing sigma_Q -> cov 0.106/NLPD 215 (overconfident); wrong kappa -> L2 0.072/FAR 0.30; generic (no PDE-exact) -> L2 0.068/cov 0.067/FAR 0.59; mean-only handoff -> detection 1.0->0.0 (faults invisible without covariance propagation); diagonal~full for pointwise prediction (honest non-universal). Each of sigma_Q/calibration/PDE-exact/cov-propagation is individually decisive.
  - **Conditioning (H1):** PDE-exact cond=1.00 at all M; generic naive 2.7e2->2.7e7; generic row-scaled 2.7e2->1e6. Row-scaling helps ~1-2 orders but PDE-exact decisively better. H1 supported.
- **Decision:** wrote master_table.md + ablation_table.md myself (the workflow synthesis agent hit the session limit). Integrated all three tables into the manuscript (results.tex). 
- **Status:** resolved (Phase 6 mostly: 3/4 baselines done, PINN pending compute; Phase 7 done). HPC SSH went unreachable mid-integration (transient) -- recompile deferred until it recovers; all data already pulled local.

---

### [2026-06-18] Phase6 (cont.) — Inverse-PINN baseline COMPLETED + integrated; paper recompiled locally
- **Context/goal:** Phase 6 left the inverse-PINN run incomplete (Claude session limit); the manuscript honestly flagged it "pending". The HPC run had actually finished (`results/comparison/pinn.json`, 2026-06-16 10:18) but was never pulled back or integrated.
- **Action:** New authoring machine (`F:\zoom\vsProject\Digital Twin`, key `~/.ssh/hpccube_key`); fixed `_tools/dze_env.sh` `DZE_KEY`/`DZE_LOCAL` (now `${VAR:-default}` overridable) + hardened SSH opts (IdentitiesOnly/publickey/BatchMode to avoid IP rate-limiting). Single SSH to pull `pinn.json`; filled the real PINN row into Table `tab:compare` (results.tex) and `master_table.md`, rewrote the honest paragraph, recompiled `main.pdf` LOCALLY (TeXLive 2020).
- **PINN result (E1, seed 20260616, honest):** kappa_hat=0.0505 (truth 0.05); L2=0.0026, Linf=0.0051 (matches OURS 0.0025/0.0053); coverage95=1.00, NLPD=-3.65; runtime=3154.6 s (4-member deep ensemble, width 64/depth 3, 18000 Adam + 500 L-BFGS, 16 threads).
- **Reading (no spin):** PINN matches our field accuracy and recovers kappa, but at ~8000x our 0.39 s closed-form update and with over-conservative ensemble UQ (cov 1.00, NLPD -3.65 worse than our -4.50). Strengthens the cost/UQ argument.
- **Result/consequence:** `paper/main.pdf` recompiled clean (13 pp, no undefined refs/citations). Phase 6 now 4/4 baselines done.
- **Status:** resolved. **OPEN before submission:** refs.bib citation verification (the 2025-2026 arXiv ids flagged in Phase 1) still pending.

---

### [2026-06-18] Phase 9 (cont.) — Red-team checklist closed: multi-seed (R6), sigma_Q selection/eval (R5), E2 UQ figures (R7), citation audit (R10)
- **Context/goal:** Close the remaining submission blockers from `paper/review/redteam.md`.
- **R6 multi-seed (NSEED=10, seeds 20260616--25, HPC, 4-thread):** wrote `experiments/e2_chip2d/multiseed_e2.py` (mirrors `multiseed_e1.py`; reuses `run_e2` helpers; skips the expensive H3/T5). A matplotlib-stubbed local N=1 smoke reproduced the known E2 single-seed numbers, then N=10 ran on the HPC.
  - E1: kappa_hat 0.0501+/-0.0006; coverage 0.961+/-0.068; NLPD -4.68+/-0.33; detect 1.0; FAR 0.0; gate ratio 15.1+/-8.2; truth-in-CI 9/10.
  - E2: kappa_hat 0.0493+/-0.0010; coverage 0.939+/-0.024; NLPD -4.58+/-0.09; detect 1.0; FAR 0.054+/-0.015; gate ratio 2.1+/-1.4; truth-in-CI 10/10.
  - Honest: one E1 seed's kappa CI missed truth (9/10); the gate ratio is the most seed-variable metric (reported with its large std, not a cherry-picked value). Table `tab:multiseed` added to results.tex.
- **R5 sigma_Q selection vs evaluation:** paragraph added stating sigma_Q is selected by prequential/NLPD on commissioning data and coverage reported on the disjoint online phase. Mechanism (from `sigmaQ_sweep.json`): sensor innovations stay near-white (z-std ~1.1) across a wide sigma_Q range because s^2 is floored by measurement noise, while FIELD coverage is sigma_Q-sensitive (0.37 at 1e-3 -> calibrated at 5e-3); so NLPD (not innovation whiteness) is the right selector. The multi-seed coverage doubles as a held-out estimate (sigma_Q fixed, noise re-drawn). No new experiment needed.
- **R7 E2 UQ figures:** added reliability-diagram + innovation-histogram capture to `run_e2.py` (`F8_reliability.png`, `F9_innovation_hist.png` in the e2 figdir) and figure `fig:e2rel` to results.tex. NB filenames collide with E1's F8/F9 under `\graphicspath`, so the manuscript references them by EXPLICIT relative path.
- **R10 citation audit:** verified all 42 `refs.bib` entries against real sources (subagent web check + my own arXiv WebFetch spot-checks). No fully fabricated arXiv IDs, but 6 entries had wrong author/title metadata grafted onto real IDs and 1 was non-existent:
  - REPLACED `torzoni2024shmtwin` -> the real paper at arXiv:2308.01445 (Torzoni, Tezzele, Mariani, Manzoni, Willcox, "A Digital Twin Framework for Civil Engineering Structures", CMAME 2024).
  - FIXED authors: `koselm2015` (Nobrega & Oliveira, not Hossain; pp 101--110), `chen2025dtinvmap` (Kessels/Fey/van de Wouw), `berman2026filteredng` (Ning & Peherstorfer, not Berman/Blickhan); FIXED title `or2025gatedinnovationbias` ("Selection-Induced Contraction of Innovation Statistics in Gated Kalman Filters"); FIXED `grewal2015adaptivekf` (clean Grewal & Andrews textbook; dropped misattributed arXiv 2103.10475). Keys kept to avoid breaking references; legacy-key notes added in refs.bib.
  - Of these, only `koselm2015` is cited in the COMPILED paper (introduction.tex); the rest live in the `.md` ledgers.
- **Result:** `paper/main.pdf` recompiled LOCALLY (TeXLive 2020), **14 pp, clean** (no undefined refs/citations, no missing figures, no bibtex errors). Red-team items R3, R5, R6, R7, R10 all addressed.
- **Status:** resolved. **R11 also closed:** the reproducibility statement now lists the interface-node counts (E1 $2M{+}1=25$; E2 $17\times17=289$), $M$ (12 / 66), $\lambda$, the gate, and the prequential $\sigma_Q$-selection procedure. Remaining red-team items are R4/R8/R9 framing (already in text, keep as-is). Paper is submission-ready pending a co-author read; the only optional extension is a PINN baseline on E2 (E1 is done).

---

### [2026-06-18] Phase 6 (cont.) — Inverse-PINN baseline on E2 (red-team R3 "ideally E2") COMPLETED
- **Context/goal:** Close the optional half of R3 (PINN on E2). Built a 2D inverse-PINN matching our E2 unknowns ($\kp$ + two source intensities).
- **Code:** `src/rfmdt/baselines/pinn2d.py` (`InversePINN2D`/`PINN2DEnsemble`: hard Dirichlet $x(1-x)y(1-y)$, trainable $\kp=\mathrm{softplus}$, trainable source intensities $q_m=\mathrm{softplus}$, PDE+IC+data losses, deep-ensemble UQ), driver `experiments/comparison/run_pinn_e2.py`, `experiments/comparison/pinn_e2.slurm`. Reproduces run_e2.py's first-rng-draw clean sensor stream (120 obs). numpy physics check: IC vs field(t=0) diff 1e-16; login-node smoke (adam 50, ens 1) OK; then full sbatch on compute node b02b2n07 (16 CPU, job 6693797, ~52 min).
- **Result (E2, seed 20260616, honest):** kappa_hat=0.04903 (truth 0.05); sources [3.90, 3.00] (truth [4,3]); rel_L2@0.5=0.70%; L2=0.0021; coverage95=1.00; NLPD=-3.66; runtime 3093.8 s (4-member ensemble, 15000 Adam + 400 LBFGS, 16 threads).
- **Honest reading (Directive II):** the offline PINN is MORE accurate than our method here -- better field rel_L2 (0.70% vs 1.6%) and better source recovery ([3.90,3.00] vs our [4.56,2.38]). Reported as such. Our advantage is computational form + role: closed-form second-scale ensemble-free update (vs ~3100 s non-convex training), calibrated UQ (ours 0.963/-4.74 vs PINN's over-conservative 1.00/-3.66), and recursive online assimilation + single-innovation monitoring/gating the batch PINN does not provide. Added a `\paragraph{Inverse-PINN comparison}` to the results.tex E2 section.
- **SSH discipline:** a 3-connection burst (up+sbatch+squeue) tripped the server's connection-rate limiter ("Connection closed"); backed off and switched to a single held connection polling squeue server-side. Result JSON written locally from the captured run output (no extra pull).
- **Status:** resolved. R3 now fully done (E1 + E2 PINN). Paper recompiles clean (14 pp).
