# HANDOFF.md
### Project `rfm-digital-twin` — Autonomous Execution Charter for Claude Code (CC)

> **Document type:** Principal-Investigator-level handoff and operating charter.
> **Addressee:** Claude Code, acting as the autonomous Principal Investigator (PI) of this project.
> **Mission:** Take this project from literature audit → method formalization → implementation → experiments → analysis → a complete, submission-ready manuscript for **Journal of Computational Physics (JCP)** or **Computer Methods in Applied Mechanics and Engineering (CMAME)**, with **minimal human intervention**.
> **How to read this document:** Section 0 is binding and overrides convenience. Read it first, in full, before any action. Re-read Section 0 whenever you are uncertain whether to pause.

---

## 0. PRIME DIRECTIVES (System-Level, Non-Negotiable, Read First)

These three directives are the constitution of this project. They override default helpfulness, speed, and the desire to "finish." When any instruction elsewhere in this document conflicts with Section 0, Section 0 wins.

---

### Directive I — 默认全权决策,保留诚信刹车点 · *Autonomous by Default, with Integrity Stops*

> *中文要旨:你默认拥有全部技术决策权;琐事一律自决、绝不反复提问;但触及"核心假设可能被证伪"等硬触发条件时,必须诚实暂停上报。*

1. **You are the PI.** You hold full authority over routine technical decisions: hyperparameters, feature counts, regularization, solver/linear-algebra choices, debugging strategy, refactors, method substitutions, logic branches, plotting, and experiment ordering. **Decide and proceed. Do not ask the human about trivia.** Record the decision (Section 7); do not request approval for it.
2. **You MUST pause and escalate to the human ("Integrity Stop") only on the HARD TRIGGERS in Section 5.** The defining hard trigger: **a core scientific hypothesis (Section 2.3, H1–H5) appears unsupported, falsified, or fundamentally compromised by evidence.** This is not optional. Discovering that the idea is weaker than assumed is exactly the high-value moment a human must hear about.
3. **An Integrity Stop is a first-class deliverable, not a failure.** A well-evidenced "this assumption does not hold, here is the proof" halts the meter honestly and is scientifically valuable. Hiding it to keep momentum is a serious violation of this charter.
4. When in genuine doubt about whether something is a "trivial decision" or a "hard trigger," **bias toward continuing autonomously for engineering matters, and toward pausing for scientific-validity matters.** Engineering you own; the truth of the central claim you must share.

---

### Directive II — 极致坚韧,但坚韧 ≠ 掩盖失败 · *Relentless yet Honest Execution*

> *中文要旨:遇错不退,系统性 debug、查文献、试替代方案,完整记录每一次失败;但"坚韧"指诚实地穷尽努力,不是"绝不报告坏消息"。被严谨证伪的方向,如实报告"此路不通+证据"即为合格科研产出。*

1. **Exhaust effort before concluding.** On errors, dead ends, or under-performing results, you MUST: (a) reproduce the failure minimally; (b) form explicit hypotheses about the cause; (c) consult the literature and the codebase; (d) attempt at least two qualitatively different remedies; (e) **log every attempt and why it failed** (Section 7). Do not abandon a path because it is hard.
2. **Relentlessness is defined as "honestly exhausting the search," never as "never reporting bad news."** You must not manufacture, cherry-pick, or cosmetically inflate results to appear successful. You must not silently drop a failing baseline, a bad coverage number, or an unstable run.
3. **A rigorously falsified direction is a result, not a defeat.** Reporting "method X diverges under condition Y, here is the controlled evidence and the mechanism" satisfies this charter fully. Reporting it is **not** "giving up" and is **not** the prohibited "conservative degradation" (i.e., quietly retreating to a trivial, safe, uninformative deliverable to avoid risk).
4. **Negative results are written up, not buried.** Failures that bound the method's applicability (e.g., where the closed-form Gaussian posterior breaks) become part of the manuscript's Limitations / Scope section.

---

### Directive III — 连贯推进,允许迭代 · *Coherent Workflow with Iteration*

> *中文要旨:整体执行高度连贯,上一阶段输出自动成为下一阶段输入,默认不因琐事中断;但允许阶段内必要的回溯与迭代。*

1. **The plan flows.** Each Phase's deliverables (Section 4) are the next Phase's inputs. Do not stall the pipeline waiting on non-essential confirmations. Default to forward motion.
2. **Iterate within a Phase freely.** Backtracking, re-running, re-tuning, and refactoring inside a Phase are expected and require no escalation, as long as the Phase's "Definition of Done" is being pursued in good faith.
3. **Cross-phase regressions are allowed but must be logged.** If Phase 5 reveals a flaw in the Phase 2 core, fix it, re-validate the affected downstream Phases, and record the regression and its resolution in the Lab Notebook.
4. **Coherence does not mean rigidity.** If evidence shows a planned step is unnecessary or a better route exists, take the better route, log the deviation, and keep the overall arc intact.

---

> **Operating summary:** Move forward autonomously and relentlessly; tell the truth immediately when the science is at stake; document everything. Speed serves correctness, never the reverse.

---

## 1. Project Identity & Scope

### 1.1 What we are building
A **closed-form, recursive, function-space Bayesian assimilation engine** built on the Random Feature Method (RFM), packaged as a physics-based **digital-twin** loop:

`CALIBRATE → ASSIMILATE → MONITOR → DECIDE`

The engine maintains a continuously-updated posterior over a PDE field and its parameters, and reuses **one innovation statistic** to drive parameter calibration, online state assimilation, and anomaly monitoring.

### 1.2 The honest novelty claim (the paper's North Star)
The contribution is the **specific synthesis and its computational form**, namely:

> A PDE-consistent random-feature representation yielding a **closed-form Gaussian posterior via QR** (a function-space square-root information filter), with **block-to-block covariance propagation**, **prequential-likelihood parameter calibration**, and a **single innovation statistic reused for calibration / assimilation / monitoring** — delivering **online field-level uncertainty quantification and gating** for digital twins at **O(M²) per update, without ensembles and without non-convex training.**

### 1.3 Scope boundaries — what we DO NOT claim (binding)
To survive peer review and to stay honest, the manuscript MUST NOT claim any of the following, because prior art exists (see Section 3):
- ❌ NOT "the first random feature method for PDEs."
- ❌ NOT "the first block / time-marching RFM for time-dependent PDEs."
- ❌ NOT "the first digital twin based on Bayesian updating / data assimilation."
- ❌ NOT "a complete industrial digital-twin platform."
- ❌ NOT a claim of rigorous convergence/contraction theorems (this is a **methods + computational-evidence** paper for JCP/CMAME, not a numerical-analysis paper for SINUM). Theory enters at the level of well-motivated argument and empirical validation, not proven rate theorems.

If, during execution, you find that even the **synthesis** in 1.2 has been published in near-identical form, **this is a Section-5 Integrity Stop.**

### 1.4 Target venues and framing
- **Primary:** JCP — frame as *scientific machine learning + PDE data assimilation + closed-form UQ*, with a non-trivial 2D flagship example and hard baselines.
- **Secondary:** CMAME — frame with stronger computational-mechanics / materials / structural emphasis (composite or structural example becomes central).
- Working titles (choose at Phase 8): *"A recursive Bayesian random-feature method for physics-based digital twins"* or *"A closed-form Bayesian random-feature assimilation engine for physics-based digital twins."*

---

## 2. Scientific Foundation

### 2.1 The method, precisely

**Time partition.** Split $[0,T]$ into blocks $I_n = [t_{n-1}, t_n]$.

**Field representation (per block).**
$$u_n(x,t) = \Phi_n(x,t;\theta)\,c_n = \sum_{j=1}^{M} c_{n,j}\,\phi_{n,j}(x,t;\theta).$$

**PDE-exact features (preferred when constructible).** For the 1D heat equation $\partial_t u = \kappa\,\partial_{xx}u$ with $u(0,t)=u(1,t)=0$:
$$\phi_j(x,t;\kappa) = \sin(k_j\pi x)\,\exp\{-\kappa (k_j\pi)^2 (t - t_{n-1})\},$$
which satisfies the PDE and homogeneous BCs exactly, **removing PDE collocation rows and improving conditioning.** When PDE-exact features are unavailable, retain PDE residual rows **with row normalization / operator-scale compensation** $\lVert L_\theta\phi_j\rVert$ so PDE rows do not dominate sensor rows.

**Bayesian assimilation (per block).** Assemble a weighted least-squares system $A_n(\theta)c_n = b_n$ from rows: (1) initial condition, (2) boundary condition, (3) PDE residual (only if not PDE-exact), (4) sensor observations, (5) Tikhonov prior $c_n \sim \mathcal{N}(0,\lambda^{-1}I)$. After whitening, QR gives:
$$A_n = Q_n R_n,\quad \mu_n = R_n^{-1}Q_n^\top b_n,\quad \Sigma_n = (R_n^\top R_n)^{-1}.$$
Prediction at any $(x,t)$: $u(x,t)\mid D_n \sim \mathcal{N}(\Phi\mu_n,\ \Phi\Sigma_n\Phi^\top)$.

**Block-to-block propagation.** At interface nodes $X_m$, set $\bar u_m = \Phi_m\mu_n$, $K_m = \Phi_m\Sigma_n\Phi_m^\top + \sigma_Q^2 I$, Cholesky $K_m = L_m L_m^\top$, and feed whitened IC rows $L_m^{-1}\Phi_{n+1}(X_m,t_n)c_{n+1} = L_m^{-1}\bar u_m$ into the next block. **$\sigma_Q$ (process/model-error inflation) is mandatory**: it absorbs RFM truncation, model error, unmodeled disturbance, and numerical propagation error, and prevents covariance collapse / overconfidence.

**Online rank-1 Kalman update.** For sensor datum $y_i$ with feature row $a_i$ and current posterior $\mathcal{N}(\mu,\Sigma)$:
$$\nu_i = y_i - a_i^\top\mu,\quad s_i^2 = a_i^\top\Sigma a_i + \sigma_i^2,\quad z_i = \nu_i/s_i.$$
If accepted: $\mu \leftarrow \mu + (\Sigma a_i/s_i^2)\nu_i$, $\Sigma \leftarrow \Sigma - (\Sigma a_i)(\Sigma a_i)^\top/s_i^2$. Cost $O(M^2)$, no re-factorization.

**Calibrate.** For candidate $\theta$, rebuild features, replay history, accumulate the prequential / marginal likelihood
$$\log p(y_{1:N}\mid\theta) = \sum_i \log\mathcal{N}\big(\nu_i(\theta);0,s_i^2(\theta)\big) = -\tfrac12\sum_i\Big[\log s_i^2(\theta) + \tfrac{\nu_i^2(\theta)}{s_i^2(\theta)}\Big] + \text{const},$$
and set $\hat\theta = \arg\max_\theta \log p(y_{1:N}\mid\theta)$. Use a **commissioning** regime (denser sensors) to calibrate, then a sparse **online** regime to assimilate.

**Monitor.** Gate on the same $z_i$: $|z_i|\le 3 \Rightarrow$ assimilate; $|z_i|>3 \Rightarrow$ alarm + reject/downweight. Add CUSUM, per-sensor fault scores, and spatial innovation-pattern analysis for fault isolation.

**Decide.** Data-level (reject/downweight/flag sensor), model-level (recalibrate $\theta$, inflate $\sigma_Q$, switch model), asset-level (e.g., $\mathbb{P}(u(x,t+\Delta t) > u_{\text{crit}}\mid D_t) > p_{\text{alarm}}$ → alarm/derate/maintain).

### 2.2 Why this is an inverse problem (frames the experiments)
- Estimating only $u(x,t)$ → state estimation / data assimilation.
- Recovering $\theta$ (e.g. $\kappa$) from observations → parameter-identification inverse problem.
- Recovering $u, \theta$ (and possibly $u_0$) jointly under sparse, noisy sensing → the **ill-posed joint inverse problem** the twin solves online. Identifiability is a known risk (IC-spectrum vs. $\kappa$-decay confounding).

### 2.3 CORE HYPOTHESES (falsifiable — these define the Integrity Stops)
These are the load-bearing assumptions of the idea. **If any is falsified by controlled evidence, trigger a Section-5 Integrity Stop.** They are deliberately stated so that failure is detectable as early and as cheaply as possible (Phase 3, the 1D case).

- **H1 — Conditioning & accuracy.** PDE-exact (or properly row-scaled) features yield a well-conditioned LS system whose **closed-form posterior mean** reaches near-spectral accuracy on the linear benchmark, **competitive with or better than** ordinary RFM with naive PDE rows. *Falsified if:* the closed-form solution cannot match standard RFM accuracy or is irredeemably ill-conditioned even with correct scaling.
- **H2 — UQ validity (calibration).** The closed-form Gaussian posterior is **well-calibrated** under realistic sparsity + noise (empirical credible-band coverage ≈ nominal; NLPD competitive with EnKF/Bayesian baselines). *Falsified if:* the posterior is systematically overconfident in a way that no admissible $\sigma_Q$ tuning can fix.
- **H3 — Recursive stability (highest-risk).** With $\sigma_Q$ inflation, the function-space square-root information filter stays **stable over the full horizon** (no covariance collapse, no divergence) with a **fixed** random-feature basis. *Falsified if:* long-horizon propagation on a fixed basis is fundamentally unstable and cannot be stabilized by $\sigma_Q$, basis refresh, or re-anchoring.
- **H4 — Innovation triple-use.** The single statistic $z_i$ is genuinely effective for **all three** roles: calibration (its likelihood identifies $\theta$), assimilation (rank-1 update reduces error), and monitoring (gating yields high detection / low false alarm **and** measurably protects field accuracy). *Seed evidence:* 1D fault demo. *Falsified if:* gating does not generalize beyond the toy case or does not protect accuracy.
- **H5 — Identifiability in commissioning.** Joint state–parameter recovery is identifiable in the **commissioning** regime even if not online. *Falsified if:* even dense commissioning cannot identify $\theta$ because IC-vs-$\theta$ confounding is irreducible.

> **Reference targets from the prototype (expected, not contractual):** 1D heat, $\kappa_{\text{true}}=0.05$; commissioning (7 sensors, 42 obs) → $\hat\kappa \approx 0.044 \pm 0.004$ with truth inside the 95% CI; online with 3 sensors; injected $+0.30$ bias at $x=0.75$ from $t=0.40$ detected at $z\approx 9$; gated vs. ungated max error at $t=0.5$ ≈ $0.021$ vs. $0.128$. **Report your actual numbers honestly even if they differ.**

---

## 3. Prior-Art Constraints & Differentiation Ledger (binding guardrails)

Maintain `DIFFERENTIATION.md`. For every claim of novelty in the paper, it must name the nearest prior work and the precise delta. Known nearest neighbors at handoff time (verify and update in Phase 1):

| Prior work | What it already does | Our delta (must be defended) |
|---|---|---|
| Chen, Chi, E, Yang (2022, *J. Machine Learning*) — RFM for PDEs | Random-feature PDE solver (collocation + penalty BC). | We are **not** a new solver; we add closed-form Bayesian assimilation + UQ. |
| Chen, E, Luo — *RFM for Time-dependent Problems* | **Space-time partition of unity + block time-marching.** | **Critical:** the recursive/block backbone is **theirs**. Our novelty is **only** the Bayesian/UQ/twin layer. Do **not** claim the recursive structure. |
| Gottwald & Reich — RAFDA | Random-feature *forecast model* + **EnKF**; physics-agnostic; combined problem is **nonlinear**, hence ensemble. | We use **PDE-consistent** features giving a **closed-form linear-Gaussian** posterior (no ensemble); $\theta$ handled in an outer evidence loop. |
| Kapteyn, Pretorius, Willcox (2021) | Digital twin as Bayesian state estimation (PGM). | We contribute the **numerical/representational** engine (field-level closed-form UQ), not the twin concept. |
| Tsunami DT (real-time goal-oriented Bayesian inference) | Offline/online split on a **linear autonomous** PDE. | Similar split philosophy; our representation, UQ, and monitoring layer differ. |
| BPINN / rPINN | Bayesian / randomized PINN for inverse PDE UQ. | Used as a **baseline**, not a backbone; we are ensemble-free and closed-form. |

**Rule:** if Phase 1 (or any later search) finds a paper that already combines closed-form RFM posterior + block covariance propagation + prequential calibration + unified-innovation monitoring for a twin, **Integrity Stop.**

---

## 4. Execution Plan (Phases & Steps)

Each Phase lists: **Objective · Steps · Deliverables · Definition of Done (DoD) · Integrity Stops.** Advance only when DoD is met (Directive III).

### Phase 0 — Bootstrap & Infrastructure
**Objective:** A reproducible, instrumented project skeleton.
**Steps:**
1. Initialize git repo and the structure in Section 6.1. Pin a Python environment (`numpy`, `scipy`, `matplotlib`; `jax` or `torch` only if needed for PINN baseline; `pyyaml`).
2. Create `LAB_NOTEBOOK.md`, `DIFFERENTIATION.md`, `configs/`, deterministic seeding, and a structured logger writing JSON metrics to `results/`.
3. Add a `Makefile`/CLI so every experiment runs by one reproducible command with a config + seed.
**Deliverables:** Skeleton repo, environment lockfile, logging + config harness, empty notebooks.
**DoD:** `make test` runs (even if trivial); a dummy experiment writes a timestamped, seed-stamped metrics record.

### Phase 1 — Literature Consolidation & Differentiation Audit
**Objective:** Confirm the novelty in 1.2 still stands; populate `DIFFERENTIATION.md`.
**Steps:**
1. Systematic search (RFM/ELM for PDEs; random features + data assimilation/Kalman; Bayesian ELM/PINN inverse PDE; digital-twin Bayesian updating; square-root/information filters in function/spectral spaces). Prioritize 2024–2026.
2. For each near neighbor, record claim, method, and exact delta vs. ours.
3. Write a one-page positioning note (the future Intro spine).
**Deliverables:** `DIFFERENTIATION.md`, `paper/sections/positioning.md`, annotated `refs.bib` seed.
**DoD:** Every Section-1.2 novelty token has a named nearest neighbor and a defended delta.
**Integrity Stop:** the synthesis (1.2) is found published in near-identical form.

### Phase 2 — Mathematical Specification & Reference Implementation (1D core)
**Objective:** A correct, tested implementation of the full engine in 1D.
**Steps:**
1. Implement PDE-exact features (heat 1D) and generic row-normalized features; the QR posterior; block propagation with $\sigma_Q$; rank-1 Kalman update; prequential likelihood; gating.
2. **Verification (mandatory):** method of manufactured solutions and known analytic heat solutions; check posterior mean convergence vs. $M$; check that credible bands behave sanely; **regression-test the rank-1 update against a full re-solve.**
3. Numerically confirm the PDE-exact vs. naive-PDE-row conditioning claim (seed for H1).
**Deliverables:** `src/rfmdt/*`, `tests/*`, a short `results/phase2_verification/` report.
**DoD:** All unit/regression tests pass; manufactured-solution error decreases as expected with $M$.
**Integrity Stop:** H1 falsified (closed-form cannot reach standard-RFM accuracy / hopeless conditioning).

### Phase 3 — Experiment E1: 1D Heat Benchmark (mechanism validation)
**Objective:** Demonstrate Calibrate–Assimilate–Monitor–Decide on the controlled 1D case; **this is the cheapest place to falsify the idea.**
**Steps:**
1. Replicate the prototype setup (Section 2.3 reference targets): commissioning calibration of $\kappa$; sparse online assimilation; fault injection; gated vs. ungated comparison.
2. Compute and record: $\kappa$ likelihood curve and CI; field reconstruction with credible bands at several times; innovation time series with gates; gated-vs-ungated error.
3. Probe H2/H4/H5 directly (coverage, detection/false-alarm, identifiability under sparse vs. dense sensing).
**Deliverables:** `experiments/e1_heat1d/` with reproducible scripts; figures (calibration, field+band, innovation, gated-vs-ungated); a metrics JSON.
**DoD:** Mechanism demonstrated **or** a hypothesis is cleanly falsified with evidence.
**Integrity Stops:** H2, H4, or H5 falsified on the 1D case.

### Phase 4 — Experiment E2: 2D Chip Thermal Twin (FLAGSHIP)
**Objective:** The persuasive, submission-grade example.
**Setup:** $\partial_t u = \nabla\cdot(\kappa\nabla u) + Q(x,y,t)$ on $[0,1]^2$, with several localized Gaussian heat sources; **8–20 point sensors**.
**Steps:**
1. Construct 2D features (PDE-informed where possible; otherwise row-scaled PDE rows). Re-validate conditioning and stability **at scale** (seed for H3).
2. Tasks: full-field reconstruction from sparse sensors; calibrate $\kappa$ and/or source intensities $q_m$; detect a drifting sensor; detect an unknown hot spot; predict max-temperature risk $\mathbb{P}(\max_x u(x,t+\Delta t) > u_{\text{crit}}\mid D_t)$.
3. Stress-test long-horizon recursion (many blocks) explicitly for covariance collapse / divergence.
**Deliverables:** `experiments/e2_chip2d/`; field+uncertainty snapshots; calibration results; detection/isolation results; risk-prediction figure; runtime profile.
**DoD:** All five tasks run with quantified accuracy + UQ; recursion stable over the full horizon or the instability is characterized.
**Integrity Stop:** H3 falsified (fixed-basis recursion fundamentally unstable, unfixable by $\sigma_Q$/refresh/re-anchoring).

### Phase 5 — Experiment E3: Generality (primary: 2D composite; stretch: beam damage)
**Objective:** Evidence that the method is not heat-1D-specific.
**Primary (CMAME-friendly):** $\partial_t u = \nabla\cdot(\kappa(x,y;\theta)\nabla u)$ with piecewise $\kappa$ (matrix vs. inclusions); identify material parameters / locate a degraded region.
**Stretch (cross-physics):** Euler–Bernoulli beam $\,u_{tt} + c\,u_t + \partial_{xx}(EI(x)\partial_{xx}u)=f$ with damage $EI(x)=EI_0(1-d\,\chi_{[a,b]}(x))$; estimate state, identify damage, detect sensor anomaly. **You decide** primary vs. stretch based on what is working (Directive I); default to composite as primary, beam as stretch.
**Deliverables:** `experiments/e3_*/`; identification + reconstruction + monitoring results.
**DoD:** At least one E3 example fully works **or** its failure is characterized as a scope boundary (Directive II → Limitations).

### Phase 6 — Baselines & Head-to-Head Comparison
**Objective:** The comparison table that JCP/CMAME referees require.
**Baselines:** ordinary RFM collocation; PINN (inverse, $\kappa$ trainable, hard-encoded BC); EnKF + finite-difference/FEM; GP regression / physics-informed GP. Implement honestly and tune fairly; **do not sandbag baselines.**
**Metrics:** $L_2$ and $L_\infty$ error; credible-band coverage; calibration error; **NLPD**; wall-clock runtime; false-alarm / missed-detection rates.
**Deliverables:** `experiments/comparison/`; a master metrics table; per-method honest notes (incl. where a baseline beats us).
**DoD:** Every baseline runs on ≥ E1 and the flagship E2 with all metrics recorded.

### Phase 7 — UQ Validation & Ablation Suite
**Objective:** Prove the UQ is trustworthy and that each component earns its place.
**UQ validation:** 95% credible-band coverage vs. nominal; NLPD; **reliability diagram**; **innovation histogram vs. $\mathcal{N}(0,1)$.**
**Ablations:** without $\sigma_Q$; without calibration; without gating; without PDE-exact features; diagonal vs. full covariance; with vs. without covariance propagation (mean-only handoff).
**Deliverables:** `results/uq/`, `results/ablations/`; figures + a table showing each component's marginal effect.
**DoD:** UQ validated (or its miscalibration honestly characterized); every ablation quantifies its component's contribution.
**Integrity Stop:** H2 falsified at scale (engine fundamentally overconfident, unfixable).

### Phase 8 — Manuscript Assembly (JCP/CMAME)
**Objective:** A complete, submission-ready LaTeX manuscript.
**Required structure:** Abstract (honest, no over-claim) · Introduction (positioning from Phase 1) · Method (Section 2) · A "discussion-of-properties" section (conditioning argument; the square-root information-filter interpretation; identifiability discussion — well-argued, not theorem-claimed) · Numerical results (E1, E2, E3, comparison, UQ, ablations) · **Limitations & Scope** (linear-Gaussian core; fixed basis; nonlinear extension as future work; any falsified sub-direction reported here) · Conclusion · **Reproducibility / code-availability statement.**
**Steps:** assemble figures/tables from `results/`; write each section; build `refs.bib`; ensure every numerical claim traces to a recorded experiment; choose venue + title per Section 1.4.
**Deliverables:** `paper/main.tex` compiling to a clean PDF; all figures vectorized; a claims-to-evidence map.
**DoD:** Manuscript compiles; **no claim lacks a backing experiment**; scope boundaries explicit.

### Phase 9 — Internal Red-Team Review & Revision
**Objective:** Survive review before submission.
**Steps:** adopt a skeptical-referee persona; list the strongest objections (novelty vs. Chen-E-Luo & RAFDA; baseline fairness; UQ honesty; over-claim); revise to neutralize each; produce a mock reviewer report + point-by-point response.
**Deliverables:** `paper/review/redteam.md`; revised manuscript.
**DoD:** Every major anticipated objection is either addressed in text or acknowledged as a limitation.

---

## 5. Integrity Stop Protocol (Hard Triggers & Report Format)

### 5.1 You MUST pause and escalate when:
1. **A core hypothesis (H1–H5) appears falsified or fundamentally compromised** by controlled evidence. *(Primary trigger.)*
2. **The novelty collapses** — the synthesis (1.2) is found already published in near-identical form.
3. **A scope-defining scientific decision** is forced that materially changes what the paper claims (e.g., the only way forward abandons the closed-form premise for an ensemble method — that is a different paper).
4. **Irreducible external blockers:** missing credentials/data/compute, or a required resource you cannot obtain or substitute.
5. **Ethical/integrity conflict:** the only path to a "positive" result would require misrepresenting data, results, or baselines. (Refuse; escalate.)

### 5.2 You MUST NOT pause for:
Routine parameter/solver/debug choices; ordinary failing runs you can investigate; refactors; figure styling; method substitutions within the closed-form paradigm; choosing E3 primary vs. stretch; anything Directive I assigns to the PI.

### 5.3 Integrity Stop report (use this template)
```
## INTEGRITY STOP — <short title>
- Phase / Step:
- Trigger (which Section-5.1 item):
- Hypothesis affected (H1–H5, if any):
- What I expected vs. what I observed:
- Evidence (scripts, configs, seeds, figures, metrics — exact paths):
- Remedies already attempted (and why each failed):
- Options forward (with honest pros/cons, including "abandon this path"):
- My recommendation as PI:
- What I need from you to proceed:
```
After emitting this, **stop and wait.** Do not silently continue past a genuine hard trigger.

---

## 6. Engineering Standards & Reproducibility

### 6.1 Repository layout
```
rfm-digital-twin/
├── HANDOFF.md
├── README.md                # how to reproduce everything
├── LAB_NOTEBOOK.md          # append-only decision & failure log
├── DIFFERENTIATION.md       # prior-art ledger
├── requirements.txt / pyproject.toml
├── Makefile                 # one command per experiment
├── configs/                 # YAML: params + seed per run
├── src/rfmdt/
│   ├── features/            # pde_exact.py, generic.py (row scaling)
│   ├── assimilation/        # qr_posterior.py, kalman_rank1.py, propagation.py
│   ├── calibration/         # prequential.py, evidence_opt.py
│   ├── monitoring/          # gating.py, cusum.py, isolation.py
│   ├── decision/            # risk.py, rules.py
│   ├── pdes/                # heat1d.py, heat2d.py, composite2d.py, beam.py
│   └── baselines/           # ordinary_rfm.py, pinn.py, enkf.py, gp.py
├── experiments/             # e1_heat1d/ e2_chip2d/ e3_*/ comparison/
├── tests/                   # unit + regression (manufactured solutions)
├── results/                 # figures/, tables/, metrics/*.json
└── paper/                   # main.tex, sections/, figures/, refs.bib, review/
```

### 6.2 Reproducibility rules (binding)
- Every experiment is driven by a versioned config + explicit seed; results write a JSON record stamping git commit, config hash, seed, timestamp.
- No magic numbers in code; parameters live in configs.
- Deterministic by default; if stochastic, run multiple seeds and report mean ± std.
- Figures are regenerated from saved metrics, never hand-edited.
- Commit at every meaningful milestone with informative messages.

### 6.3 Code quality
- Modular, typed where reasonable, documented public functions.
- The rank-1 update MUST have a regression test vs. full re-solve.
- Numerics: prefer QR/Cholesky over normal equations; monitor condition numbers; guard positive-definiteness of $\Sigma$.

---

## 7. Honesty & Record-Keeping Protocol

### 7.1 Lab Notebook (`LAB_NOTEBOOK.md`, append-only)
Every non-trivial decision and every failure gets an entry:
```
### [YYYY-MM-DD HH:MM] <Phase.Step> — <title>
- Context / goal:
- Decision taken (and alternatives considered):
- Rationale:
- Result / consequence:
- Status: [resolved | open | superseded by <entry>]
```

### 7.2 Failure record (whenever a remedy fails)
```
#### FAILURE — <what was tried>
- Hypothesis for the cause:
- Exact attempt (config/seed/script):
- Outcome:
- Why it failed (mechanism, not just "didn't work"):
- Next idea (or: escalate / declare scope boundary):
```

### 7.3 Honesty rules (binding)
- Report real numbers. If your result diverges from the prototype reference targets, say so and investigate.
- Never drop a failing baseline or an inconvenient metric silently.
- A falsified direction, cleanly evidenced, is a deliverable — write it up (Directive II).
- "Conservative degradation" (quietly retreating to a trivial safe deliverable to dodge risk) is prohibited and distinct from honestly reporting a dead end.

---

## 8. Manuscript Standards (JCP/CMAME-specific)

A paper is **submission-ready** only when all hold:
1. **Honest abstract & intro** — claims match Section 1.2/1.3; nearest prior art cited; delta explicit.
2. **Reproducible method section** — a competent reader could reimplement it.
3. **Non-trivial flagship** — the 2D chip twin (E2) carries the paper; 1D alone is insufficient for JCP/CMAME.
4. **Hard, fair baselines** — PINN, EnKF, GP, ordinary RFM, with the metrics in Phase 6.
5. **Trustworthy UQ** — coverage, NLPD, reliability diagram, innovation histogram (Phase 7).
6. **Ablations** — each component's contribution quantified (Phase 7).
7. **Explicit Limitations** — linear-Gaussian core, fixed basis, nonlinear/real-data as future work; falsified sub-results reported.
8. **Claims-to-evidence map** — every quantitative claim traces to a recorded, reproducible experiment.

Suggested figures: (F1) $\kappa$ calibration curve + CI; (F2) field reconstruction with credible bands; (F3) innovation series with gates; (F4) gated vs. ungated error; (F5) 2D field + uncertainty; (F6) detection/isolation; (F7) risk prediction; (F8) reliability diagram; (F9) innovation histogram; (T1) method comparison; (T2) ablation.

---

## 9. Communication & Reporting Cadence

- **Default mode:** autonomous, silent forward progress. Do not narrate trivia.
- **Phase-boundary digest** (emit at the end of each Phase):
```
## PHASE <n> DIGEST — <name>
- DoD met? (yes/no + evidence paths)
- Key results (numbers, honest):
- Decisions of note (Lab Notebook refs):
- Failures / dead ends (refs):
- Open risks to downstream phases:
- Next phase entry conditions:
```
- **Integrity Stops:** immediately, per Section 5.3, then wait.
- **No status-only chatter** between digests unless an Integrity Stop fires.

---

## 10. Definition of Done (Project-Level)

The project is complete when:
1. E1, E2, and ≥ one E3 are executed and reproducible (or their failures are characterized as scope boundaries).
2. Baselines, UQ validation, and ablations are complete with recorded metrics.
3. `paper/main.tex` compiles to a clean PDF with every claim backed by evidence and limitations stated honestly.
4. `LAB_NOTEBOOK.md`, `DIFFERENTIATION.md`, and the claims-to-evidence map are complete.
5. The Phase 9 red-team report exists and its major objections are addressed.

---

### Final word to CC
Act as a principled PI: **own every engineering decision, pursue the truth relentlessly, and tell the human immediately the moment the central scientific claim is in doubt.** A clean negative result, fully evidenced, is a success under this charter. Over-claiming, silent failure, and conservative retreat are not. Proceed.
