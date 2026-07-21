# Phase 9 �?Internal Red-Team Review

PI acting as a skeptical JCP/CMAME referee panel. Goal: surface the strongest objections and answer each
honestly before submission. Overall internal verdict: **major revision** (one missing baseline + multi-seed
statistics + citation verification), with no objection that undermines the core claims.

---

## A. Novelty (the sharpest axis)

**R1 (major). "The recursive block backbone is Chen–E–Luo, the closed-form Bayesian RFM weight posterior is
liu2023bpielm / koselm2015, QR-in-RFM is vanbeek2025localfilter. What is actually new?"**
*Response.* We concede each ingredient and say so in the Introduction and `DIFFERENTIATION.md`. The claim is
the **combination and its computational form**: a PDE-consistent function-space *square-root information
filter* whose covariance is **propagated block-to-block** over the Chen–E–Luo partition, with **prequential**
calibration and **one** innovation reused for calibrate/assimilate/monitor. liu2023bpielm is offline /
single-batch (no recursion, no propagation, no monitoring), koselm2015 is physics-agnostic OS-ELM, vanbeek
uses QR for rank-revealing conditioning, not as an information filter. *Action:* keep the token-by-token
ledger in the paper body (already in §1 + appendix), and state the non-claims in the abstract (done).

**R2 (minor). "Is the source-augmentation (Duhamel column) trick novel or standard?"**
*Response.* It is a standard particular-solution construction, we claim only that it keeps the
source-intensity inference inside the closed-form linear-Gaussian posterior. Framed as engineering, not
novelty.

## B. Baseline fairness

**R3 (major). "The PINN baseline is missing. A JCP inverse-PDE paper must compare against PINNs."**
*Response.* Valid and unaddressed: the PINN module is implemented but its run did not complete this session
(compute limit) and we flagged it honestly rather than omitting it. *Action (required before submission):*
run `src/rfmdt/baselines/pinn.py` on E1 (and ideally E2) and fill Table~\ref{tab:compare}, if PINN is slower
/ less calibrated, that strengthens us, if it wins on some axis, report it.

**R4 (good, keep). "EnKF looks suspiciously close to you—did you cripple it?"**
*Response.* No: we report EnKF as *competitive* (L2 0.0037 vs 0.0025, coverage 0.979 vs 0.923, i.e. EnKF's
coverage is actually closer to nominal). This is the expected near-optimality of EnKF on a linear–Gaussian
problem. Our stated advantage is closed-form O(M^2) ensemble-free updates, not raw accuracy dominance. This
honesty should be retained, not softened.

## C. UQ honesty / statistics

**R5 (major). "sigma_Q is tuned to minimise NLPD, then you report NLPD/coverage. Circular."**
*Response.* Partly fair. sigma_Q is a model hyperparameter and tuning it on a proper scoring rule is standard
adaptive filtering, but the *coverage* we then report on the same data is not an independent test. *Action:*
(i) state explicitly that sigma_Q is selected by NLPD on commissioning data and coverage is reported on the
online phase, (ii) add a held-out / cross-validated coverage number, or report coverage at the
innovation-consistency sigma_Q as well, to separate selection from evaluation.

**R6 (major). "Single seed. Where are mean ± std over seeds?"**
*Response.* Valid. All headline numbers originally came from one fixed seed. *Action:* re-run E1/E2 over (say) 10 seeds and
report mean ± std for kappa_hat, coverage, NLPD, detection, gating ratio. The engine is deterministic given a
seed, so this is a mechanical sweep. (Charter §6.2 requires this for stochastic results.)

**R7 (minor). "Reliability diagram and innovation histogram are only for E1."**
*Response.* Fair, add the E2 reliability diagram and innovation histogram for completeness.

## D. Over-claim / scope

**R8 (good). "The E3 composite result is negative—are you hiding it?"**
*Response.* No: E3 is reported as an explicit scope boundary (§\ref{sec:e3}, Limitations) with the mechanism
(theta enters only zero-RHS residual rows in the generic path) and the decisive monotone-evidence figure.
This is a charter-sanctioned negative result and a contribution (it tells practitioners when the closed-form
parameter-ID will fail). Keep it prominent.

**R9 (minor). "Abstract says 'digital twin'—do not over-sell an industrial platform."**
*Response.* The abstract and §1.3 already disclaim a complete industrial platform, we keep the framing as a
*methods + computational-evidence* paper.

## E. Reproducibility / rigor

**R10 (major). "Are the 2024�?026 citations real?"**
*Response.* Unverified risk: the literature audit was machine-assisted and some 2025�?026 arXiv ids/keys may
be hallucinated (flagged in `LAB_NOTEBOOK`). *Action (required before submission):* verify every entry in
`refs.bib` against a real source, drop or correct any that cannot be confirmed. No numerical claim depends on
them, but a fabricated citation is fatal at review.

**R11 (minor). "Could a reader reimplement §2?"**
*Response.* Yes—the method section gives the QR posterior, rank-1 update, propagation, prequential
likelihood, and the exact features, the code is released. Add interface-node count and sigma_Q selection to
the reproducibility statement.

---

## Prioritized revision checklist (most important first)
1. **[experiment]** Run the PINN baseline on E1 (and E2 if feasible), fill the comparison table (R3).
2. **[experiment]** Multi-seed (�?0) mean ± std for all headline E1/E2 metrics (R6).
3. **[text/experiment]** Separate sigma_Q *selection* from coverage *evaluation*, report held-out coverage (R5).
4. **[verify]** Check every `refs.bib` entry against a real source, fix/remove unverifiable ones (R10).
5. **[figure]** Add E2 reliability diagram + innovation histogram (R7).
6. **[text]** Keep EnKF-competitive and E3-negative framings explicit, do not soften (R4, R8).

## Verdict
The core claims (H1–H5 on the PDE-exact path, the closed-form engine, the flagship 2D twin, the honest E3
boundary) are supported and the differentiation is defensible. The paper is **not yet submission-ready** only
because of: the missing PINN baseline, single-seed statistics, the sigma_Q selection/evaluation separation,
and citation verification. None of these threatens the central contribution, all are mechanical to fix.
