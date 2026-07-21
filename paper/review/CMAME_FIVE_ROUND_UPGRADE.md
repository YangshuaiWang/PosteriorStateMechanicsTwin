# CMAME five-round upgrade log

Date: 2026-06-18

This log records five review-driven rounds performed after the CMAME gap analysis. Each round follows the
same pattern: reviewer-facing recommendation, concrete modification, evidence generated, and remaining
risk.

## Round 1 -- Literature and analytical form

Recommendation: make the manuscript look like an archival numerical-methods paper rather than a short
technical note.

Modification:
- Added a formal Related Work section with six literature clusters and explicit deltas.
- Added propositions/lemma for batch-recursive equivalence, positive-definite covariance propagation, and
  prequential calibration as a standard M-estimator.
- Added notation and complexity tables.

Evidence:
- `paper/sections/related_work.tex`
- `paper/sections/properties.tex`
- `paper/sections/method.tex`

Remaining risk:
- These are algebraic/stability/consistency statements, not a full random-feature convergence theorem.

## Round 2 -- Flagship sequential baseline

Recommendation: add a head-to-head sequential data-assimilation baseline on E2, not only on E1.

Modification:
- Added an oracle-kappa spectral EnKF baseline for E2 with 300 ensemble members and a 258-dimensional
  spectral/source state.
- Integrated its results into the E2 discussion and claims map.

Evidence:
- `experiments/comparison/run_enkf_e2.py`
- `results/comparison/enkf_e2.json`
- Table `tab:e2enkf` in the manuscript

Outcome:
- Oracle EnKF rel. L2 at final time: 0.40%.
- Source estimates: 3.93 and 3.02 for truths 4.0 and 3.0.
- This is intentionally favourable to EnKF, the paper now positions the claim as computational form and
  exact closed-form covariance, not universal accuracy dominance.

Remaining risk:
- This is still a synthetic spectral EnKF, not a full ROM-twin implementation from the literature.

## Round 3 -- Bayesian UQ reference

Recommendation: validate field UQ against a Bayesian reference rather than only internal reliability
diagnostics.

Modification:
- Added an E1 Metropolis-Hastings reference over nonlinear diffusivity kappa.
- For each sampled kappa, retained the exact conditional Gaussian field posterior by QR.
- Integrated posterior comparison and held-out mixture scores into the UQ section.

Evidence:
- `experiments/phase2_verify/mcmc_reference_e1.py`
- `results/phase2_verification/mcmc_reference_e1.json`
- `results/phase2_verification/figures/mcmc_reference_e1.png`
- Table `tab:mcmcRef`

Outcome:
- MCMC kappa CI: [0.04964, 0.05189].
- Profile CI: [0.04975, 0.05180].
- MCMC mixture held-out NLPD improves from -4.501 to -4.609.

Remaining risk:
- This validates the scalar E1 inverse case, not a high-dimensional MCMC posterior for E2.

## Round 4 -- Generality ladder

Recommendation: make the generality story explicit and honest.

Modification:
- Added an empirical feature-count convergence sweep.
- Added mixed Neumann-Dirichlet exact-basis experiment.
- Added a generality ladder table spanning E1, E4, E2, E3, and the then-remaining non-box/FEM gap.

Evidence:
- `experiments/phase2_verify/convergence_m.py`
- `experiments/e4_mixedbc1d/run_e4.py`
- `results/phase2_verification/convergence_m.json`
- `results/e4_mixedbc1d/metrics.json`
- Table `tab:generality`

Outcome:
- M sweep: relative L2 drops from 1.72e-1 at M=2 to 7.62e-4 at M=24.
- Mixed boundary case: kappa estimate 0.05073, final rel. L2 1.99e-3, truth in CI.

Remaining risk:
- Non-box/FEM operator-adapted bases were still future work at this point, the E5 supplement below closes
  the finite-difference non-box part, while full FEM/mechanics remains open.

## Round 5 -- CMAME-facing consistency pass

Recommendation: tighten the manuscript so new evidence does not overclaim.

Modification:
- Updated limitations to acknowledge oracle EnKF strength, scalar-only MCMC validation, and the then-remaining
  non-box geometry gap.
- Updated conclusion, reproducibility section, Makefile targets, and claims-to-evidence map.
- Recompiled `paper/main.pdf`.

Evidence:
- `paper/main.pdf`
- `paper/sections/limitations.tex`
- `paper/sections/conclusion.tex`
- `paper/sections/claims_map.tex`
- `Makefile`

Remaining risk:
- A CMAME reviewer can still ask for a non-box/FEM positive example or a mechanics-specific PDE, this became
  the clearest next investment and motivated the E5 supplement below.

## Supplement after Round 5 -- Non-box numerical eigenbasis

Recommendation: add one positive non-box/operator-adapted-basis experiment rather than only saying it is
future work.

Modification:
- Added an L-shaped finite-difference Dirichlet domain experiment.
- Computed numerical eigenpairs of the discrete Laplacian and used them as PDE-exact heat features.
- Added profile-likelihood calibration, fixed-kappa field scores, and kappa-marginalised field scores.
- Integrated the experiment into the results, limitations, conclusion, claims map, reproducibility section
  and Makefile.

Evidence:
- `experiments/e5_lshape_eigen/run_e5.py`
- `configs/e5_lshape_eigen.yaml`
- `results/e5_lshape_eigen/metrics.json`
- `results/e5_lshape_eigen/figures/F1_lshape_calibration.png`
- `results/e5_lshape_eigen/figures/F2_lshape_field.png`
- Table `tab:lshape`

Outcome:
- L-shaped grid: 765 nodes, 24 numerical eigenmodes.
- Kappa estimate: 0.05009 with 95% interval [0.04960, 0.05056], containing truth 0.05.
- Final relative L2 after kappa marginalisation: 1.62e-3.
- Innovations: mean/std +0.023/1.010, condition number 1.001.
- Fixed-kappa posterior is accurate but overconfident (coverage 0.204), kappa marginalisation restores
  coverage to 1.000 and NLPD to -7.13.

Remaining risk:
- This closes a finite-difference non-box numerical-basis gap, but it is still synthetic and still scalar
  heat diffusion. Full FEM/3D mechanics and real sensor streams remain the main CMAME-facing risks.
