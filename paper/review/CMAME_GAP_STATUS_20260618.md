# CMAME Gap Status Update

Date: 2026-06-18

This companion note updates `paper/CMAME_GAP_ANALYSIS.md`, which appears as mojibake in this workspace.
It is kept separate to avoid further encoding damage to the original file.

## Closed or reduced gaps

- Related work is now integrated in `paper/sections/related_work.tex`.
- Algebraic/properties material was expanded in `paper/sections/properties.tex`.
- The empirical feature-count convergence sweep is recorded in
  `results/phase2_verification/convergence_m.json`.
- The mixed Neumann-Dirichlet case is recorded in `results/e4_mixedbc1d/metrics.json`.
- The E2 oracle-kappa spectral EnKF baseline is recorded in `results/comparison/enkf_e2.json`.
- The E1 MCMC reference is recorded in `results/phase2_verification/mcmc_reference_e1.json`.
- The new E5 L-shaped numerical-eigenbasis experiment is recorded in
  `results/e5_lshape_eigen/metrics.json`: `kappa_hat=0.05009`,
  `CI95=[0.04960,0.05056]`, final relative `L2=1.62e-3` after kappa marginalisation,
  coverage `1.000`, innovation std `1.010`.

## Remaining CMAME-facing gaps

- Full FEM operator-adapted bases rather than finite-difference eigenmodes.
- 3D or mechanics-specific PDE validation.
- Real or semi-real sensor stream.
- Strong convergence-rate theorem beyond algebraic properties and the empirical `M`-sweep.
