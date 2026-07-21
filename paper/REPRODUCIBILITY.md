# Reproducibility manifest

Every quantity reported in the manuscript is read from a machine-written `metrics.json`. This file maps
each result to the command that regenerates it and to the metrics path it is read from. Nothing in the
paper is transcribed by hand from a console log.

Run `make test` first (20 unit tests, < 1 s). All commands are run from the repository root.

## Core evidence (Sections 4.1-4.4, 2.4)

| Manuscript item | Command | Metrics path |
|---|---|---|
| §4.1 well-specified thermal handoff | `make e12` | `results/e12_structured_covariance/metrics.json` |
| §4.1 thermal representation stress test | `make e14` | `results/e14_representation_handoff/metrics.json` |
| §4.2 3D FEM mechanics handoff (scalar / structured / component-aware / oracle) | `make e15` | `results/e15_mechanics_handoff/metrics.json` |
| §4.3 discrepancy-band robustness (band 24/30/40) | `make e15_band` | `results/e15_band_sensitivity/metrics.json` |
| §4.3 coverage-vs-sharpness figure | `make e15_band_figure` | `results/e15_band_sensitivity/figures/` |
| §2.4 interface-size sensitivity (m_I = 126…375) | `make e15_sensitivity` | `results/e15_interface_sensitivity/metrics.json` |
| §4.4 interface scaling | `make e12_scaling` | `results/e12_structured_covariance/scaling_metrics.json` |

## Supporting studies (Sections 4.5-4.9)

| Manuscript item | Command | Metrics path |
|---|---|---|
| §4.5 1D heat mechanism validation | `make e1` | `results/e1_heat1d/metrics.json` |
| §4.6 1D baseline comparison table | `make baselines` | `results/comparison/*.json` |
| §4.7 2D chip thermal twin, risk maps | `make e2` | `results/e2_chip2d/metrics.json` |
| §4.7 chip inverse-PINN comparison | `make pinn_e2` | `results/comparison/pinn_e2.json` |
| §4.7 chip spectral-EnKF comparison | `make e2_enkf` | `results/comparison/enkf_e2.json` |
| §4.8 3D tetrahedral FEM twin | `make e8` | `results/e8_elasticity3d/metrics.json` |
| §4.9 MCMC reference for 1D heat | `make mcmc_reference` | `results/phase2_verification/mcmc_reference_e1.json` |
| §4.9 repeated-run tables (E1, E2) | `make multiseed` | `results/e1_heat1d/multiseed.json`, `results/e2_chip2d/multiseed.json` |
| §4.3 reliability table (E6, E7, E8) | `make e6 e7 e8` | `field.young_marginalized.reliability` in each metrics file |
| §4.9 component ablations | `make ablations` | `results/ablations/ablation_table.json` |

## Supplementary Material

| Manuscript item | Command | Metrics path |
|---|---|---|
| S1.1 mode-count convergence | `make convergence_m` | `results/phase2_verification/convergence_m.json` |
| S1.1 mixed Neumann–Dirichlet variant | `make e4` | `results/e4_mixedbc1d/metrics.json` |
| S1.1 L-shaped numerical eigenbasis (negative result) | `make e5` | `results/e5_lshape_eigen/metrics.json` |
| S1.3 composite generic residual features (negative result) | `make e3` | `results/e3_composite2d/metrics.json` |
| S1.4 plane-stress cantilever | `make e6` | `results/e6_elasticity_fem/metrics.json` |
| S1.4 perforated plate | `make e7` | `results/e7_complex_mechanics/metrics.json` |
| S1.4 oracle-material modal KF comparison | `make mechanics_baseline` | `results/comparison/mechanics_modal_kf.json` |
| S1.5 finite-deformation continuum | `make e11` | `results/e11_nonlinear_continuum/metrics.json` |
| S1.6 weakly nonlinear modal | `make e9` | `results/e9_nonlinear_modal/metrics.json` |
| S1.6 finite-deformation lattice | `make e10` | `results/e10_nonlinear_field/metrics.json` |
| S1.6 repeated-realisation mechanics table | `make mechanics_robustness` | `results/phase2_verification/mechanics_robustness.json` |
| S1.6 repeated-realisation nonlinear table | `make nonlinear_mechanics_robustness` | `results/phase2_verification/nonlinear_mechanics_robustness.json` |

Sections S1.1–S1.4 stay inside the exact recursive formulation. The two subsections labelled *beyond the
recursive scope* (S1.5, S1.6) replace the linear–Gaussian coefficient update by a local linearisation or a
likelihood-weighted mixture over deterministic nonlinear solves, and are not evidence for the recursive or
covariance-transport claims. Section S2 holds the two supporting theoretical results that no reported
number depends on.

## Determinism and conventions

* Every experiment takes its seed from its YAML config; reruns reproduce the reported values bit for bit.
  `results/*/metrics.json` records the seed and a hash of the config used.
* Initial-condition rows carry the error they declare. The finite-element studies draw the initial
  displacement estimate with standard deviation equal to 3% of the root-mean-square initial displacement,
  matching the `ic_sigma` used to whiten those rows. Supplying an exact state while declaring a nonzero
  `ic_sigma` would make the posterior conservative by construction; the reported coverage figures depend on
  this consistency.
* Interface-covariance candidates are ranked only by commissioning sensor prequential log-likelihood.
  Reference fields never enter candidate selection in §4.1–4.3. The legacy scalar inflation used in the
  §4.5 and §4.7 thermal benchmarks is commissioned against simulator reference fields, and those studies
  are explicitly not used as evidence for sensor-only covariance selection.
* Timings in §4.4 report the minimum of repeated calls after two warm-up calls. The minimum, not the median,
  is used because scheduling and allocator interference can only add time to a deterministic dense
  linear-algebra call.
* `make all` runs the full suite. The heaviest single target is `pinn_e2` (~1 h on CPU); everything else
  completes in minutes.
