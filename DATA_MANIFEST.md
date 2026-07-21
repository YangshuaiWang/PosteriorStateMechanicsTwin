# Data manifest

The release uses stable, descriptive paths. JSON is the authoritative numerical format; PDF and PNG files
are rendered views regenerated from those records.

| Path | Contents | Role |
|---|---|---|
| `results/e12_structured_covariance/` | covariance-selection repetitions and scaling timings | Main Figs. 1 and 5 |
| `results/e14_representation_handoff/` | basis-change handoff stress test | Main Fig. 2 |
| `results/e15_mechanics_handoff/` | 30 repeated 3D mechanics handoffs | Main Fig. 3 |
| `results/e15_adaptive_enrichment/` | 20 complete commissioning/holdout repetitions, direct baseline, selections | Main Fig. 4 |
| `results/e15_adaptive_enrichment_control/` | 20 matched common-subspace selection controls | Main Fig. 4(d) |
| `results/e1_heat1d/` | calibration, field bands and innovation gating | Main Figs. 6–8 |
| `results/e2_chip2d/` | chip field UQ, calibration, detection and risk | Main Figs. 9–12 |
| `results/e8_elasticity3d/` | 3D field calibration, reconstruction, mesh and monitoring | Main Figs. 13–16 |
| `results/e15_band_sensitivity/` | omitted-mode coverage/sharpness sweep | Supplementary Fig. S1 |
| `results/e3_composite2d/`–`results/e7_complex_mechanics/` | basis, geometry, composite and FEM cases | Supplementary Tables S1–S4 and Fig. S2 |
| `results/e9_nonlinear_modal/`–`results/e11_nonlinear_continuum/` | nonlinear boundary studies | Supplementary Fig. S3 and Tables S5–S6 |
| `results/phase2_verification/` | convergence, reference and repeated-realisation checks | Supplementary Table S7 |
| `paper/main.pdf` | verified 32-page manuscript | Submission artifact |
| `paper/supplement.pdf` | verified 8-page Supplementary Material | Submission artifact |

Every JSON record includes the generating configuration or its hash, the fixed seed and the code commit when
available. No personally identifying or sensitive data are present. Raw third-party CWRU files are excluded;
their source URLs and automated retrieval logic remain in the release.
