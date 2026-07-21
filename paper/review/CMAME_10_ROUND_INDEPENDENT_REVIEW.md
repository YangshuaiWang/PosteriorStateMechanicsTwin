# CMAME 10-round independent review and revision record

Date: 2026-06-23

Target journal: Computer Methods in Applied Mechanics and Engineering (CMAME)

Manuscript: `paper/main.tex`

Important rule used here: every score below is an independent judgment of the manuscript state at the start of that round. The scores are not cumulative rewards for doing more edits.

## Round scores

| Round | Send-out probability | Acceptance probability | Main independent concern |
|---:|---:|---:|---|
| 1 | 58%-68% | 20%-30% | Contribution and CMAME positioning were not yet sharp enough. |
| 2 | 60%-70% | 22%-32% | The theory relied on assumptions that were too scattered. |
| 3 | 61%-71% | 23%-33% | The experiment sequence read as a list rather than an evidence chain. |
| 4 | 60%-70% | 22%-32% | Baseline language and page growth could irritate reviewers. |
| 5 | 59%-69% | 21%-31% | Reverse-review risk: no real sensor stream and a negative composite case. |
| 6 | 62%-72% | 24%-34% | Reproducibility information was dense and not yet submission-style. |
| 7 | 63%-73% | 24%-35% | Figure/caption structure and stale references created format risk. |
| 8 | 64%-74% | 25%-35% | Front matter and lingering layout polish remained the main initial-screen risk. |
| 9 | 65%-75% | 25%-36% | CMAME scope was credible but still bounded by synthetic validation. |
| 10 | 65%-75% | 25%-36% | Reverse-review risk remains real: controlled 2D linear FEM, not real 3D operational twins. |

## Main edits made

- Repositioned the title and abstract around a computational-mechanics digital twin method rather than a generic ML workflow.
- Strengthened the CMAME-facing novelty statement in the introduction and cover letter.
- Added explicit assumptions behind the closed-form Gaussian posterior and QR square-root information update.
- Reframed the results section as an evidence ladder across E1-E7.
- Neutralized baseline language for the PINN and EnKF comparisons.
- Reframed the negative composite result as a scope boundary rather than a failed headline claim.
- Compressed the data/code availability statement and kept the GitHub repository link explicit.
- Reworked multi-panel figure captions so each figure environment has one coherent caption.
- Repaired stale figure references in the claims map.
- Rewrote the highlights to satisfy Elsevier length/style constraints.
- Added explicit limitations on simulated sensor streams and controlled 2D linear mechanics.
- Updated the conclusion to avoid claiming direct operational deployment.

## Final validation

- LaTeX compilation: passed.
- Undefined citations/references: none detected in the final log scan.
- Missing figures: none detected in the final log scan.
- Overfull/underfull hbox warnings: none detected in the final log scan.
- Abstract length: 199 words.
- Highlights: 5 items, all under 85 characters.
- PDF length: 26 pages.
- PDF sample render: pages 1, 8, 16 and 24 checked visually, no obvious overlap, clipping or float drift was observed.

## Final independent recommendation

The current manuscript is plausibly suitable for CMAME review as a computational-methods submission, especially because it now states a clear closed-form recursive Bayesian update, finite-element modal extensions and calibrated field-level uncertainty. It is still not a low-risk submission. The strongest remaining rejection route is external validity: all sensor streams are simulated, the mechanics examples remain controlled, and there is no real engineering dataset or 3D nonlinear operational-twin demonstration.

Highest-priority work before submission:

1. Add one real engineering sensor dataset or a substantially higher-fidelity 3D/nonlinear mechanics case.
2. Add a stronger mechanics-side baseline for E6/E7, not only the 2D heat EnKF and PINN comparisons.
3. Archive code/data/configs with a DOI and exact run commands.
4. Perform final journal production checks on figure resolution/vector export.
5. Keep the claims map and cover letter tightly aligned with the final manuscript claims.
