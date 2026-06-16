# rfm-digital-twin

A **closed-form, recursive, function-space Bayesian assimilation engine** built on the
Random Feature Method (RFM), packaged as a physics-based digital-twin loop
`CALIBRATE → ASSIMILATE → MONITOR → DECIDE`.

See `HANDOFF-7.md` for the full charter. This README is the reproduction entry point.

## Novelty (one line)
A PDE-consistent random-feature representation yielding a **closed-form Gaussian posterior via QR**
(a function-space square-root information filter), with **block-to-block covariance propagation**,
**prequential-likelihood parameter calibration**, and a **single innovation statistic reused for
calibration / assimilation / monitoring** — online field-level UQ + gating at **O(M²) per update**,
no ensembles, no non-convex training.

## Layout
```
src/rfmdt/        core engine (features / assimilation / calibration / monitoring / decision / pdes)
tests/            unit + regression (manufactured solutions, rank-1 vs full re-solve)
configs/          YAML: params + seed per run
experiments/      e1_heat1d/ e2_chip2d/ e3_*/ comparison/
results/          figures/ tables/ metrics/*.json
paper/            main.tex, sections/, figures/, refs.bib, review/
_tools/           dze_env.sh  (HPC sync/run helpers)
```

## Reproduce (local authoring, HPC execution)
```bash
source _tools/dze_env.sh
dze_up src tests configs experiments _tools requirements.txt   # push code
dze_run 'python -m pytest -q tests'                            # verify engine on server
dze_run 'python experiments/e1_heat1d/run_e1.py --config configs/e1_heat1d.yaml'
dze_down results experiments                                   # pull figures + metrics back
```

Every experiment is driven by a versioned config + explicit seed and writes a JSON record stamping
config, seed, timestamp (and git commit when available). Figures are regenerated from saved metrics.
