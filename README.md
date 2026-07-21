# Posterior-state mechanics digital twins

This repository contains the complete code, configurations, generated numerical data, figures, and LaTeX
sources for the CMAME manuscript **“Posterior-state mechanics digital twins: sensor-calibrated interface
covariance transport across changing representations.”**

The method transports a Gaussian PDE/FEM field posterior between changing reduced representations. It
selects structured interface discrepancy from commissioning sensor innovations and treats representation
error separately through sensor-selected enrichment.

## Headline reproducible experiment

The three-dimensional adaptive-enrichment experiment jointly reselects the modal dimension, spatial
covariance, component scaling, and residual dispersion in each of 20 complete commissioning repetitions.
It compares against a fixed-coordinate 30-mode modal Kalman/RLS filter recalibrated on the same sensors.

```bash
python3 -m pip install -r requirements.txt
make test
make e15_enrichment  # matched control followed by the 40-mode discrepancy case
```

The final machine-written record is
`results/e15_adaptive_enrichment/metrics.json`; Figure 4 is regenerated as PDF and PNG in the adjacent
`figures/` directory. With the fixed seed, the selector chooses 40 modes in 20/20 repetitions, lowers
held-out relative field error from 0.0377 to 0.0175, and improves field NLPD in 19/20 repetitions. A matched
common-subspace control chooses the smallest 30-mode candidate in 20/20 repetitions, ruling out a systematic
preference for the largest representation.

## Repository layout

```text
src/rfmdt/       posterior, covariance-transport, feature, PDE and utility modules
configs/         versioned YAML configurations and fixed seeds
experiments/     one-command numerical studies and baselines
results/         machine-written metrics and publication figures
tests/           unit and regression tests
paper/           main manuscript, Supplementary Material and submission files
```

## Reproduce the article

Python 3.10 or newer is recommended (the release was verified with Python 3.12). The core
dependencies are NumPy, SciPy, Matplotlib, PyYAML and pytest.

```bash
python3 -m pip install -r requirements.txt
make test
make e12 e12_scaling e14 e15 e15_enrichment
make e1 e2 e8
make paper supplement
```

The complete figure-to-command map, expected outputs, external-data note, and verification procedure are in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Individual Make targets expose the remaining thermal, composite,
geometry, nonlinear and robustness studies.

The optional CWRU bearing demonstration downloads the two original public MAT files from the URLs recorded
in `configs/cwru_bearing.yaml`; third-party raw files are not redistributed in this archive.

## Generated data

All manuscript claims are backed by JSON metrics in `results/`. Those small, analysis-ready records and the
rendered publication figures are versioned with the code. `DATA_MANIFEST.md` identifies the main and
supplementary outputs. `SHA256SUMS` verifies the tagged release contents.

## Citation and license

Citation metadata are supplied in `CITATION.cff`. Code and original repository content are released under
the MIT License; third-party data remain subject to their source terms.
