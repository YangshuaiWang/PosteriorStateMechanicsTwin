# Reproducibility guide

## Environment and verification

From the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q tests
```

The submission release passes 24 tests with Python 3.12. All stochastic studies use fixed seeds from their
YAML configuration and write the configuration, seed, timestamp and current Git commit into their JSON
record.

## Main manuscript map

| Manuscript output | Command | Machine-readable output |
|---|---|---|
| Fig. 1, structured covariance validation | `make e12` | `results/e12_structured_covariance/metrics.json` |
| Fig. 2, representation-changing handoff | `make e14` | `results/e14_representation_handoff/metrics.json` |
| Fig. 3, 3D mechanics handoff | `make e15` | `results/e15_mechanics_handoff/metrics.json` |
| Fig. 4, adaptive representation enrichment and matched control | `make e15_enrichment` | `results/e15_adaptive_enrichment/metrics.json`, `results/e15_adaptive_enrichment_control/metrics.json` |
| Fig. 5, interface scaling | `make e12_scaling` | `results/e12_structured_covariance/scaling_metrics.json` |
| Figs. 6–8, one-dimensional heat twin | `make e1` | `results/e1_heat1d/metrics.json` |
| Figs. 9–12, two-dimensional chip twin | `make e2` | `results/e2_chip2d/metrics.json` |
| Figs. 13–16, three-dimensional FEM twin | `make e8` | `results/e8_elasticity3d/metrics.json` |

## Supplementary map

| Supplementary output | Command | Machine-readable output |
|---|---|---|
| Fig. S1, representation-error sensitivity | `make e15_band e15_band_figure` | `results/e15_band_sensitivity/metrics.json` |
| Tables S1–S4 and Fig. S2 | `make e3 e4 e5 e6 e7` | corresponding `results/e*/metrics.json` files |
| Fig. S3 and Table S5 | `make e11` | `results/e11_nonlinear_continuum/metrics.json` |
| Tables S6–S7 | `make e9 e10 nonlinear_mechanics_robustness mechanics_robustness` | `results/phase2_verification/*.json` |

Compile the verified PDFs with:

```bash
make paper
make supplement
```

The release contains `paper/main.pdf` and `paper/supplement.pdf` in addition to their LaTeX sources.

## External data

The CWRU bearing example is supplementary to the manuscript's generated mechanics evidence. Run
`make cwru_bearing`; the script downloads `97.mat` and `105.mat` from the Case Western Reserve University
URLs pinned in `configs/cwru_bearing.yaml`. The raw third-party MAT files are deliberately excluded from the
repository archive. The derived metrics and figure are retained in `results/realdata/`.

## Integrity checks

`SHA256SUMS` is generated from the public release tree. After downloading an archive, run:

```bash
shasum -a 256 -c SHA256SUMS
```
