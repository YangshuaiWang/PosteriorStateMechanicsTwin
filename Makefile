# One reproducible command per task (HANDOFF §6.1). Designed to run on the HPC (base conda env).
# Locally: `source _tools/dze_env.sh && dze_up ... && dze_py 'make <target>' && dze_down results paper`.
PY ?= python3

.PHONY: all test e1 e1_sweep e1_multiseed e2 e2_multiseed multiseed e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e12_scaling e13 e14 e15 e15_sensitivity e15_band e15_band_figure e15_enrichment e15_enrichment_control convergence_m mcmc_reference e2_enkf mechanics_baseline mechanics_robustness nonlinear_mechanics_robustness cwru_bearing baselines pinn_e2 ablations conditioning paper supplement clean
all: test e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 baselines e2_enkf mechanics_baseline mechanics_robustness nonlinear_mechanics_robustness cwru_bearing ablations conditioning convergence_m mcmc_reference paper

test:
	$(PY) -m pytest -q tests

e1:
	$(PY) experiments/e1_heat1d/run_e1.py --config configs/e1_heat1d.yaml
e1_sweep:
	$(PY) experiments/e1_heat1d/sweep_sigmaQ.py
e1_multiseed:
	$(PY) experiments/e1_heat1d/multiseed_e1.py

e2:
	$(PY) experiments/e2_chip2d/run_e2.py --config configs/e2_chip2d.yaml
e2_multiseed:
	$(PY) experiments/e2_chip2d/multiseed_e2.py

# multi-seed robustness (red-team R6): mean +/- std over >=10 seeds for E1 and E2
multiseed: e1_multiseed e2_multiseed
e3:
	$(PY) experiments/e3_composite2d/run_e3.py
e4:
	$(PY) experiments/e4_mixedbc1d/run_e4.py --config configs/e4_mixedbc1d.yaml
e5:
	$(PY) experiments/e5_lshape_eigen/run_e5.py --config configs/e5_lshape_eigen.yaml
e6:
	$(PY) experiments/e6_elasticity_fem/run_e6.py --config configs/e6_elasticity_fem.yaml
e7:
	$(PY) experiments/e7_complex_mechanics/run_e7.py --config configs/e7_complex_mechanics.yaml
e8:
	$(PY) experiments/e8_elasticity3d/run_e8.py --config configs/e8_elasticity3d.yaml
e9:
	$(PY) experiments/e9_nonlinear_modal/run_e9.py --config configs/e9_nonlinear_modal.yaml
e10:
	$(PY) experiments/e10_nonlinear_field/run_e10.py --config configs/e10_nonlinear_field.yaml
e11:
	$(PY) experiments/e11_nonlinear_continuum/run_e11.py --config configs/e11_nonlinear_continuum.yaml
e12:
	$(PY) experiments/e12_structured_covariance/run_e12.py --config configs/e12_structured_covariance.yaml
e12_scaling:
	$(PY) experiments/e12_structured_covariance/run_scaling.py --config configs/e12_structured_covariance.yaml
e13:
	$(PY) experiments/e12_structured_covariance/run_e13_composite.py --config configs/e13_composite_covariance.yaml
e14:
	$(PY) experiments/e12_structured_covariance/run_e14_representation_handoff.py --config configs/e14_representation_handoff.yaml
e15:
	$(PY) experiments/e12_structured_covariance/run_e15_mechanics_handoff.py --config configs/e15_mechanics_handoff.yaml
e15_sensitivity:
	$(PY) experiments/e12_structured_covariance/run_e15_interface_sensitivity.py
e15_band:
	$(PY) experiments/e12_structured_covariance/run_e15_band_sensitivity.py
e15_band_figure:
	$(PY) experiments/e12_structured_covariance/plot_band_thesis_figure.py
e15_enrichment: e15_enrichment_control
	$(PY) experiments/e12_structured_covariance/run_e15_adaptive_enrichment.py --config configs/e15_adaptive_enrichment.yaml
e15_enrichment_control:
	$(PY) experiments/e12_structured_covariance/run_e15_adaptive_enrichment.py --config configs/e15_adaptive_enrichment_control.yaml
convergence_m:
	$(PY) experiments/phase2_verify/convergence_m.py
mcmc_reference:
	$(PY) experiments/phase2_verify/mcmc_reference_e1.py
e2_enkf:
	$(PY) experiments/comparison/run_enkf_e2.py
mechanics_baseline:
	$(PY) experiments/comparison/run_mechanics_modal_kf.py
mechanics_robustness:
	$(PY) experiments/phase2_verify/mechanics_robustness.py
nonlinear_mechanics_robustness:
	$(PY) experiments/phase2_verify/nonlinear_mechanics_robustness.py
cwru_bearing:
	$(PY) experiments/realdata/run_cwru_bearing.py --config configs/cwru_bearing.yaml

baselines:
	-$(PY) experiments/comparison/run_ordinary_rfm.py
	-$(PY) experiments/comparison/run_gp.py
	-$(PY) experiments/comparison/run_enkf.py
	-$(PY) experiments/comparison/run_pinn.py
	-$(PY) experiments/comparison/our_e1_row.py

# E2 inverse-PINN baseline (red-team R3 "ideally E2"); heavy -> submit via experiments/comparison/pinn_e2.slurm
pinn_e2:
	$(PY) experiments/comparison/run_pinn_e2.py

ablations:
	$(PY) experiments/ablations/run_ablations.py
conditioning:
	$(PY) experiments/phase2_verify/conditioning.py

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && \
	pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
supplement:
	cd paper && pdflatex -interaction=nonstopmode supplement.tex && pdflatex -interaction=nonstopmode supplement.tex

clean:
	rm -rf .pytest_cache **/__pycache__ paper/*.aux paper/*.log paper/*.out paper/*.bbl paper/*.blg
