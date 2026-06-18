# One reproducible command per task (HANDOFF §6.1). Designed to run on the HPC (base conda env).
# Locally: `source _tools/dze_env.sh && dze_up ... && dze_py 'make <target>' && dze_down results paper`.
PY ?= python

.PHONY: all test e1 e1_sweep e1_multiseed e2 e2_multiseed multiseed e3 baselines pinn_e2 ablations conditioning paper clean
all: test e1 e2 e3 baselines ablations conditioning paper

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

clean:
	rm -rf .pytest_cache **/__pycache__ paper/*.aux paper/*.log paper/*.out paper/*.bbl paper/*.blg
