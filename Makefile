# One reproducible command per task (HANDOFF §6.1). Run on the HPC server.
PY ?= python

.PHONY: test e1 clean
test:
	$(PY) -m pytest -q tests

e1:
	$(PY) experiments/e1_heat1d/run_e1.py --config configs/e1_heat1d.yaml

clean:
	rm -rf .pytest_cache **/__pycache__
