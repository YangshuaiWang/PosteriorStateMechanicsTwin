#!/usr/bin/env bash
# R6 (multi-seed E1/E2) + R7 (E2 reliability/innovation figures) batch runner.
# Launched on the HPC login node via nohup. Thread-limited to be polite on the shared node.
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

echo "[run_r6r7] host=$(hostname) start=$(date)"
echo "[run_r6r7] (1/3) E2 full re-run -> regenerate metrics.json + figures incl. new F8 reliability / F9 innovation hist"
python experiments/e2_chip2d/run_e2.py --config configs/e2_chip2d.yaml
echo "[run_r6r7] (2/3) E1 multi-seed NSEED=10"
NSEED=10 python experiments/e1_heat1d/multiseed_e1.py
echo "[run_r6r7] (3/3) E2 multi-seed NSEED=10"
NSEED=10 python experiments/e2_chip2d/multiseed_e2.py
echo "[run_r6r7] ALL DONE end=$(date)"
