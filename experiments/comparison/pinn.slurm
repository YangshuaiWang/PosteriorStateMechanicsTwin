#!/bin/bash
#SBATCH --job-name=pinn_e1
#SBATCH --partition=dzacnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=experiments/comparison/pinn_%j.out

set -e
cd "$SLURM_SUBMIT_DIR"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SLURM_CPUS_ON_NODE=$SLURM_CPUS_PER_TASK

echo "host=$(hostname) cpus-per-task=$SLURM_CPUS_PER_TASK nproc=$(nproc)"
python experiments/comparison/run_pinn.py \
    --adam-iters 18000 --lbfgs-iters 500 \
    --width 64 --depth 3 --ensemble 4 \
    --out results/comparison/pinn.json
echo "EXIT=$?"
