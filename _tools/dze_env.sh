# RFM Digital Twin — remote (HPC) helper functions.
# Source this:  source _tools/dze_env.sh
# Provides: dze_ssh, dze_run, dze_up, dze_down, dze_sbatch
#
# Server: dzeshell.hpccube.com:65032  user zhaoteng_sciai (SLURM, CentOS7, miniconda py3.11)
export DZE_KEY="$HOME/.ssh_dze/dze_key"
export DZE_HOST="zhaoteng_sciai@dzeshell.hpccube.com"
export DZE_PORT="65032"
export DZE_REMOTE="/work/home/zhaoteng_sciai/rfm-digital-twin"
export DZE_LOCAL="/d/pycharm/project/Digital Twin"
DZE_SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=40 -o ServerAliveInterval=15"

# Run a command on the server (login node). Strips the SSH banner noise.
dze_ssh() {
  ssh -i "$DZE_KEY" -p "$DZE_PORT" $DZE_SSH_OPTS "$DZE_HOST" "$@" 2>&1 \
    | grep -v -E "Warning: Permanently|WARNING: connection|store now|may need to be upgraded|post-quantum"
}

# Run a command inside the remote project dir.
dze_run() {
  dze_ssh "cd '$DZE_REMOTE' && $*"
}

# Upload given paths (relative to local project root) to the server, preserving tree.
# Usage: dze_up src tests configs experiments _tools
dze_up() {
  tar -czf - -C "$DZE_LOCAL" "$@" \
    | ssh -i "$DZE_KEY" -p "$DZE_PORT" $DZE_SSH_OPTS "$DZE_HOST" \
      "mkdir -p '$DZE_REMOTE' && tar -xzf - -C '$DZE_REMOTE'" \
      2>&1 | grep -v -E "Warning: Permanently|WARNING: connection|store now|may need to be upgraded|post-quantum"
  echo "[dze_up] uploaded: $*"
}

# Download given paths (relative to remote project root) into the local tree.
# Usage: dze_down results experiments/e1_heat1d/figures
dze_down() {
  ssh -i "$DZE_KEY" -p "$DZE_PORT" $DZE_SSH_OPTS "$DZE_HOST" \
    "cd '$DZE_REMOTE' && tar -czf - $*" 2>/dev/null \
    | tar -xzf - -C "$DZE_LOCAL"
  echo "[dze_down] downloaded: $*"
}

# Run python in the remote project dir inside the base conda env (numpy/scipy/mpl/torch/jax).
dze_py() { dze_run "source ~/miniconda3/etc/profile.d/conda.sh && conda activate base && $*"; }

# Submit a SLURM job script that already lives on the server.
dze_sbatch() { dze_run "sbatch $*"; }
