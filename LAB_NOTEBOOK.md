# Lab Notebook — `rfm-digital-twin`

Append-only decision & failure log (HANDOFF Section 7). Newest entries at the bottom of each phase.

---

### [2026-06-16 08:30] Phase0.1 — Environment & execution topology decided
- **Context / goal:** Establish the local-authoring / remote-execution loop required by the operator (code authored locally in `D:\pycharm\project\Digital Twin`, executed on HPC `dzeshell.hpccube.com`, results pulled back).
- **Decision taken:** Author all source locally; sync via `tar`-over-`ssh` (local Git-Bash has no `rsync`); run light jobs on the SLURM login node, heavier sweeps via `sbatch`. Server `base` conda env (py3.11, numpy 2.3.5, scipy 1.16.3, matplotlib 3.10.8, torch 2.4.0+cu121, jax 0.5.3) covers core + PINN baseline. Remote project root: `/work/home/zhaoteng_sciai/rfm-digital-twin`.
- **Rationale:** Minimises moving parts; `base` already has every dependency, avoiding fragile env builds on a 95%-full `/work` filesystem.
- **Result / consequence:** `_tools/dze_env.sh` provides `dze_ssh/dze_run/dze_up/dze_down/dze_sbatch`.
- **Status:** resolved.

### [2026-06-16 08:45] Phase2.1 — Core engine design (1D) frozen for first build
- **Context / goal:** Implement the closed-form Bayesian RFM engine (HANDOFF Section 2.1).
- **Decision taken:** PDE-exact heat-1D features `phi_k(x,t;kappa)=sin(k*pi*x)*exp(-kappa*(k*pi)^2*(t-t0))` (BC + PDE satisfied exactly → no BC/PDE rows). Weighted-LS rows = {IC, sensor, Tikhonov}. Whitened QR gives `mu=R^{-1}Q^T b`, `Sigma=(R^T R)^{-1}`. Rank-1 Kalman for online; block propagation injects previous posterior as whitened soft-IC with mandatory `sigma_Q` inflation. Prequential (one-step-ahead) marginal likelihood for kappa.
- **Rationale:** Matches the square-root information-filter framing; PDE-exact basis is the cleanest H1 conditioning test.
- **Result / consequence:** modules under `src/rfmdt/`.
- **Status:** open (pending server verification).
