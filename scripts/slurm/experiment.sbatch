#!/usr/bin/env bash
# One Slurm array task = one (experiment, seed) pair of run_experiments.py.
# Submit through scripts/slurm/submit_experiments.sh, which sizes --array to
# the number of tasks; arguments after the script name are the same selection
# flags as run_experiments.py (--only / --tag / --seeds / --no-wandb).
#
# Resources below are defaults for one CatBoost run on the full data (GPU
# training takes ~2 min; peak memory measured at ~9.4 GB). ws-ia caps each
# user at 24 CPUs / ~110 GB in total (QOS ia-std), and every ws-ia node has
# one GPU. Override any of them at submit time, e.g.
#   scripts/slurm/submit_experiments.sh --only H1-depth8 -- --mem=64G --time=04:00:00
#
#SBATCH --job-name=eventflow
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?run this through sbatch}"

# This cluster does not hide GPUs a job was not given (no device cgroups).
# Never touch one we were not allocated, e.g. when submitted with --gres=none.
if [[ -z "${SLURM_GPUS_ON_NODE:-}" || "${SLURM_GPUS_ON_NODE}" == "0" ]]; then
    export CUDA_VISIBLE_DEVICES=""
fi

echo "task ${SLURM_ARRAY_TASK_ID} of array ${SLURM_ARRAY_JOB_ID} on $(hostname)" \
    "| gpus=${CUDA_VISIBLE_DEVICES:-none} | args: $*"
# --no-sync: parallel tasks must not all try to re-sync the shared .venv.
exec uv run --no-sync python scripts/run_experiments.py "$@" \
    --task-index "${SLURM_ARRAY_TASK_ID:?not an array job}"
