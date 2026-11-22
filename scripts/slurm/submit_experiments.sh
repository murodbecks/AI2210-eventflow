#!/usr/bin/env bash
# Submit one Slurm array task per (experiment, seed) of run_experiments.py.
#
# Usage:
#   scripts/slurm/submit_experiments.sh <selection flags> [-- <extra sbatch flags>]
#
#   scripts/slurm/submit_experiments.sh --only E5-full,E6-rows-since
#   scripts/slurm/submit_experiments.sh --tag hyperparam --seeds 42,43
#   scripts/slurm/submit_experiments.sh --only H1-depth8 -- --mem=64G --time=04:00:00
#   DRY_RUN=1 scripts/slurm/submit_experiments.sh --only E5-full   # print, don't submit
#   MAX_PARALLEL=2 scripts/slurm/submit_experiments.sh --tag sequence  # <= 2 tasks at once
#
# Tasks run independently (in parallel when the cluster allows). They share
# one wandb group per experiment ("<name>@fv<version>"), so there is nothing
# to stitch together afterwards: compare with `uv run python scripts/summarize.py`.
#
# Jobs run the code in this checkout *when they start*, not when submitted:
# don't edit code while tasks are queued. Each record stores the git commit
# and a dirty flag so you can tell.

set -euo pipefail
cd "$(dirname "$0")/../.."

select_args=()
sbatch_args=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--" ]]; then
        shift
        sbatch_args=("$@")
        break
    fi
    select_args+=("$1")
    shift
done

n_tasks="$(uv run --no-sync python scripts/run_experiments.py "${select_args[@]}" --count-tasks | tail -n 1)"
if ! [[ "${n_tasks}" =~ ^[0-9]+$ ]] || (( n_tasks == 0 )); then
    echo "No tasks selected (got: ${n_tasks})." >&2
    exit 1
fi

if ! git diff --quiet HEAD -- eventflow scripts configs; then
    echo "WARNING: uncommitted changes in eventflow/, scripts/ or configs/." >&2
    echo "         Runs will be recorded as git_dirty; commit first to make them reproducible." >&2
fi

mkdir -p logs/slurm
array="0-$((n_tasks - 1))"
if [[ -n "${MAX_PARALLEL:-}" ]]; then
    array="${array}%${MAX_PARALLEL}"  # Slurm array throttle
fi
cmd=(sbatch --array="${array}" "${sbatch_args[@]}" scripts/slurm/experiment.sbatch "${select_args[@]}")
echo "${n_tasks} task(s): ${cmd[*]}"
if [[ -n "${DRY_RUN:-}" ]]; then
    exit 0
fi
"${cmd[@]}"
echo "Logs: logs/slurm/   Monitor: squeue -u ${USER}"
