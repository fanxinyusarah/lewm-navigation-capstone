#!/bin/bash
#SBATCH --job-name=lewm-rollout-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-rollout-eval-%j.out
set -euo pipefail
mode="${1:-full}"
seed="${2:-3072}"
case "$mode" in smoke|full) ;; *) exit 2 ;; esac
case "$seed" in ''|*[!0-9]*) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
extra=()
if [ "$mode" = smoke ]; then extra=(--max-batches 2); fi
/scratch/xf810/envs/lewm310/bin/python nav_lewm/evaluate_rollout.py \
  --seed "$seed" "${extra[@]}" \
  --output "/scratch/xf810/lewm_runs/diagnostics/rollout_${mode}_s${seed}_${SLURM_JOB_ID}.json"
