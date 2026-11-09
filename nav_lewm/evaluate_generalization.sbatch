#!/bin/bash
#SBATCH --job-name=lewm-gen-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-gen-eval-%j.out
set -euo pipefail
seed="${1:?seed required}"
case "$seed" in ''|*[!0-9]*) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python nav_lewm/evaluate_generalization.py \
  --seed "$seed" --output "/scratch/xf810/lewm_runs/diagnostics/generalization_v2_s${seed}_${SLURM_JOB_ID}.json"
