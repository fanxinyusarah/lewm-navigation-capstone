#!/bin/bash
#SBATCH --job-name=lewm-f5-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-f5-eval-%j.out
set -euo pipefail
seed="${1:?seed required}"
mode="${2:-full}"
representation="${3:-continuous}"
repo=/scratch/xf810/nav/le-wm-nav-action
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
extra=()
if [ "$mode" = smoke ]; then extra=(--max-batches 2); fi
if [ "$mode" != smoke ] && [ "$mode" != full ]; then exit 2; fi
if [ "$representation" != continuous ] && [ "$representation" != discrete ]; then exit 2; fi
/scratch/xf810/envs/lewm310/bin/python nav_lewm/evaluate_f5.py \
  --seed "$seed" --representation "$representation" \
  --output "/scratch/xf810/lewm_runs/evaluations/f5_${representation}_${mode}_s${seed}_${SLURM_JOB_ID}.json" "${extra[@]}"
