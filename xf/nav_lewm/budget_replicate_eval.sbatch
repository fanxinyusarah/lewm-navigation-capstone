#!/bin/bash
#SBATCH --job-name=b1-budget-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-budget-eval-%j.out
set -euo pipefail
kind="${1:?}"; train_job="${2:?}"; seed="${3:?}"
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/evaluate_b1_rep.py" --rep xyt \
  --model "budget10k_${kind}_s${seed}_${train_job}/weights_epoch_100.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/budget10k_${kind}_s${seed}_${train_job}.json" --max-samples 3200
