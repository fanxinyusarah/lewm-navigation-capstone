#!/bin/bash
#SBATCH --job-name=own-b1-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-b1-eval-%j.out
set -euo pipefail
train_job="${1:?training job ID required}"
mode="${2:-full}"
case "$mode" in smoke) epoch=1; samples=64 ;; full) epoch=10; samples=3200 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/evaluate_own_b1.py" \
 --b1-model "own_b1_${mode}_${train_job}/weights_epoch_${epoch}.pt" \
 --output "/scratch/xf810/lewm_runs/diagnostics/own_b1_vs_baseline_${mode}_${train_job}.json" --max-samples "$samples"
