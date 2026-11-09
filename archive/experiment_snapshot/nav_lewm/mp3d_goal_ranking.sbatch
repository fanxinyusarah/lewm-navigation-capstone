#!/bin/bash
#SBATCH --job-name=mp3d-goal-rank
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-goal-rank-%j.out
set -euo pipefail
stride="${1:?stride required}"
seed="${2:?seed required}"
job="${3:?checkpoint job required}"
mode="${4:-full}"
case "$mode" in smoke) samples=64 ;; full|long) samples=1024 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/navdp_mp3d_stride_study/evaluate_goal_ranking.py \
  --stride "$stride" --model "mp3d_f${stride}_s${seed}_${job}/weights_epoch_10.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/mp3d_goal_rank_f${stride}_s${seed}_${mode}.json" --max-samples "$samples"
