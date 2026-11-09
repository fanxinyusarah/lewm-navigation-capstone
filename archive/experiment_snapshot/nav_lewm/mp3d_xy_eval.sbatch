#!/bin/bash
#SBATCH --job-name=mp3d-xy-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-xy-eval-%j.out
set -euo pipefail
stride="${1:?stride required}"
seed="${2:?seed required}"
xyjob="${3:?xy job required}"
xytjob="${4:?xyt job required}"
mode="${5:-full}"
case "$mode" in smoke) epoch=1; samples=64 ;; full) epoch=10; samples=3200 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/navdp_mp3d_stride_study/evaluate_mp3d_xy.py \
  --stride "$stride" --xy-model "mp3d_xy_f${stride}_s${seed}_${xyjob}/weights_epoch_${epoch}.pt" \
  --xyt-model "mp3d_f${stride}_s${seed}_${xytjob}/weights_epoch_10.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/mp3d_xy_vs_xyt_f${stride}_s${seed}_${mode}.json" --max-samples "$samples"
