#!/bin/bash
#SBATCH --job-name=xyt-goal-ranking
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/xyt-goal-ranking-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
cd /scratch/xf810/nav/le-wm-nav-action
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/evaluate_xyt_goal_rank.py \
 --model "${1:?model required}" --max-samples "${2:?sample count required}" \
 --output "/scratch/xf810/lewm_runs/diagnostics/xyt_goal_rank_${SLURM_JOB_ID}.json"
