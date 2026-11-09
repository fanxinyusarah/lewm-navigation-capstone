#!/bin/bash
# Full held-out A3 evaluation; requires matching continuous and no-action A3 checkpoints.
#SBATCH --job-name=lewm-waypoint5-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-waypoint5-eval-%j.out
set -euo pipefail
seed="${1:?seed required}"
repo=/scratch/xf810/nav/le-wm-nav-action
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python nav_lewm/evaluate_f5.py \
  --seed "$seed" --representation continuous \
  --data-root /scratch/xf810/lewm_data/interndata_v05mini_7scene_waypoint5_hdf5 \
  --dataset-stem nav_waypoint5 --model-prefix lewm_vlnce7_waypoint5 --frameskip 1 \
  --output "/scratch/xf810/lewm_runs/evaluations/waypoint5_full_s${seed}_${SLURM_JOB_ID}.json"
