#!/bin/bash
#SBATCH --job-name=own-action-corrected
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-action-corrected-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export VALIDATION_SCENE="${SCENE:-JF19kD82Mey}"
/usr/bin/python3 -c 'import json,os; s=json.load(open("/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json")); v=os.environ["VALIDATION_SCENE"]; assert v in s["val"] and v not in s["train"], "scene not held out for own model"'
export PYTHONPATH=/scratch/xf810/lewm_data/b1_geometry_audit:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
cd /scratch/xf810/nav/le-wm-nav-action
models=(budget10k_baseline_s3072_22484807 budget10k_b1_s3072_22484810 budget10k_baseline_s1_22500349 budget10k_b1_s1_22500354 budget10k_baseline_s2_22500360 budget10k_b1_s2_22500365)
idx="${SLURM_ARRAY_TASK_ID:-0}"
model="${models[$idx]}/weights_epoch_100.pt"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/own_calibration_20261114/direct_latent_action_corrected.py \
 --model "$model" --episodes "${EPISODES:-1}" \
 --output "/scratch/xf810/lewm_runs/diagnostics/own_action_corrected_${SLURM_JOB_ID}_${idx}.json"
