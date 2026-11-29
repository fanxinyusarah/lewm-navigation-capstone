#!/bin/bash
#SBATCH --job-name=peer-unseen-plan
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/peer-unseen-plan-%A_%a.out
set -euo pipefail
export VALIDATION_SCENE="${SCENE:-ARNzJeq3xxb}"
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export PYTHONPATH=/scratch/xf810/lewm_data/b1_geometry_audit:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
cd /scratch/xf810/nav/le-wm-nav-action
models=(s4_xyt_fs8_h3_seed3072 s5inv_xyt_fs8_h3_w1_seed3072 s4_xyt_fs8_h3_seed1 s5inv_xyt_fs8_h3_w1_seed1 s4_xyt_fs8_h3_seed2 s5inv_xyt_fs8_h3_w1_seed2)
idx="${SLURM_ARRAY_TASK_ID:-0}"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/peer_unseen_plan.py --model "${models[$idx]}" --episodes "${EPISODES:-1}" --output "/scratch/xf810/lewm_runs/diagnostics/peer_unseen_plan_${SLURM_JOB_ID}_${idx}.json"
