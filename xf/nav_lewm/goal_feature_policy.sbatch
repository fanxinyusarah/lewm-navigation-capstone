#!/bin/bash
#SBATCH --job-name=goal-feature-policy
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/goal-feature-policy-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/own_calibration_20261114
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export VALIDATION_SCENE="${SCENE:-JF19kD82Mey}"
export MAGNUM_LOG=quiet
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
cd "$repo"
case "${MODE:-smoke}" in
  smoke)
    "$python" -u "$scripts/goal_feature_policy.py" --train-pairs 1024 --val-pairs 256 --epochs 2 \
      --output "$diag/goal_feature_training_$SLURM_JOB_ID.json"
    "$python" -u "$scripts/eval_goal_feature_policy.py" --episodes 1 \
      --checkpoint "$diag/goal_feature_training_$SLURM_JOB_ID.pt" \
      --output "$diag/goal_feature_navigation_$SLURM_JOB_ID.json"
    ;;
  train)
    "$python" -u "$scripts/goal_feature_policy.py" --train-pairs 18000 --val-pairs 4000 --epochs 15 \
      --output "$diag/goal_feature_training_$SLURM_JOB_ID.json"
    ;;
  evaluate)
    "$python" -u "$scripts/eval_goal_feature_policy.py" --episodes "${EPISODES:-40}" \
      --checkpoint "$diag/goal_feature_training_${TRAIN_JOB:?}.pt" \
      --output "$diag/goal_feature_navigation_$SLURM_JOB_ID.json"
    ;;
  near_goal)
    "$python" -u "$scripts/eval_goal_feature_policy.py" --episodes "${EPISODES:-40}" \
      --checkpoint "$diag/goal_feature_training_${TRAIN_JOB:?}.pt" --near-goal-scale 0.4 \
      --output "$diag/near_goal_stride_$SLURM_JOB_ID.json"
    ;;
  *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
esac
