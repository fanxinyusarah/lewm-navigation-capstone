#!/bin/bash
#SBATCH --job-name=rgbd-new-scenes
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/rgbd-new-scenes-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data
study="$data/own_calibration_20261114/stride_stop_new_scenes_20261129"
geometry="$data/own_calibration_20261114/geometry_stop_20261129"
export PYTHONPATH="$study:$geometry:$data/b1_geometry_audit:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
export NAV_GEOMETRY_DEPTH=1
export NAV_ADDITIONAL_VALIDATION=1
unset NAV_TRAIN_MESH
job="${SLURM_ARRAY_JOB_ID:?}"
index="${SLURM_ARRAY_TASK_ID:?}"
diag="$STABLEWM_HOME/diagnostics"
case "$index" in
    0) export VALIDATION_SCENE=Z6MFQCViBuw ;;
    1) export VALIDATION_SCENE=sKLMLpTHeUy ;;
    *) echo "Unsupported additional scene index: $index" >&2; exit 1 ;;
esac
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$study/eval_new_scene_stride_stop.py" \
    --bridge "$study/mp3d_calibrated_bridge.py" --stride-gate "$diag/visual_stride_gate_24879221.pt" \
    --calibration "$diag/geometry_fit_25004493.json" --episodes "${EPISODES:-100}" \
    --output "$diag/stride_new_scenes_eval_${job}_${VALIDATION_SCENE}.json" \
    --summary "$diag/stride_new_scenes_summary_${job}_${VALIDATION_SCENE}.json"
