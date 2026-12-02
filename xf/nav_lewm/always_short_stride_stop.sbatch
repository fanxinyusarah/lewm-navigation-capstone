#!/bin/bash
#SBATCH --job-name=rgbd-always-short
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/rgbd-always-short-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data
study="$data/own_calibration_20261114/always_short_stride_stop_20261129"
additional="$data/own_calibration_20261114/stride_stop_new_scenes_20261129"
geometry="$data/own_calibration_20261114/geometry_stop_20261129"
export PYTHONPATH="$additional:$geometry:$data/b1_geometry_audit:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
export NAV_GEOMETRY_DEPTH=1
export NAV_ADDITIONAL_VALIDATION=1
unset NAV_TRAIN_MESH
job="${SLURM_ARRAY_JOB_ID:?}"
index="${SLURM_ARRAY_TASK_ID:?}"
diag="$STABLEWM_HOME/diagnostics"
case "$index" in
    0) export VALIDATION_SCENE=JF19kD82Mey; archive=visual_stride_eval_24879223 ;;
    1) export VALIDATION_SCENE=jtcxE69GiFV; archive=visual_stride_eval_24879223 ;;
    2) export VALIDATION_SCENE=Z6MFQCViBuw; archive=stride_new_scenes_eval_25078498 ;;
    3) export VALIDATION_SCENE=sKLMLpTHeUy; archive=stride_new_scenes_eval_25078498 ;;
    *) echo "Unsupported scene index: $index" >&2; exit 1 ;;
esac
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$study/collect_always_short_pnp.py" \
    --bridge "$additional/mp3d_calibrated_bridge.py" --archive "$diag/${archive}_${VALIDATION_SCENE}.json" \
    --episodes "${EPISODES:-100}" --output "$diag/always_short_eval_${job}_${VALIDATION_SCENE}.json"
