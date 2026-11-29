#!/bin/bash
#SBATCH --job-name=stride-stop-ablation
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/stride-stop-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data
study="$data/own_calibration_20261114/stride_stop_20261129"
geometry="$data/own_calibration_20261114/geometry_stop_20261129"
export PYTHONPATH="$study:$geometry:$data/b1_geometry_audit:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
export NAV_GEOMETRY_DEPTH=1
unset NAV_TRAIN_MESH
job="${SLURM_ARRAY_JOB_ID:?}"
index="${SLURM_ARRAY_TASK_ID:?}"
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
case "$index" in
    2) export VALIDATION_SCENE=JF19kD82Mey ;;
    3) export VALIDATION_SCENE=jtcxE69GiFV ;;
    *) echo "Unsupported replay index: $index" >&2; exit 1 ;;
esac
cd "$repo"
raw="$diag/stride_stop_normal_${job}_${VALIDATION_SCENE}.json"
archive="$diag/visual_stride_eval_24879223_${VALIDATION_SCENE}.json"
"$python" -u "$study/collect_normal_stride_pnp.py" --bridge "$geometry/mp3d_calibrated_bridge.py" \
    --archive "$archive" --episodes "${EPISODES:-100}" --output "$raw"
/usr/bin/python3 "$study/summarize_stride_stop.py" --normal "$raw" --archive "$archive" \
    --switched "$diag/geometry_frames_25004492_${index}.json" --calibration "$diag/geometry_fit_25004493.json" \
    --output "$diag/stride_stop_summary_${job}_${VALIDATION_SCENE}.json"
