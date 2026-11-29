#!/bin/bash
#SBATCH --job-name=geometry-stop
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/geometry-stop-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data
study="$data/own_calibration_20261114/geometry_stop_20261129"
export PYTHONPATH="$study:$data/b1_geometry_audit:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
unset NAV_TRAIN_MESH
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
index="${SLURM_ARRAY_TASK_ID:-0}"
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
stride="$diag/visual_stride_gate_24879221.pt"
cd "$repo"

fit() {
    local data_job="$1" epochs="$2"
    "$python" -u "$study/fit_goal_geometry.py" --inputs "$diag/geometry_frames_${data_job}_0.json" \
        "$diag/geometry_frames_${data_job}_1.json" --epochs "$epochs" --output "$diag/geometry_fit_${job}.json"
}

summarize() {
    local replay_job="$1" fit_job="$2"
    "$python" -u "$study/evaluate_goal_geometry.py" --run "$diag/geometry_frames_${replay_job}_2.json" \
        --archive "$diag/visual_stop_eval_24936197_JF19kD82Mey.json" --old-fit "$diag/visual_stop_fit_24936196.json" \
        --bundle "$diag/geometry_fit_${fit_job}.pt" --output "$diag/geometry_summary_${job}_JF19kD82Mey.json"
    "$python" -u "$study/evaluate_goal_geometry.py" --run "$diag/geometry_frames_${replay_job}_3.json" \
        --archive "$diag/visual_stop_eval_24936197_jtcxE69GiFV.json" --old-fit "$diag/visual_stop_fit_24936196.json" \
        --bundle "$diag/geometry_fit_${fit_job}.pt" --output "$diag/geometry_summary_${job}_jtcxE69GiFV.json"
}

case "${MODE:?}" in
    extract)
        export NAV_GEOMETRY_DEPTH=1
        archive_args=()
        case "$index" in
            0)
                export VALIDATION_SCENE=17DRP5sb8fy
                export NAV_TRAIN_MESH="$data/mp3d_official_example/train_example/17DRP5sb8fy/17DRP5sb8fy.glb"
                ;;
            1)
                export VALIDATION_SCENE=5q7pvUzZiYa
                export NAV_TRAIN_MESH="$data/own_calibration_mesh_20261114/5q7pvUzZiYa/5q7pvUzZiYa_raw.glb"
                ;;
            2) export VALIDATION_SCENE=JF19kD82Mey ;;
            3) export VALIDATION_SCENE=jtcxE69GiFV ;;
            *) echo "Unsupported geometry scene index: $index" >&2; exit 1 ;;
        esac
        if (( index >= 2 )); then
            archive_args=(--archive "$diag/visual_stop_eval_24936197_${VALIDATION_SCENE}.json")
        fi
        "$python" -u "$study/collect_goal_geometry.py" --bridge "$study/mp3d_calibrated_bridge.py" \
            --stride-gate "$stride" --episodes "${EPISODES:?}" "${archive_args[@]}" \
            --output "$diag/geometry_frames_${job}_${index}.json"
        ;;
    smoke_fit)
        fit "${DATA_JOB:?}" 3
        summarize "$DATA_JOB" "$job"
        ;;
    fit) fit "${DATA_JOB:?}" 40 ;;
    summarize) summarize "${REPLAY_JOB:?}" "${FIT_JOB:?}" ;;
    *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
esac
