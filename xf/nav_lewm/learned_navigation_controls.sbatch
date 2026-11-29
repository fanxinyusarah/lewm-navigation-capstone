#!/bin/bash
#SBATCH --job-name=nav-learned-control
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/nav-learned-control-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data
study="$data/own_calibration_20261114/learned_controls_20261127"
export PYTHONPATH="$study:$data/b1_geometry_audit:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
index="${SLURM_ARRAY_TASK_ID:-0}"
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
cd "$repo"

fit() {
    "$python" -u "$study/fit_navigation_controls.py" \
        --inputs "$diag/learned_control_collect_${DATA_JOB:?}_0.pt" "$diag/learned_control_collect_${DATA_JOB}_1.pt" \
        --epochs "$1" --output "$diag/learned_control_fit_${job}.json"
}

evaluate() {
    unset NAV_TRAIN_MESH
    export VALIDATION_SCENE="$1"
    local count="$2" fit_job="$3" rank baseline
    case "$VALIDATION_SCENE" in
        JF19kD82Mey) rank=24710355; baseline=24710356 ;;
        jtcxE69GiFV) rank=24710357; baseline=24710358 ;;
        *) echo "Unsupported scene: $VALIDATION_SCENE" >&2; exit 1 ;;
    esac
    local raw="$diag/learned_control_eval_${job}_${VALIDATION_SCENE}.json"
    "$python" -u "$study/run_navigation_controls.py" --bridge "$study/mp3d_calibrated_bridge.py" --output "$raw" \
        --episodes "$count" --bundle "$diag/learned_control_fit_${fit_job}.pt"
    /usr/bin/python3 "$study/summarize_navigation_controls.py" --run "$raw" \
        --baseline "$diag/rollout4_closed_${baseline}_0.json" --ranking "$diag/rollout4_rank_${rank}.json" \
        --fit "$diag/learned_control_fit_${fit_job}.json" --episodes "$count" \
        --output "$diag/learned_control_summary_${job}_${VALIDATION_SCENE}.json"
}

case "${MODE:?}" in
    collect)
        case "$index" in
            0)
                export VALIDATION_SCENE=17DRP5sb8fy
                export NAV_TRAIN_MESH="$data/mp3d_official_example/train_example/17DRP5sb8fy/17DRP5sb8fy.glb"
                ;;
            1)
                export VALIDATION_SCENE=5q7pvUzZiYa
                export NAV_TRAIN_MESH="$data/own_calibration_mesh_20261114/5q7pvUzZiYa/5q7pvUzZiYa_raw.glb"
                ;;
            *) echo "Unsupported collection index: $index" >&2; exit 1 ;;
        esac
        "$python" -u "$study/run_navigation_controls.py" --bridge "$study/mp3d_calibrated_bridge.py" \
            --episodes "${EPISODES:?}" --output "$diag/learned_control_collect_${job}_${index}.pt"
        ;;
    smoke_fit)
        fit 3
        evaluate JF19kD82Mey 4 "$job"
        evaluate jtcxE69GiFV 4 "$job"
        ;;
    fit) fit 35 ;;
    evaluate) evaluate "${SCENE:?}" 40 "${FIT_JOB:?}" ;;
    *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
esac
