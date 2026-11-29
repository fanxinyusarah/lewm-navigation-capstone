#!/bin/bash
#SBATCH --job-name=visual-stop
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/visual-stop-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data
study="$data/own_calibration_20261114/visual_stop_20261128"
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
            *) echo "Unsupported collection scene index: $index" >&2; exit 1 ;;
        esac
        "$python" -u "$study/eval_visual_stop.py" --bridge "$study/mp3d_calibrated_bridge.py" \
            --stride-gate "$stride" --episodes "${EPISODES:?}" --output "$diag/visual_stop_collect_${job}_${index}.pt"
        ;;
    fit)
        "$python" -u "$study/fit_visual_stop.py" --collections \
            "$diag/visual_stop_collect_${DATA_JOB:?}_0.pt" "$diag/visual_stop_collect_${DATA_JOB}_1.pt" \
            --supplemental "$diag/learned_control_collect_24843843_0.pt" "$diag/learned_control_collect_24843843_1.pt" \
            --epochs "${EPOCHS:-40}" --output "$diag/visual_stop_fit_${job}.json"
        ;;
    evaluate)
        case "$index" in
            0) export VALIDATION_SCENE=JF19kD82Mey ;;
            1) export VALIDATION_SCENE=jtcxE69GiFV ;;
            *) echo "Unsupported evaluation scene index: $index" >&2; exit 1 ;;
        esac
        raw="$diag/visual_stop_eval_${job}_${VALIDATION_SCENE}.json"
        fit="$diag/visual_stop_fit_${FIT_JOB:?}.json"
        count="${EPISODES:?}"
        "$python" -u "$study/eval_visual_stop.py" --bridge "$study/mp3d_calibrated_bridge.py" \
            --stride-gate "$stride" --stop-model "${fit%.json}.pt" --episodes "$count" --output "$raw"
        /usr/bin/python3 "$study/summarize_visual_stop.py" --run "$raw" --fit "$fit" --episodes "$count" \
            --archive "$diag/visual_stride_eval_24879223_${VALIDATION_SCENE}.json" \
            --output "$diag/visual_stop_summary_${job}_${VALIDATION_SCENE}.json"
        ;;
    *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
esac
