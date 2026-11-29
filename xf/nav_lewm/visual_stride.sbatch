#!/bin/bash
#SBATCH --job-name=visual-stride
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/visual-stride-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data
study="$data/own_calibration_20261114/visual_stride_20261128"
export PYTHONPATH="$study:$data/b1_geometry_audit:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
unset NAV_TRAIN_MESH
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
cd "$repo"

case "${MODE:?}" in
    fit)
        "$python" -u "$study/visual_stride_gate.py" --inputs \
            "$diag/learned_control_collect_24843843_0.pt" "$diag/learned_control_collect_24843843_1.pt" \
            --output "$diag/visual_stride_gate_${job}.json"
        ;;
    evaluate)
        case "${SLURM_ARRAY_TASK_ID:?}" in
            0) export VALIDATION_SCENE=JF19kD82Mey; previous=24843845 ;;
            1) export VALIDATION_SCENE=jtcxE69GiFV; previous=24843846 ;;
            *) echo "Unsupported evaluation scene index: $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
        esac
        count="${EPISODES:?}"
        raw="$diag/visual_stride_eval_${job}_${VALIDATION_SCENE}.json"
        calibration="$diag/visual_stride_gate_${FIT_JOB:?}.json"
        "$python" -u "$study/eval_visual_stride.py" --bridge "$study/mp3d_calibrated_bridge.py" \
            --gate "${calibration%.json}.pt" --episodes "$count" --output "$raw"
        /usr/bin/python3 "$study/summarize_visual_stride.py" --run "$raw" --calibration "$calibration" \
            --archive "$diag/learned_control_eval_${previous}_${VALIDATION_SCENE}.json" --episodes "$count" \
            --output "$diag/visual_stride_summary_${job}_${VALIDATION_SCENE}.json"
        ;;
    *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
esac
