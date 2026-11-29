#!/bin/bash
#SBATCH --job-name=own-endpoint-heads
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-endpoint-heads-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
geometry=/scratch/xf810/lewm_data/b1_geometry_audit
study=/scratch/xf810/lewm_data/own_calibration_20261114/endpoint_heads_20261127
export PYTHONPATH="$study:$geometry:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
index="${SLURM_ARRAY_TASK_ID:-0}"
seeds=(3072 1 2)
seed="${seeds[index]}"
model="own_b1_rollout4_control_s${seed}_24604090_$((index * 3))/weights_epoch_10.pt"
cd "$repo"

train() {
    "$python" -u "$study/train_endpoint_heads.py" --model "$model" --seed "$seed" \
        --train-count "$1" --val-count "$2" --epochs "$3" --output "$diag/endpoint_heads_train_${job}_${index}.json"
}

evaluate() {
    export VALIDATION_SCENE="$1"
    local episode_count="$2" train_job="$3" rank baseline
    case "$VALIDATION_SCENE" in
        JF19kD82Mey) rank=24710355; baseline=24710356 ;;
        jtcxE69GiFV) rank=24710357; baseline=24710358 ;;
        *) echo "Unsupported scene: $VALIDATION_SCENE" >&2; exit 1 ;;
    esac
    local run="$diag/endpoint_heads_eval_${job}_${index}_${VALIDATION_SCENE}.json"
    local metadata="$diag/endpoint_heads_train_${train_job}_${index}.json"
    "$python" -u "$study/closed_loop_long_pilot.py" --model "$model" --planning-horizon 4 \
        --episodes "$episode_count" --endpoint-heads "${metadata%.json}.pt" --output "$run"
    /usr/bin/python3 "$study/summarize_endpoint_heads.py" --runs "$run" --training "$metadata" \
        --baselines "$diag/rollout4_closed_${baseline}_$((index * 3)).json" \
        --ranking "$diag/rollout4_rank_$rank.json" --episodes "$episode_count" \
        --output "$diag/endpoint_heads_check_${job}_${index}_${VALIDATION_SCENE}.json"
}

case "${MODE:-smoke}" in
    smoke)
        train 256 128 2
        evaluate JF19kD82Mey 2 "$job"
        evaluate jtcxE69GiFV 2 "$job"
        ;;
    train) train 20000 4000 15 ;;
    evaluate) evaluate "${SCENE:?}" 40 "${TRAIN_JOB:?}" ;;
    *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
esac
