#!/bin/bash
#SBATCH --job-name=own-h4-oracle
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-h4-oracle-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
geometry=/scratch/xf810/lewm_data/b1_geometry_audit
study=/scratch/xf810/lewm_data/own_calibration_20261114/oracle_closed_20261127
export PYTHONPATH="$study:$geometry:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export VALIDATION_SCENE="${SCENE:?}"
export MAGNUM_LOG=quiet
case "$VALIDATION_SCENE" in
    JF19kD82Mey) rank=24710355; baseline=24710356 ;;
    jtcxE69GiFV) rank=24710357; baseline=24710358 ;;
    *) echo "Unsupported scene: $VALIDATION_SCENE" >&2; exit 1 ;;
esac
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
index="${SLURM_ARRAY_TASK_ID:-0}"
seeds=(3072 1 2)
seed="${seeds[index]}"
model="own_b1_rollout4_control_s${seed}_24604090_$((index * 3))/weights_epoch_10.pt"
output="$diag/closed_loop_oracles_${job}_${index}.json"
cd "$repo"
"$python" -u "$study/closed_loop_long_pilot.py" --episodes "${EPISODES:-40}" --planning-horizon 4 \
    --oracle-comparison --bridge "$study/mp3d_calibrated_bridge.py" --model "$model" --output "$output"
/usr/bin/python3 "$study/summarize_closed_loop_oracles.py" --runs "$output" \
    --baselines "$diag/rollout4_closed_${baseline}_$((index * 3)).json" \
    --ranking "$diag/rollout4_rank_$rank.json" --episodes "${EPISODES:-40}" \
    --output "$diag/closed_loop_oracles_check_${job}_${index}.json"
