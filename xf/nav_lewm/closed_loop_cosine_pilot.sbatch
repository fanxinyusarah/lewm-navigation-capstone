#!/bin/bash
#SBATCH --job-name=own-cosine-closed-loop
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-cosine-closed-loop-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export VALIDATION_SCENE="${SCENE:-JF19kD82Mey}"
/usr/bin/python3 -c 'import json,os; s=json.load(open("/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json")); v=os.environ["VALIDATION_SCENE"]; assert v in s["val"] and v not in s["train"], "scene not held out for own model"'
export PYTHONPATH=/scratch/xf810/lewm_data/b1_geometry_audit:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
cd /scratch/xf810/nav/le-wm-nav-action
seeds=(3072 1 2)
idx="${SLURM_ARRAY_TASK_ID:-0}"
seed="${seeds[$((idx/2))]}"; if (( idx % 2 == 0 )); then kind=control; else kind=rollout; fi
mapfile -t matches < <(compgen -G "$STABLEWM_HOME/checkpoints/own_b1_rollout2_10k_${kind}_s${seed}_*/weights_epoch_10.pt" || true)
if [ "${#matches[@]}" -ne 1 ]; then printf 'Expected one checkpoint, found %s\n' "${#matches[@]}"; exit 1; fi
model="$(basename "$(dirname "${matches[0]}")")/weights_epoch_10.pt"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/own_calibration_20261114/closed_loop_cosine_pilot.py \
 --model "$model" --episodes "${EPISODES:-1}" \
 --output "/scratch/xf810/lewm_runs/diagnostics/own_cosine_closed_loop_${SLURM_JOB_ID}_${idx}.json"
