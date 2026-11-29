#!/bin/bash
#SBATCH --job-name=own-b1-rollout2-10k-eval20k
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-b1-rollout2-10k-eval20k-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/b1_geometry_audit
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
idx="${SLURM_ARRAY_TASK_ID:?}"; seeds=(3072 1 2);seed="${seeds[$((idx/2))]}";if (( idx % 2 == 0 ));then kind=control;else kind=rollout;fi
mapfile -t matches < <(compgen -G "$STABLEWM_HOME/checkpoints/own_b1_rollout2_10k_${kind}_s${seed}_*/weights_epoch_10.pt" || true)
if [ "${#matches[@]}" -ne 1 ]; then printf 'Expected exactly one trained checkpoint, found %s\n' "${#matches[@]}"; exit 1; fi
model="$(basename "$(dirname "${matches[0]}")")/weights_epoch_10.pt"
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/normalized_10k_eval.py" --rep xyt --model "$model" \
 --output "/scratch/xf810/lewm_runs/diagnostics/own_b1_rollout2_10k_eval20k_${SLURM_ARRAY_JOB_ID}_${idx}.json" --max-samples 20000
