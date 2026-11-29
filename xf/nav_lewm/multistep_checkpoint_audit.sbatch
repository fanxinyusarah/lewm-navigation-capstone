#!/bin/bash
#SBATCH --job-name=own-multistep-epoch-audit
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-multistep-epoch-audit-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export PYTHONPATH=/scratch/xf810/lewm_data/b1_geometry_audit:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
export STABLEWM_HOME=/scratch/xf810/lewm_runs
idx="${SLURM_ARRAY_TASK_ID:-0}"
seeds=(3072 1 2); epochs=(1 3 6 10); mi=$((idx/4)); epoch="${epochs[$((idx%4))]}";seed="${seeds[$((mi/2))]}";if ((mi%2==0));then kind=control;else kind=rollout;fi
mapfile -t matches < <(compgen -G "$STABLEWM_HOME/checkpoints/own_b1_rollout2_10k_${kind}_s${seed}_*/weights_epoch_${epoch}.pt" || true)
if [ "${#matches[@]}" -ne 1 ]; then echo "Expected one checkpoint, found ${#matches[@]}";exit 1;fi
model="$(basename "$(dirname "${matches[0]}")")/weights_epoch_${epoch}.pt"
cd /scratch/xf810/nav/le-wm-nav-action
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/normalized_10k_eval.py --rep xyt --model "$model" --output "/scratch/xf810/lewm_runs/diagnostics/own_multistep_epoch_audit_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${idx}.json" --max-samples "${SAMPLES:-1024}"
