#!/bin/bash
#SBATCH --job-name=mp3d-candidate-audit
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-candidate-audit-%j.out
set -euo pipefail
export VALIDATION_SCENE="${3:?scene required}"
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
model="${1:?checkpoint path relative to checkpoints}"
episodes="${2:?number of episodes}"
repo=/scratch/xf810/nav/le-wm-nav-action
dir=/scratch/xf810/lewm_data/b1_geometry_audit
export PYTHONPATH="$dir:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$dir/mp3d_candidate_audit.py" \
 --model "$model" --episodes "$episodes" \
 --output "/scratch/xf810/lewm_runs/diagnostics/mp3d_candidate_audit_${SLURM_JOB_ID}.json"
