#!/bin/bash
#SBATCH --job-name=peer-unseen-check
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/peer-unseen-check-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
scenes=(ARNzJeq3xxb EU6Fwq7SyZv)
export VALIDATION_SCENE="${scenes[$SLURM_ARRAY_TASK_ID]}"
export MAGNUM_LOG=quiet
export CALIBRATION_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/peer_unseen_motion_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
root=/scratch/xf810/lewm_data/b1_geometry_audit
py=/scratch/xf810/envs/memnav-habitat-py39/bin/python
"$py" -u "$root/peer_unseen_smoke.py"
"$py" -u "$root/peer_unseen_gallery.py"
"$py" -u "$root/peer_unseen_calibration.py"
