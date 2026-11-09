#!/bin/bash
#SBATCH --job-name=validation-scene-audit
#SBATCH --partition=cs
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/validation-scene-audit-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export VALIDATION_SCENE_AUDIT_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/validation_scene_audit_${SLURM_JOB_ID}.json"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/audit_validation_scene.py
