#!/bin/bash
#SBATCH --job-name=mp3d-scene-inventory
#SBATCH --partition=cs
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-scene-inventory-%j.out
set -euo pipefail
export SCENE_AUDIT_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/mp3d_scene_inventory_${SLURM_JOB_ID}.json"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/audit_scene_n1_archive.py
