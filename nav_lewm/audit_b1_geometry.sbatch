#!/bin/bash
#SBATCH --job-name=b1-geometry-audit
#SBATCH --partition=cs
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-geometry-audit-%j.out
set -euo pipefail
export AUDIT_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/b1_geometry_audit_${SLURM_JOB_ID}.json"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/audit_b1_geometry.py
