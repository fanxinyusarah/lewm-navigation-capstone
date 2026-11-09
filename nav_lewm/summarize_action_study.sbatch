#!/bin/bash
# Submit with afterok dependencies on all three final A3 evaluations.
#SBATCH --job-name=lewm-action-report
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-action-report-%j.out
set -euo pipefail
cd /scratch/xf810/nav/le-wm-nav-action
/scratch/xf810/envs/lewm310/bin/python nav_lewm/summarize_action_study.py \
  --evaluations /scratch/xf810/lewm_runs/evaluations \
  --logs /scratch/xf810/nav/le-wm-nav-action/logs \
  --output-dir "/scratch/xf810/lewm_runs/reports/action_study_${SLURM_JOB_ID}"
