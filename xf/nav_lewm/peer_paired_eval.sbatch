#!/bin/bash
#SBATCH --job-name=peer-b1-paired
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/peer-b1-paired-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export PYTHONPATH=/scratch/xf810/lewm_data/b1_geometry_audit:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd /scratch/xf810/nav/le-wm-nav-action
names=(s4_xyt_fs8_h3_seed3072 s5inv_xyt_fs8_h3_w1_seed3072 s4_xyt_fs8_h3_seed1 s5inv_xyt_fs8_h3_w1_seed1 s4_xyt_fs8_h3_seed2 s5inv_xyt_fs8_h3_w1_seed2)
run="${names[$SLURM_ARRAY_TASK_ID]}"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/peer_paired_eval.py --run "$run" --output "/scratch/xf810/lewm_runs/diagnostics/peer_paired_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
