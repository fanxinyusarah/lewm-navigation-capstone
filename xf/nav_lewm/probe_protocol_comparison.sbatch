#!/bin/bash
#SBATCH --job-name=lewm-probe-protocol
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-probe-protocol-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
model="${1:?model required}"
train_n="${2:?train count required}"
val_n="${3:?val count required}"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
cd /scratch/xf810/nav/le-wm-nav-action
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/probe_protocol_comparison.py \
 --model "$model" --train-samples "$train_n" --val-samples "$val_n" \
 --output "/scratch/xf810/lewm_runs/diagnostics/probe_protocol_${SLURM_JOB_ID}.json"
