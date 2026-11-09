#!/bin/bash
#SBATCH --job-name=b1-rep-diagnostics
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-rep-diagnostics-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
rep="${1:?rep required}"
seed="${2:?seed required}"
train_job="${3:?training job required}"
mode="${4:?smoke or full}"
case "$mode" in baseline) epoch=30; samples=1024 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/diagnose_b1_rep.py" --rep "$rep" \
 --model "b1rep_${rep}_s${seed}_${mode}_${train_job}/weights_epoch_${epoch}.pt" \
 --output "/scratch/xf810/lewm_runs/diagnostics/b1rep_diag_${rep}_s${seed}_${mode}_${train_job}.json" \
 --max-samples "$samples"
