#!/bin/bash
#SBATCH --job-name=b1-validnorm-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-validnorm-eval-%j.out
set -euo pipefail
kind="${1:?}"; train_job="${2:?}"
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
root=/scratch/xf810/lewm_data/b1_geometry_audit
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
export PYTHONPATH="$root:$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$root/evaluate_b1_validnorm.py" --rep xyt \
 --model "validnorm_${kind}_s3072_${train_job}/weights_epoch_30.pt" \
 --output "/scratch/xf810/lewm_runs/diagnostics/validnorm_${kind}_s3072_${train_job}.json" --max-samples 3200
