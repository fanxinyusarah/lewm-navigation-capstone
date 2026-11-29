#!/bin/bash
#SBATCH --job-name=own-b1-rollout2-10k
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-b1-rollout2-10k-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
own=/scratch/xf810/lewm_data/own_calibration_20261114
data=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt
if [ "${MODE:-smoke}" = smoke ]; then
 weight=0.1; kind=smoke; seed=3072; epochs=1; batches=10; valbatches=5
else
 idx="${SLURM_ARRAY_TASK_ID:?}"; seeds=(3072 1 2); seed="${seeds[$((idx / 2))]}"; if (( idx % 2 == 0 )); then weight=0.0;kind=control;else weight=0.1;kind=rollout;fi
 epochs=10; batches=1000; valbatches=20
fi
run="own_b1_rollout2_10k_${kind}_s${seed}_${SLURM_JOB_ID}"
export PYTHONPATH="$own:$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$own/train_b1_multistep.py" data=nav_continuous \
 "data.dataset.name=$data/nav_waypoint8_train.h5" "data.validation_dataset.name=$data/nav_waypoint8_val.h5" \
 data.dataset.frameskip=1 data.validation_dataset.frameskip=1 num_preds=2 +inverse_weight=1.0 +b1_rep=xyt \
 "+multistep_weight=$weight" "output_model_name=$run" "subdir=$run" "seed=$seed" "trainer.max_epochs=$epochs" \
 +trainer.log_every_n_steps=1 "+trainer.limit_train_batches=$batches" "+trainer.limit_val_batches=$valbatches" \
 loader.batch_size=32 loader.num_workers=6 loader.persistent_workers=true loader.prefetch_factor=2 loader.pin_memory=true
test -s "$STABLEWM_HOME/checkpoints/$run/weights_epoch_${epochs}.pt"
