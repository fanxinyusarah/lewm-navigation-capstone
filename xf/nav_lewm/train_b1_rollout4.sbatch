#!/bin/bash
#SBATCH --job-name=own-b1-rollout4
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-b1-rollout4-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
geometry=/scratch/xf810/lewm_data/b1_geometry_audit
reps=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
study=/scratch/xf810/lewm_data/own_calibration_20261114/rollout4_20261126
data=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt
export PYTHONPATH="$study:$reps:$geometry:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export VALIDATION_SCENE="${SCENE:-JF19kD82Mey}"
export MAGNUM_LOG=quiet
python=/scratch/xf810/envs/lewm310/bin/python
diag="$STABLEWM_HOME/diagnostics"
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
index="${SLURM_ARRAY_TASK_ID:-2}"
seeds=(3072 1 2)
variants=(control rollout2 rollout4)
cd "$repo"

checkpoint() {
    local run_index="$1"
    local run_job="$2"
    local epoch="$3"
    printf 'own_b1_rollout4_%s_s%s_%s_%s/weights_epoch_%s.pt\n' \
        "${variants[run_index % 3]}" "${seeds[run_index / 3]}" "$run_job" "$run_index" "$epoch"
}

require_heldout_scene() {
    /usr/bin/python3 -c 'import json, os; split = json.load(open("/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json")); scene = os.environ["VALIDATION_SCENE"]; assert scene in split["val"] and scene not in split["train"]'
}

case "${MODE:-smoke}" in
    smoke|train|resume)
        epochs=10
        batches=1000
        val_batches=20
        if [ "${MODE:-smoke}" = smoke ]; then
            epochs=1
            batches=8
            val_batches=5
        fi
        run_job="$job"
        if [ "${MODE:-smoke}" = resume ]; then
            run_job="${TRAIN_JOB:?}"
            previous_log="$repo/logs/own-b1-rollout4-${run_job}_${index}.out"
            export LEWM_FULL_RESUME_CHECKPOINT
            LEWM_FULL_RESUME_CHECKPOINT=$(grep -E '\[atomic_save\] → .*last\.ckpt$' "$previous_log" | tail -1 | sed 's/.* → //')
            test -s "$LEWM_FULL_RESUME_CHECKPOINT"
            printf 'Resuming full training state from %s\n' "$LEWM_FULL_RESUME_CHECKPOINT"
        fi
        model=$(checkpoint "$index" "$run_job" "$epochs")
        run="${model%/*}"
        weight=0.1
        supervision=second
        case "${variants[index % 3]}" in
            control) weight=0.0 ;;
            rollout4) supervision=through_fourth ;;
        esac
        "$python" -u "$study/train_b1_multistep.py" data=nav_continuous \
            "data.dataset.name=$data/nav_waypoint8_train.h5" "data.validation_dataset.name=$data/nav_waypoint8_val.h5" \
            data.dataset.frameskip=1 data.validation_dataset.frameskip=1 num_preds=4 +inverse_weight=1.0 +b1_rep=xyt \
            "+multistep_weight=$weight" "+rollout_supervision=$supervision" \
            "output_model_name=$run" "subdir=$run" "seed=${seeds[index / 3]}" "trainer.max_epochs=$epochs" \
            +trainer.log_every_n_steps=1 "+trainer.limit_train_batches=$batches" "+trainer.limit_val_batches=$val_batches" \
            loader.batch_size=32 loader.num_workers=6 loader.persistent_workers=true loader.prefetch_factor=2 loader.pin_memory=true
        test -s "$STABLEWM_HOME/checkpoints/$model"
        if [ "${MODE:-smoke}" = smoke ]; then
            require_heldout_scene
            "$python" -u "$study/paired_horizon_multistep_10k.py" --episodes 1 --epochs 1 --models "$model" \
                --output "$diag/rollout4_rank_$job.json"
            "$python" -u "$study/closed_loop_long_pilot.py" --episodes 1 --planning-horizon 4 --model-only --model "$model" \
                --output "$diag/rollout4_closed_${job}_${index}.json"
        fi
        ;;
    predict)
        model=$(checkpoint "$index" "${TRAIN_JOB:?}" 10)
        "$python" -u "$geometry/normalized_10k_eval.py" --rep xyt --model "$model" --max-samples 20000 \
            --output "$diag/rollout4_predict_${job}_${index}.json"
        ;;
    rank)
        require_heldout_scene
        models=()
        for run_index in {0..8}; do models+=("$(checkpoint "$run_index" "${TRAIN_JOB:?}" 10)"); done
        "$python" -u "$study/paired_horizon_multistep_10k.py" --episodes "${EPISODES:-40}" --models "${models[@]}" \
            --output "$diag/rollout4_rank_$job.json"
        ;;
    closed)
        require_heldout_scene
        model=$(checkpoint "$index" "${TRAIN_JOB:?}" 10)
        "$python" -u "$study/closed_loop_long_pilot.py" --episodes "${EPISODES:-40}" \
            --planning-horizon 4 --model-only --model "$model" --output "$diag/rollout4_closed_${job}_${index}.json"
        ;;
    *) echo "Unknown mode: $MODE" >&2; exit 1 ;;
esac
