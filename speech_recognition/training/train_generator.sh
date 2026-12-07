#!/usr/bin/env bash
# Reproduce the two training stages of the single-U0 generator.
set -euo pipefail

if [[ $# != 1 || ( $1 != teacher && $1 != u0 ) ]]; then
    echo "Usage: bash training/train_generator.sh {teacher|u0}" >&2
    echo "Set MANIFEST, SAP, STAGE2 and CKPT_DIR; teacher also requires F5_BASE." >&2
    exit 2
fi

stage=$1
: "${MANIFEST:?Set MANIFEST to the Stage 2 QC-passed JSONL}"
: "${SAP:?Set SAP to the root of the approved SAP audio}"
: "${STAGE2:?Set STAGE2 to the base directory for target audio}"
: "${CKPT_DIR:?Set CKPT_DIR to the training output directory}"
speech_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$speech_dir/src${PYTHONPATH:+:$PYTHONPATH}"

inputs=("$MANIFEST")
if [[ $stage == teacher ]]; then
    : "${F5_BASE:?Set F5_BASE to the local F5TTS_v1_Base/model_1250000.safetensors}"
    inputs+=("$F5_BASE")
    name=oracle_text_teacher-oldcfg-s666
    args=(--pretrain "$F5_BASE" --epochs 100 --learning_rate 7e-5 --num_warmup_updates 2000
          --batch_size_per_gpu 20000 --max_samples 32 --grad_accumulation_steps 1
          --save_per_updates 1000 --last_per_updates 1000 --keep_last_n_checkpoints 5)
else
    teacher_ckpt=${TEACHER:-"$CKPT_DIR/oracle_text_teacher-oldcfg-s666/model_last.pt"}
    inputs+=("$teacher_ckpt")
    name=utility-uniform-s666
    args=(--init_from "$teacher_ckpt" --utility_mode uniform --epochs 20 --learning_rate 1e-5
          --num_warmup_updates 500 --batch_size_per_gpu 10000 --max_samples 16 --grad_accumulation_steps 2
          --save_per_updates 500 --last_per_updates 500 --keep_last_n_checkpoints 10
          --log_samples --sample_cfg_type both --sample_cfg_strength 3.5 --sample_sway_sampling_coef -1.0
          --sample_seed 0 --wandb_project dysarthric-reconstruction-utility-rebuild-v2)
    if [[ -n ${WEIGHTS:-} ]]; then
        inputs+=("$WEIGHTS")
        args+=(--utility_weights "$WEIGHTS")
    fi
fi

for path in "${inputs[@]}"; do
    if [[ ! -f $path ]]; then echo "Missing file: $path" >&2; exit 1; fi
done
for path in "$SAP" "$STAGE2"; do
    if [[ ! -d $path ]]; then echo "Missing directory: $path" >&2; exit 1; fi
done

# A fresh run starts with its own optimizer, scheduler and EMA.
mkdir -p -- "$CKPT_DIR"
mkdir -- "$CKPT_DIR/$name"
gpus=${NUM_PROCESSES:-4}
launch=(accelerate launch --num_processes "$gpus" --mixed_precision "${MIXED_PRECISION:-no}")
if (( gpus > 1 )); then launch+=(--multi_gpu); fi
exec "${launch[@]}" "$speech_dir/training/generator/finetune_dysarthric.py" \
    --manifest "$MANIFEST" --sap_audio_dir "$SAP" --stage2_output_dir "$STAGE2" \
    --output_dir "$CKPT_DIR" --run_name "$name" --no_content --batch_size_type frame \
    --audio_drop_prob 0.3 --text_drop_prob 0.0 --cond_drop_prob 0.2 --max_grad_norm 1.0 \
    --min_duration 0.3 --max_duration 15.0 --seed 666 --logger "${LOGGER:-none}" "${args[@]}"
