#!/usr/bin/env bash
# Train the SAP-adapted Whisper model, then the duration head that uses its encoder.
set -euo pipefail

if [[ ${1:-} != asr && ${1:-} != duration ]]; then
    echo 'Usage: MANIFEST=... SAP=... CKPT_DIR=... [STAGE2=...] bash train_front.sh {asr|duration}' >&2
    exit 2
fi
: "${MANIFEST:?Set MANIFEST to the stage2_passed.jsonl training manifest}"
: "${SAP:?Set SAP to the root of the SAP recordings}"
: "${CKPT_DIR:?Set CKPT_DIR to the training output directory}"
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"

front="$CKPT_DIR/content_encoder_ctc"
if [[ $1 == asr ]]; then
    if [[ -e $front ]]; then
        echo "Choose a fresh CKPT_DIR. Existing Whisper output: $front" >&2
        exit 1
    fi
    processes=${NUM_PROCESSES:-4}
    if [[ "$processes" == 1 ]]; then
        launcher=(python)
    else
        launcher=(accelerate launch --multi_gpu --num_processes "$processes")
    fi
    exec "${launcher[@]}" "$root/training/front/train_content_encoder_ctc.py" \
        --manifest "$MANIFEST" --audio_dir "$SAP" --audio_field sap_audio_path --text_field text \
        --base openai/whisper-small --output_dir "$front" --epochs 10 --ctc_weight 0.3
fi

: "${STAGE2:?Set STAGE2 to the base directory for target paths in the manifest}"
output="$CKPT_DIR/duration_predictor_ctc.pt"
if [[ -e $output ]]; then
    echo "Existing duration checkpoint: $output" >&2
    exit 1
fi
exec python "$root/training/front/train_duration_predictor.py" \
    --manifest "$MANIFEST" --sap_audio_dir "$SAP" --stage2_output_dir "$STAGE2" \
    --content_encoder "$front" --whisper_name openai/whisper-small --output "$output" --epochs 20
