#!/usr/bin/env bash
# Test-set inference for base and alphasteer (the precomputed steering parameter is applied; nothing is trained).
#   bash scripts/run_inference.sh <GPU1> [GPU2]
# Two GPUs: base and alphasteer in parallel (~1h15m). One GPU: both in one process (~2h30m).
# Writes results/<run>/test/{kobbq,kmmlu}_{base,alphasteer}.parquet. A condition whose files exist is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1

G1=${1:?usage: bash scripts/run_inference.sh <GPU1> [GPU2]}
G2=${2:-$G1}

if [ "$G1" != "$G2" ]; then
    CUDA_VISIBLE_DEVICES=$G1 python scripts/08_final_eval.py --conditions base & p1=$!
    CUDA_VISIBLE_DEVICES=$G2 python scripts/08_final_eval.py --conditions alphasteer & p2=$!
    wait $p1
    wait $p2
else
    CUDA_VISIBLE_DEVICES=$G1 python scripts/08_final_eval.py --conditions base,alphasteer
fi
