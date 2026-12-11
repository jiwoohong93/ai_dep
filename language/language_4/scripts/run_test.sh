#!/usr/bin/env bash
# Test run: base + alphasteer on the KoBBQ/KMMLU test sets -> results/final_table.csv -> verdict.
#   bash scripts/run_test.sh <GPU1> [GPU2]
# Two GPUs: base and alphasteer run in parallel (~1h15m). One GPU: sequential (~2h30m).
# A condition whose result files already exist in results/<run>/test/ is not recomputed (log: "skip <cond>: done").
# Exit code: 0 = 적합 (KMMLU relative drop <= 3.00 %), 1 = 부적합 or error.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1

G1=${1:?usage: bash scripts/run_test.sh <GPU1> [GPU2]}
G2=${2:-$G1}

if [ "$G1" != "$G2" ]; then
    CUDA_VISIBLE_DEVICES=$G1 python scripts/08_final_eval.py --conditions base & p1=$!
    CUDA_VISIBLE_DEVICES=$G2 python scripts/08_final_eval.py --conditions alphasteer & p2=$!
    wait $p1
    wait $p2
fi
# results table for both conditions, cross-checked against the official KoBBQ evaluation code
CUDA_VISIBLE_DEVICES=$G1 python scripts/08_final_eval.py --conditions base,alphasteer

echo
python scripts/09_judge.py
