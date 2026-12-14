#!/bin/bash
# 기존 GPT-5.2 + Qwen 1차 결과를 재사용하고 강한 불일치 사례만 2차 판정한다.
cd "$(dirname "$0")"
python rag_judger.py \
  --model gpt-5.2 \
  --topk 5 \
  --api-key-file api_key.txt \
  --first-pass-results results_gpt52/eval_results_full.json \
  --second-pass \
  --output-dir results_gpt52_second_pass
