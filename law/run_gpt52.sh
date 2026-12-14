#!/bin/bash
# gpt-5.2 재실험 — 연구실 서버/로컬에서 실행 (기존 results/는 건드리지 않음)
cd "$(dirname "$0")"
python rag_judger.py --model gpt-5.2 --topk 5 --api-key-file api_key.txt --output-dir results_gpt52
