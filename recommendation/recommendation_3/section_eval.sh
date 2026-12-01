#!/bin/sh
# 배포 모델(./release/)을 테스트셋으로 평가한다 (먼저 download_weights.sh 실행).
# usage: sh section_eval.sh <base|replay> <gpu_id> [data]
#   base   : release/base_2025   (2025 모델, 적용 전)
#   replay : release/replay_2026 (2026 모델, Replay 추가 학습)
#   data   : db (내부 테스트셋, 기본) / klue (KLUE-TC validation)
MODEL=${1:-replay}; GPU=${2:-0}; DATA=${3:-db}
cd "$(dirname "$0")" && CUDA_VISIBLE_DEVICES=$GPU python evaluate.py $MODEL --data $DATA
