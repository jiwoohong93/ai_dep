#!/bin/sh
# 학습 + 평가.
# usage: sh section_train_eval.sh <db|klue> <gpu_id> [train.py 추가 인자]
#   db     : 내부 데이터로 2026 모델 재현 (.env, configs/datasets/db.json 필요)
#   klue   : 공개 KLUE 데이터를 연도로 나눠 Replay 방법 재현 (2016~2018 = old, 2019 = new)
set -e
DATA=${1:-db}; GPU=${2:-0}
[ $# -ge 2 ] && shift 2 || shift $#
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=$GPU

case $DATA in
db)
    # 1) hard pool 채굴용: 신규 데이터 단독 추가 학습 모델 (이미 있으면 건너뜀)
    [ -f output/finetune_new/best_model/config.json ] || \
        python tools/train_finetune.py --data db --part new --checkpoint base
    # 2) Replay 추가 학습 -> 3) 평가
    python train.py --config configs/experiments/replay_2026.json --data db "$@"
    python evaluate.py 2026 --data db
    ;;
klue)
    # 1) old(2016~2018)로 시작 모델 학습  2) new(2019) 단독 추가 학습 (hard pool 용)
    [ -f output/klue_old/best_model/config.json ] || \
        python tools/train_finetune.py --data klue --part old --checkpoint klue/bert-base --no-hp_search --epochs 3 --out klue_old
    [ -f output/klue_new/best_model/config.json ] || \
        python tools/train_finetune.py --data klue --part new --checkpoint output/klue_old/best_model --no-hp_search --epochs 3 --out klue_new
    # 3) Replay 추가 학습 -> 4) 시작 모델 / new 단독 / Replay 비교 평가
    python train.py --config configs/experiments/replay_klue.json --data klue "$@"
    python evaluate.py output/klue_old/best_model --data klue --no_save_pred
    python evaluate.py output/klue_new/best_model --data klue --no_save_pred
    python evaluate.py klue --data klue
    ;;
*)
    echo "usage: sh section_train_eval.sh <db|klue> <gpu_id> [train.py 추가 인자]" >&2; exit 1 ;;
esac
