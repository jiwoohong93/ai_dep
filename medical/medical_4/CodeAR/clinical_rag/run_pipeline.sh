#!/bin/bash
# 합성 RAG + LoRA 전체 실행: 데이터 점검 -> 근거 수 선택 -> 동결 LLM 채점 -> LoRA 학습 데이터 -> 학습 -> dev 채점 -> epoch 선택 -> test 1회 -> 리포트
# 실행 위치: medical/medical_4/CodeAR   (예: bash clinical_rag/run_pipeline.sh)
# 환경 변수: PYTHON(기본 python), MODEL(기본 meta-llama/Llama-3.1-8B-Instruct), NGPU(학습 GPU 수, 기본 4. 1, 2, 4, 8 중 하나)
set -euo pipefail
PY=${PYTHON:-python}
M=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
NGPU=${NGPU:-4}
BASE=clinical_rag/config.yaml
RAG=clinical_rag/config_synthetic_rag.yaml
LORA=clinical_rag/config_lora_rag.yaml
OUT=outputs/clinical_rag/models/${M##*/}/lora_rag
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false

stage() { echo "===== $2 ($(date '+%m-%d %H:%M')) ====="; "$PY" -m clinical_rag.run --config "$1" --stage "$2" --model "$M"; }

stage $BASE audit_data          # 실제/합성 데이터 점검과 캐시 생성 (CPU)
stage $RAG  rag_select          # 근거로 쓸 유사 사례 수 선택 (CPU, dev)
stage $RAG  rag_prob            # 동결 LLM 채점: zero-shot, 합성 RAG (GPU 1장)
stage $RAG  rag_report          # 동결 LLM 결과 리포트
stage $LORA lora_data           # LoRA 학습 데이터 생성 (CPU, 합성 사례만)
echo "===== train ($(date '+%m-%d %H:%M')) ====="
"$PY" -m torch.distributed.run --nproc_per_node "$NGPU" -m clinical_rag.train_lora --config $LORA --model "$M"
stage $LORA lora_dev            # epoch별 dev 채점 (GPU 1장)
stage $LORA lora_select         # dev AUROC로 epoch 선택, test 진행 여부 판정
if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$OUT/lora_decision.json'))['go_test'] else 1)"; then
  stage $LORA lora_test         # 선택한 epoch로 test 1회 채점 (GPU 1장)
  stage $LORA lora_report       # 최종 리포트: $OUT/REPORT_final.md
else
  echo "dev 기준을 통과하지 못해 test 를 진행하지 않습니다. $OUT/REPORT_lora_dev.md 를 확인하세요."
fi
