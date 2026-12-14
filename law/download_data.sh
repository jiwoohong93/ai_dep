#!/bin/bash
# 전처리된 데이터와 임베딩(약 54MB)을 내려받아 data/ 에 푼다.
set -e
cd "$(dirname "$0")"
FILE_ID="${FILE_ID:-15ERPMl_y00hcBl2-QVd0bE3e17mHU7df}"
gdown "https://drive.google.com/uc?id=${FILE_ID}" -O law_rag_judger_data.zip
unzip -o law_rag_judger_data.zip
rm law_rag_judger_data.zip
ls -la data
