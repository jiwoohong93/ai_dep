#!/bin/sh
# 학습된 모델을 Google Drive 에서 ./release/ 로 내려받는다 (gdown 필요, requirements.txt 에 포함).
#   release/base_2025   : 2025 모델 (Replay 학습의 시작 체크포인트)
#   release/replay_2026 : 2026 모델 (Replay 추가 학습 결과)
#
# Drive 폴더 구성:
#   <recommendation_3>/base_2025/...
#   <recommendation_3>/replay_2026/...
WEIGHTS_URL="${WEIGHTS_URL:-https://drive.google.com/drive/folders/1SlGYKgBzRZbT-CaMQZfrnDDZr39P8pjO}"   # 공유 폴더 주소 (https://drive.google.com/drive/folders/...)
if [ -z "$WEIGHTS_URL" ]; then
    echo "download_weights.sh 의 WEIGHTS_URL 을 모델 폴더 주소로 채워 주세요." >&2
    exit 1
fi
cd "$(dirname "$0")" || exit 1
# 네트워크가 불안정하면 중간에 끊길 수 있어 몇 번 다시 시도한다 (받은 파일은 건너뜀)
for i in 1 2 3 4 5; do
    python -m gdown --folder --continue --retries 3 "$WEIGHTS_URL" -O release && exit 0
    echo "[download_weights] 다시 시도합니다 ($i/5)" >&2
    sleep 5
done
echo "[download_weights] 내려받기 실패. 네트워크를 확인한 뒤 다시 실행하세요 (받은 파일은 건너뜁니다)." >&2
exit 1
