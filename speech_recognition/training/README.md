# DSR-ASR 모델 학습

최종 시스템에는 SAP 음성에 적응시킨 Whisper-small, 발화 길이 예측기, 텍스트 조건부 F5 복원기(U0)가 들어간다. 아래 명령은 이 세 모델을 새로 학습할 때 사용한다. 배포된 모델로 음성을 처리하거나 결과표를 재계산하는 방법은 [음성인식 README](../README.md)에 있다.

## 환경과 데이터

모든 명령은 저장소의 `speech_recognition/`에서 실행한다. Linux와 Python 3.11에서 추론용 패키지를 설치한 환경에 아래 학습 의존성을 추가한다. 기본 PyTorch·torchaudio 설치 명령은 [환경 설정](../README.md#음성-파일로-추론)을 따른다.

```bash
python -m pip install -r training/requirements.txt
```

SAP 사용 승인을 받아 학습 분할의 원음, 정답 전사, 같은 내용을 합성한 목표 WAV를 준비한다. 복원기와 길이 예측기는 2단계 품질 검사를 통과한 음성 쌍으로 학습한다. [데이터 준비 방법과 JSONL 예시](DATA_KO.md)

아래 경로는 예시다. 파일 위치에 맞게 수정한다. `SAP`와 `STAGE2`는 각각 JSONL의 `sap_audio_path`와 `output_path`를 해석하는 기준 폴더다. `CKPT_DIR`에는 새 학습 결과를 보관할 경로를 지정한다.

```bash
export SAP=/data/SAP
export STAGE2=/data/ezvc
export MANIFEST="$STAGE2/stage2_outputs/qc_results/stage2_passed.jsonl"
export CKPT_DIR=/data/checkpoints/dsr-training
```

[목표 음성 생성 예제](targets/README.md)의 경로를 사용했다면 위 예시 대신 `SAP="$SAP_ROOT"`, `STAGE2="$PAIR_WORK"`, `MANIFEST="$PAIR_WORK/stage2/qc_results/stage2_passed.jsonl"`을 지정한다.

## 전단 인식기와 길이 예측기

```bash
bash training/front/train_front.sh asr
bash training/front/train_front.sh duration
```

첫 명령은 Whisper-small을 10에폭 학습한다. 디코더 전사 손실과 인코더의 문자 CTC 손실을 0.7 대 0.3으로 가중한다. 기본 설정은 학습 목록에서 발화 단위로 5%를 분리해 디코더 WER가 가장 낮은 체크포인트를 `content_encoder_ctc/`에 저장한다. 두 번째 명령은 이 인식기의 인코더를 고정하고 목표 음성의 멜 프레임 수를 예측하도록 길이 예측기를 20에폭 학습해 `duration_predictor_ctc.pt`로 저장한다.

## 복원기 teacher와 U0

먼저 공식 F5TTS_v1_Base의 `model_1250000.safetensors`를 받아 경로를 지정한다. [공개 F5-TTS 초기 가중치](https://huggingface.co/SWivid/F5-TTS/tree/main/F5TTS_v1_Base)

```bash
export F5_BASE=/data/models/F5TTS_v1_Base/model_1250000.safetensors
bash training/train_generator.sh teacher
bash training/train_generator.sh u0
```

Teacher는 원음과 정답 문장을 조건으로 합성 목표 음성을 복원하도록 100에폭 학습한다. U0는 teacher의 EMA 가중치로 초기화하고, 통과된 학습 쌍에 동일한 가중치를 부여해 20에폭 추가 학습한다. 배포 모델의 저장된 U0 설정은 `seed=666`, 학습률 `1e-5`, GPU당 10,000프레임, 최대 16개 발화, 그래디언트 누적 2회다. 이미 원본 teacher 체크포인트가 있으면 `TEACHER`에 경로를 지정하고 `u0` 명령부터 실행할 수 있다.

전단 인식기와 복원기 실행 스크립트는 기본으로 GPU 프로세스 4개를 사용한다. GPU 한 개로 구동을 점검할 때에는 `export NUM_PROCESSES=1`을 지정한다. 프로세스 수를 바꾸면 한 업데이트가 사용하는 전체 배치 크기도 달라진다.

공개 teacher 학습 코드는 초기 가중치의 EMA 키를 모델 키에 대응시키고 필요한 파라미터가 로드됐는지 검사한다. 원래 학습에 사용한 로컬 F5 파일의 해시와 당시의 파라미터 로드 로그는 보관 기록에서 확인되지 않았다. 공개 코드로 새로 학습한 teacher와 U0에 대해 배포 체크포인트와 동일한 가중치나 점수를 보장할 수 없다. 결과표는 배포 U0로 얻은 평가 기록을 기준으로 한다.

## 새 학습 결과로 평가

아래 명령은 세 모델을 한 설정에 연결한다. `manifest.csv`에는 평가용 발화의 `id,audio_filepath`를 지정한다. SAP 벤치마크를 채점하려면 원음·선택 음성에 대한 두 전사와 승인된 평가 정답·화자 집단 정보를 사용한다. [평가 입력 형식과 명령](../benchmark/README.md)

```bash
dsr configure --checkpoint "$CKPT_DIR/utility-uniform-s666/model_last.pt" \
  --front-asr "$CKPT_DIR/content_encoder_ctc" \
  --duration-predictor "$CKPT_DIR/duration_predictor_ctc.pt" \
  --output configs/local-retrained.json
dsr check-assets --config configs/local-retrained.json --load
dsr run --config configs/local-retrained.json --manifest manifest.csv \
  --output results/retrained --gpus 0 --save-audio
```
