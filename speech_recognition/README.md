# DSR-ASR · 선택적 구음장애 음성 복원 및 음성인식

입력 발화마다 원음을 유지하거나 복원 음성을 선택한 뒤, 선택된 음성과 최종 전사를 반환한다. 이 디렉터리에 모델 학습·추론 코드와 Speech Accessibility Project(SAP) 개발셋 평가 코드를 제공한다. 이전 CORAAL 벤치마크는 [INTapt](INTapt/README.md)에 보관했다. INTapt 문서의 실행 명령은 이 디렉터리(`speech_recognition/`)를 기준으로 한다.

## 결과 요약

KAIST의 SAP 개발셋 평가 분할에서 SAP 2단계 모집 대상 네 질환의 화자 48명, 16,647발화를 분석했다. 두 행 모두 같은 녹음·정답·최종 인식기(Whisper-large-v3)를 사용했다. 선택적 복원 행은 고정한 단일 U0 체크포인트와 한 번의 선택 기록에서 두 지표를 함께 산출한 결과다.

| 같은 평가 발화에서의 비교 | 전체 CER | 세 집단 간 최대 CER 차이 | 전체 WER |
|---|---:|---:|---:|
| 원음 직접 인식 | 22.81% | 10.81%p | 33.91% |
| 선택적 복원 + 음성인식 | **16.75%** | **6.79%p** | **22.54%** |

과제의 정확도 기준은 전체 CER 33% 이하, 공정성 기준은 계층 간 인식률 차이 8%p 이하이다. 여기서는 아래 세 집단을 계층으로 두고, 세 집단의 최고 CER와 최저 CER 사이의 차이를 계층 간 인식률 차이로 계산했다. 이 표본에서 두 기준을 충족했다.

| 집단 | 화자 | 발화 | 원음 CER | 선택적 복원 CER |
|---|---:|---:|---:|---:|
| ALS·뇌성마비 | 33 | 11,512 | 22.19% | 15.70% |
| 다운증후군 | 10 | 3,390 | 28.17% | 21.74% |
| 뇌졸중 | 5 | 1,745 | 17.36% | 14.95% |

## 데이터와 공정성 정의

SAP 2단계 모집 대상은 ALS, 뇌성마비, 다운증후군, 뇌졸중이다. 기존 SAP 개발셋에서 임계값 검토에 사용한 화자와 분리한 평가 화자 중 질환 표지가 네 대상 질환에 해당하는 화자를 선택했다. 개별 화자의 모집일을 기준으로 만든 공식 시험 분할을 뜻하지 않는다.

Wagner 등이 분석한 2024년 11월 30일자 SAP 배포본에서는 녹음 자료의 약 74%가 파킨슨병 화자의 음성이었다. 이 평가는 SAP 2단계에서 모집을 시작해 해당 배포본에서 녹음 자료가 상대적으로 적었던 네 질환에 초점을 두었다. [Wagner et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/wagner25_interspeech.pdf)

SAP 자료는 Speech Accessibility Project에서 이용 신청을 받는다. [자료 신청](https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project) · [모집 단계와 데이터 설명](https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project/faq-on-using-our-data)

세 집단은 개발셋 평가 결과를 분석하면서 SAP 모집 이력과 선행 복원 연구를 토대로 정했다. 화자의 원인 질환 표지를 사용해 다음과 같이 집계했다.

- **ALS와 뇌성마비**는 모두 말하기에 필요한 근육의 운동 조절에 영향을 줄 수 있다. TORGO 자료에 포함된 구음장애 화자의 원인 질환은 뇌성마비와 ALS다. SAP 음성 복원 연구에서도 구음장애가 나타날 가능성이 높은 두 질환의 화자를 함께 선택했다. [Rudzicz et al., 2012](https://doi.org/10.1007/s10579-011-9145-0) · [Sanchez & King, §3.1](https://www.isca-archive.org/interspeech_2025/sanchez25_interspeech.pdf)
- **다운증후군 화자**는 음성, 말소리, 유창성과 운율, 명료도 등 말 산출의 여러 측면에서 어려움이 보고되어 따로 집계했다. [Kent & Vorperian, 2013](https://doi.org/10.1044/1092-4388(2012/12-0148))
- **뇌졸중 화자**는 후천적 뇌 손상에 따른 구음장애를 살펴보기 위해 따로 집계했다. 급성 허혈성 뇌졸중 환자를 조사한 연구에서도 구음장애의 유형과 정도는 환자마다 달랐다. [De Cock et al., 2021](https://doi.org/10.1111/1460-6984.12607)

같은 48명을 **네 질환별로** 분석하면 선택적 복원 후 ALS 10.53%, 뇌성마비 21.99%, 다운증후군 21.74%, 뇌졸중 14.95%이고 최대 격차는 **11.47%p**다. 점수 차이는 반올림 전 수치로 계산한다.

발화별 단일 정답과 인식 결과를 소문자로 변환하고 지정된 문장부호를 제거한다. CER 계산에서는 단어 사이 공백도 제거한다. 집단별 CER(%)는 해당 집단의 문자 편집 횟수 합을 정답 문자 수 합으로 나눈 뒤 100을 곱한 값이다. 인식률을 100 − CER(%)로 두면 세 집단 간 최대 인식률 차이는 최대 CER에서 최소 CER를 뺀 값(%p)과 같다. 전체 CER에는 410,269개 정답 문자, 원음 93,596개 및 선택 후 68,700개의 문자 편집이 사용됐다. 이 분석은 KAIST 개발셋에서 수행한 단일 참조 평가이며 SAPC2 비공개 시험은 별도 평가다.

## 방법

1. 적응형 Whisper-small로 발화 내용을 추정하고, Whisper-large-v3로 원음을 전사한다.
2. 두 전사 사이의 단어 불일치율이 1/6 이상이고 길이 등 생성 조건을 만족하면 F5-TTS 기반 U0 복원기가 복원 후보를 생성한다.
3. 추정문과의 불일치율이 원음보다 0.125를 초과하여 감소하면 후보를 채택하고, 그 밖에는 원음을 유지한다. 복원 후보에도 같은 Whisper-large-v3를 적용한다. 사람의 정답 전사는 채점에서만 사용한다. 평가 16,647발화 중 6,572건에서 복원을 선택했다.

## 모델 학습

SAP 학습 분할에서 정답 전사와 합성 목표 음성이 짝을 이루는 발화를 준비한다. 전단 Whisper와 길이 예측기를 학습하고, F5-TTS로 학습한 teacher의 가중치를 이어받아 최종 U0 복원기를 학습한다. 학습용 음성 쌍을 준비하는 절차, GPU 실행 명령, 새 체크포인트로 평가하는 방법은 아래 문서에 있다. [데이터 준비](training/DATA_KO.md) · [학습 환경과 실행 명령](training/README.md)

## 공개 수치 재계산

저장소를 받은 뒤 아래 명령을 `speech_recognition/`에서 실행한다. Python 표준 라이브러리만으로 공개 집계의 분자와 분모에서 표의 수치를 계산한다. 개별 음성 추론은 이 명령에 포함되지 않는다.

```bash
python3 benchmark/score_sap.py counts
```

승인된 로컬 평가 자료로는 발화별 정답, 원음 전사, 선택된 전사 및 질환 표지를 읽어 처음부터 채점할 수 있다. 기존 연구실의 발화별 기록을 사용하는 방법, 입력 열 및 검증 범위는 [벤치마크 실행 안내](benchmark/README.md)에 있다.

## 음성 파일로 추론

아래는 Linux, Python 3.11, NVIDIA GPU 및 CUDA 11.8용 PyTorch를 사용하는 설치 예다. 이 패키지는 추론에 필요한 F5 모듈을 함께 설치하므로 전용 환경에서 실행한다.

```bash
conda create -n aidep-dsr python=3.11 -y
conda activate aidep-dsr
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### 추론용 가중치

연구팀이 배포하는 ZIP에는 U0 복원기의 EMA 가중치, SAP에 적응시킨 전단 Whisper-small과 토크나이저, 발화 길이 예측기, 추론 설정과 어휘 파일이 들어 있다. [Google Drive에서 DSR_ASR_SAP_weights_v1.zip 받기](https://drive.google.com/file/d/1Szg0Q78pMGQYjp_5vNJHTwzFfcZkOuVa/view?usp=sharing)

최종 음성인식기와 보코더는 패키지 설정에 지정된 공개 모델을 사용한다. 처음 실행할 때 로컬에 캐시된 모델이 없으면 Hugging Face에서 내려받는다. [Whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) · [Vocos 24 kHz](https://huggingface.co/charactr/vocos-mel-24khz)

### 압축 해제와 모델 로드

아래 명령은 `speech_recognition/`에서 실행한다. `mkdir -p assets`로 폴더를 만든 뒤 다운로드한 ZIP을 `assets/DSR_ASR_SAP_weights_v1.zip`으로 저장한다. 배포 파일의 크기는 2,321,300,761바이트다. 다음 명령은 SHA-256이 일치하면 압축을 풀고 동봉된 설정으로 모델을 로드한다.

```bash
printf '%s  %s\n' 'f2f2128cc5a7b536b071f38ef02e917619551e33cad5135e7e379c7ff86a61d7' 'assets/DSR_ASR_SAP_weights_v1.zip' | sha256sum --check - &&
  unzip -q assets/DSR_ASR_SAP_weights_v1.zip -d assets &&
  dsr check-assets --config assets/DSR_ASR_SAP_weights_v1/selective.json --load
```

연구팀은 배포 ZIP을 별도 경로에 풀어 모델 로드 결과 `"models_loaded": true`를 확인했다.

### 음성 인식 실행

아래 예처럼 `manifest.csv`를 작성한다. `audio/sample.wav`를 사용할 WAV 경로로 바꾼 뒤 추론을 실행한다.

```csv
id,audio_filepath
sample_001,audio/sample.wav
```

```bash
dsr run --config assets/DSR_ASR_SAP_weights_v1/selective.json \
  --manifest manifest.csv --output results/dsr-run --gpus 0 --save-audio
```

매니페스트의 필수 열은 `id,audio_filepath`이다. 파일 경로는 절대 경로 또는 매니페스트 기준 상대 경로를 쓸 수 있다. 실행 후 `source_predictions.csv`와 `predictions.csv`에 원음·최종 전사를, `decisions.shard*.jsonl`에 발화별 선택과 이유를 기록한다. `--save-audio`를 지정하면 `selected_audio/`에서 실제 선택된 음성도 확인할 수 있다. 연구용 모델을 보유하지 않은 경우 `dsr configure --mode source --output configs/local-source.json`으로 공개 Whisper 모델을 사용하는 원음 직접 인식 경로를 실행할 수 있다.

원본 학습 체크포인트를 보유한 경우에는 `dsr configure --from-f5-repo /path/to/F5-TTS --output configs/local.json`으로 해당 파일을 사용하는 설정도 만들 수 있다. `dsr check-assets --config configs/local.json --verify-original-u0`는 원본 전체 U0 체크포인트의 해시를 확인한다.
