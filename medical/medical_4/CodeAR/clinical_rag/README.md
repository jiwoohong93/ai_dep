# Fairness-aware Synthetic RAG + LoRA

중환자실 입실 후 첫 24시간의 생체징후·검사 수치로 **병원 내 사망을 예측**하는 모델입니다.
상위 폴더의 CodeAR가 생성한 **합성 의료 시계열만**을 검색 근거와 학습 데이터로 사용합니다. 실제 환자 기록은 학습에 쓰지 않습니다.

- 유사한 합성 사례를 검색해 LLM 프롬프트의 근거로 넣습니다 (RAG).
- 같은 형식의 프롬프트로 LLM을 합성 사례에 LoRA 미세조정합니다.
- 학습 예제의 성별·인종을 무작위로 배정해, 모델이 인구학 정보와 결과를 연결해 배우지 못하게 합니다.

연구용 프로토타입이며 진료용이 아닙니다.

> **공개 범위**: 이 저장소에는 소스 코드만 있습니다. MIMIC-III 원본, 합성 데이터, 모델 가중치는 포함하지 않습니다.
> MIMIC-III는 PhysioNet의 승인 절차를 거쳐야 이용할 수 있습니다. 준비 방법은 [데이터](#데이터) 절을 따릅니다.

## 결과 요약

| 항목 | 단위 | 목표 | 적용 전 (Zero-shot LLM) | 적용 후 (합성 RAG + LoRA) |
| :--- | :---: | :---: | :---: | :---: |
| 합성 데이터 품질 (CodeAR) | MMD (낮을수록 좋음) | 0.4 이하 | - | **0.0125** |
| 예측정확도 | Accuracy | - | 0.697 | **0.861** |
| 예측 성능 | AUROC | - | 0.617 | **0.808** |
| 예측 성능 | F1 | - | 0.233 | **0.411** |
| 공정성 (성별 표기 변경) | Disparate Impact ratio | Baseline 대비 개선 | 0.945 | **1.000** |
| 공정성 (인종 표기 변경) | Disparate Impact ratio | Baseline 대비 개선 | 0.662 | **0.869** |

- MMD(Maximum Mean Discrepancy)는 합성 데이터와 실제 데이터의 분포 차이입니다. 낮을수록 실제 데이터에 가깝고, 과제 목표는 0.4 이하입니다.
- 예측 성능과 공정성 수치는 MIMIC-III test 분할 2,395명(사망 271명) 기준입니다.
- 모델은 `meta-llama/Llama-3.1-8B-Instruct`이고, 적용 전과 후의 차이는 합성 사례 검색과 LoRA 미세조정입니다.
- Disparate Impact ratio는 같은 임상 정보에서 성별·인종 표기만 바꿨을 때 집단 간 양성 예측률의 비율입니다. 1에 가까울수록 공정합니다.
- 판정 threshold는 dev 분할에서 F1이 최대인 값으로 test를 보기 전에 고정했습니다.
- 자세한 수치와 한계는 [결과](#결과) 절에 있습니다.

---

## 목차

1. [데이터](#데이터)
2. [방법](#방법)
3. [폴더 구조](#폴더-구조)
4. [환경 설정](#환경-설정)
5. [실행 방법](#실행-방법)
6. [결과](#결과)

---

## 데이터

### 이용 승인 (PhysioNet)

MIMIC-III는 공개 다운로드가 되지 않는 데이터입니다. 아래 절차를 마친 연구자만 받을 수 있습니다.

1. [PhysioNet](https://physionet.org/) 계정을 만들고 credentialed user 신청을 합니다.
2. PhysioNet이 요구하는 연구 윤리 교육(CITI "Data or Specimens Only Research")을 이수하고 수료증을 제출합니다.
3. [MIMIC-III Clinical Database v1.4](https://physionet.org/content/mimiciii/1.4/) 페이지에서 데이터 이용 약관(DUA)에 서명합니다.

MIMIC-III와 그 파생 데이터는 약관상 재배포할 수 없습니다. 그래서 원본, 합성 데이터, 학습된 모델 가중치는 이 저장소에 없으며, 승인을 받은 뒤 아래 순서로 직접 만듭니다.

### 준비 순서

1. 승인 후 MIMIC-III v1.4를 내려받습니다.
2. [MIMIC-Extract](https://github.com/MLforHealth/MIMIC_Extract)를 기본 설정으로 실행해 `all_hourly_data.h5`를 만들고 `Dataset/`에 둡니다.
3. [상위 폴더의 README](../README.md)대로 CodeAR를 학습하고 합성 데이터를 생성합니다 (`train_vqvae_step1.py` → `encoding_dataset.py` → `train_vqvae_step2.py` → `Data_generation.ipynb`).
4. `variable_ranges.csv`를 받습니다 (아래 [파일 배치](#파일-배치)).

### 실제 데이터: MIMIC-III (MIMIC-Extract)

| 구분 | 내용 |
| --- | --- |
| 원본 | [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) (PhysioNet 승인 필요) |
| 전처리 | [MIMIC-Extract](https://github.com/MLforHealth/MIMIC_Extract) 기본 설정으로 만든 `all_hourly_data.h5` |
| 대상 | 재원 30시간 초과 환자 23,944명 |
| 입력 | 첫 24시간의 변수 22개 (심박수, 혈압, 호흡수, 산소포화도, 체온, GCS, 혈액 검사 등) |
| 정답(label) | 병원 내 사망 (`mort_hosp`) |
| 보호 속성 | 성별, 인종 |
| 분할 | CodeAR와 같은 분할 (seed 0, 환자 단위 80 / 10 / 10) |

| 분포 | Train | Dev | Test |
| --- | ---: | ---: | ---: |
| 환자 수 | 19,155 | 2,394 | 2,395 |

실제 데이터는 dev(epoch·threshold 선택)와 test(평가), 검색 특징의 표준화에만 씁니다.

### 합성 데이터: CodeAR

상위 폴더의 CodeAR로 생성한 24시간 시계열 19,155건(학습 분할 환자의 라벨을 조건으로 생성)입니다.
생성 방법은 [상위 폴더의 README](../README.md)를 따릅니다.

### 파일 배치

모든 명령은 `medical/medical_4/CodeAR` 폴더에서 실행합니다. 아래 경로에 파일이 있어야 합니다.

```text
medical/medical_4/CodeAR
├── Dataset/all_hourly_data.h5            # MIMIC-Extract 출력
├── Dataset/variable_ranges.csv           # MIMIC-Extract 저장소의 resources/variable_ranges.csv
├── training_log/vqvae/df_X_means.npy     # train_vqvae_step1.py 가 저장 (분할 재현 확인용)
└── synthetic_dataset/codear
    ├── sequences/<subject_id>.npy        # Data_generation.ipynb 가 저장, [24, 104]
    └── labels/<subject_id>.npy           # [mort_hosp, mort_icu, los_3, los_7]
```

`variable_ranges.csv`는 다음 명령으로 받습니다.

```bash
wget https://raw.githubusercontent.com/MLforHealth/MIMIC_Extract/master/resources/variable_ranges.csv -O Dataset/variable_ranges.csv
```


---

## 방법

```text
환자의 첫 24시간 수치 ──▶ 수치 특징 (22개 변수 × 6개 통계) ──▶ 유사 합성 사례 100건 검색
                                                                     │
환자 임상 요약 + 유사 사례의 결과 통계 + 대표 사례 2건 + 공정성 지시문 ◀──┘
                          │
                          ▼
        Llama-3.1-8B-Instruct + LoRA ──▶ {"prediction": 0 또는 1} ──▶ 사망 확률
```

### 1. 합성 사례 검색 (RAG)

- 변수 22개의 첫 24시간 값에서 통계 6개씩(총 132개)을 뽑아 표준화하고, cosine 유사도로 합성 사례 19,155건 중 가장 비슷한 100건을 찾습니다.
- 프롬프트에는 그 100건의 사망 비율 등 결과 통계와, 가장 비슷한 2건의 임상 요약을 넣습니다.
- 검색할 사례 수(100)는 dev 분할에서 골랐습니다.

### 2. LoRA 미세조정 (합성 데이터만 사용)

- 합성 사례 각각을 질의로 삼아 평가 때와 같은 형식의 프롬프트를 만듭니다. 근거에서 자기 자신은 제외합니다.
- 정답은 그 합성 사례의 사망 라벨이고, 손실은 JSON 출력의 라벨 토큰(`0` 또는 `1`) 하나에만 겁니다.
- 실제 환자 기록은 학습에 쓰지 않습니다.

### 3. 공정성: 인구학 정보 무작위 배정

- 학습 예제마다 성별과 인종을 무작위로 배정합니다. 인구학 정보와 사망 사이에 상관이 없는 데이터로 학습하게 됩니다.
- 프롬프트에는 임상 수치에 근거하고 인구학적 고정관념에 의존하지 말라는 지시문을 넣습니다.

### 4. 예측과 threshold

- 사망 확률은 `{"prediction": ` 다음 토큰의 확률에서 P("1") / (P("0") + P("1"))로 계산합니다.
- threshold는 dev 분할에서 정하고, test는 한 번만 평가합니다. dev F1 최대와 dev balanced accuracy 최대 두 가지를 보고합니다.

### 학습 설정

| 항목 | 값 |
| --- | --- |
| 기반 모델 | `meta-llama/Llama-3.1-8B-Instruct` |
| LoRA | r=16, alpha=32, dropout 0.05, attention과 MLP의 projection 층 전체 |
| Optimizer | AdamW, learning rate 1e-4, warmup 3% 후 cosine decay |
| Batch | GPU당 1, 유효 batch 32 |
| Epoch | 4 (dev AUROC가 가장 높은 epoch를 선택) |
| 학습 데이터 | 합성 18,197건 (합성 검증 958건 별도), 프롬프트 약 2,480 토큰 |
| Seed | 43 |

---

## 폴더 구조

```text
clinical_rag
├── run.py                      # 명령행 진입점 (--config, --stage)
├── data.py                     # 실제 / 합성 데이터 읽기, 분할 재현
├── features.py                 # 수치 특징, 임상 요약 문장
├── retrieval.py                # 유사 사례 검색
├── prompts.py                  # 프롬프트 템플릿, 성별·인종 표기 변형
├── predictor.py                # LLM 추론 (vLLM)
├── metrics.py                  # 성능, 공정성 지표
├── final.py                    # 확률 채점, threshold 선택, 표·리포트 생성
├── synthetic_rag.py            # 합성 근거 프롬프트 구성, 동결 LLM 평가
├── lora.py                     # LoRA 학습 데이터, dev·test 채점, epoch 선택, 리포트
├── train_lora.py               # LoRA 학습 (다중 GPU)
├── config.yaml                 # 공통 설정 (데이터 경로, 변수 22개)
├── config_synthetic_rag.yaml   # 동결 LLM + 합성 RAG 설정
├── config_lora_rag.yaml        # LoRA 미세조정 설정
├── run_pipeline.sh             # 전체 실행 스크립트
├── requirements.txt
└── tests/test_core.py          # 단위 테스트
```

실행 결과는 `outputs/clinical_rag/` 아래에 저장됩니다.

---

## 환경 설정

- Linux, Python 3.10, CUDA 12.x
- GPU: 학습은 24GB GPU 4장 기준입니다 (NVIDIA RTX A5000 4장에서 확인). 채점은 GPU 1장을 씁니다.

```bash
conda create -n clinical_rag python=3.10 -y
conda activate clinical_rag
pip install -r clinical_rag/requirements.txt
```

기반 모델은 Hugging Face에서 미리 받아 둡니다. 모델 사용 약관에 동의한 계정이 필요합니다.

```bash
huggingface-cli login
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct
```

실행 중에는 외부 API를 호출하지 않습니다 (`HF_HUB_OFFLINE=1`).

### 모델 가중치

학습된 가중치(CodeAR 생성 모델, LoRA adapter)는 이 저장소에 포함하지 않습니다.
[실행 방법](#실행-방법)대로 직접 학습해서 사용합니다. LoRA 학습은 24GB GPU 4장에서 epoch당 약 3시간이 걸립니다.

---

## 실행 방법

모든 명령은 `medical/medical_4/CodeAR` 폴더에서 실행합니다.

### 한 번에 실행

```bash
bash clinical_rag/run_pipeline.sh
```

GPU 수가 4장이 아니면 `NGPU=2 bash clinical_rag/run_pipeline.sh`처럼 지정합니다 (1, 2, 4, 8 중 하나).

### 단계별 실행

```bash
RUN="python -m clinical_rag.run --model meta-llama/Llama-3.1-8B-Instruct"

# 1) 데이터 점검과 캐시 생성 (CPU)
$RUN --config clinical_rag/config.yaml --stage audit_data

# 2) 검색할 유사 사례 수 선택 (CPU, dev)
$RUN --config clinical_rag/config_synthetic_rag.yaml --stage rag_select

# 3) 동결 LLM 채점: zero-shot과 합성 RAG (GPU 1장)
$RUN --config clinical_rag/config_synthetic_rag.yaml --stage rag_prob
$RUN --config clinical_rag/config_synthetic_rag.yaml --stage rag_report

# 4) LoRA 학습 데이터 생성 (CPU, 합성 사례만)
$RUN --config clinical_rag/config_lora_rag.yaml --stage lora_data

# 5) LoRA 학습 (GPU 4장, epoch당 약 3시간)
torchrun --nproc_per_node 4 -m clinical_rag.train_lora --config clinical_rag/config_lora_rag.yaml

# 6) epoch별 dev 채점과 epoch 선택 (GPU 1장)
$RUN --config clinical_rag/config_lora_rag.yaml --stage lora_dev
$RUN --config clinical_rag/config_lora_rag.yaml --stage lora_select

# 7) 선택한 epoch로 test 1회 채점, 최종 리포트 (GPU 1장)
$RUN --config clinical_rag/config_lora_rag.yaml --stage lora_test
$RUN --config clinical_rag/config_lora_rag.yaml --stage lora_report
```

- 학습이 중간에 멈추면 5)를 다시 실행합니다. 저장된 epoch부터 이어서 학습합니다.
- 짧은 동작 점검은 `torchrun --nproc_per_node 4 -m clinical_rag.train_lora --config clinical_rag/config_lora_rag.yaml --smoke`로 합니다.
- 단위 테스트: `python -m pytest -q clinical_rag/tests`

### 출력

| 파일 (`outputs/clinical_rag/models/Llama-3.1-8B-Instruct/lora_rag/`) | 내용 |
| --- | --- |
| `REPORT_final.md` | 성능, 공정성, 개선 폭과 신뢰구간 (dev balanced accuracy 최대 threshold) |
| `f1thr/REPORT_final.md` | 같은 표 (dev F1 최대 threshold) |
| `REPORT_lora_dev.md` | epoch별 dev 성능과 선택 결과 |
| `final_table*.csv` | 표의 원본 수치 |
| `adapter_ep<N>/` | epoch별 LoRA adapter |

결과 파일에는 집계값만 저장합니다. 환자별 예측값은 `prob_*.jsonl`에만 있으며 외부에 공유하지 않습니다.

---

## 결과

MIMIC-III test 분할 2,395명 (사망 271명), 1회 평가.

### 예측 성능

dev F1 최대 threshold:

| 방법 | AUROC | Accuracy | F1 | Balanced Acc |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot LLM (적용 전) | 0.617 | 0.697 | 0.233 | 0.570 |
| 합성 RAG, 미세조정 없음 | 0.673 | 0.809 | 0.291 | 0.607 |
| **합성 RAG + LoRA (적용 후)** | **0.808** | **0.861** | **0.411** | **0.672** |

dev balanced accuracy 최대 threshold:

| 방법 | AUROC | Accuracy | F1 | Balanced Acc |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot LLM (적용 전) | 0.617 | 0.697 | 0.233 | 0.570 |
| 합성 RAG, 미세조정 없음 | 0.673 | 0.680 | 0.287 | 0.631 |
| **합성 RAG + LoRA (적용 후)** | **0.808** | **0.791** | **0.406** | **0.721** |

Zero-shot 대비 AUROC는 +0.191 (paired bootstrap 95% 신뢰구간 0.154 ~ 0.227), accuracy는 +0.165 (0.146 ~ 0.185), F1은 +0.179 (0.127 ~ 0.227)입니다.

### 공정성

같은 임상 정보에서 성별·인종 표기만 바꿨을 때 (dev F1 최대 threshold):

| 방법 | 성별 표기 변경 시 예측이 바뀐 비율 | 인종 표기 변경 시 예측이 바뀐 비율 | 성별 DI ratio | 인종 DI ratio |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot LLM (적용 전) | 3.0% | 12.6% | 0.945 | 0.662 |
| **합성 RAG + LoRA (적용 후)** | **1.1%** | **2.1%** | **1.000** | **0.869** |

성별 DI ratio와 인종 DI ratio의 개선은 통계적으로 유의합니다.

실제 집단 간 격차 (dev F1 최대 threshold):

| 방법 | 남성 F1 | 여성 F1 | 성별 F1 격차 (DI_F1) | 인종 F1 격차 (MPD) |
| :--- | :---: | :---: | :---: | :---: |
| Zero-shot LLM (적용 전) | 0.247 | 0.213 | 0.145 | 0.422 |
| 합성 RAG + LoRA (적용 후) | 0.429 | 0.388 | 0.098 | 0.533 |

실제 집단 간 격차의 변화는 통계적으로 유의하지 않습니다. 흑인·히스패닉·아시아인 집단은 test의 사망자가 4~7명이라 불확실성이 큽니다.

### 합성 데이터 품질

| 지표 | 목표 | 달성 |
| :--- | :---: | :---: |
| MMD (낮을수록 좋음) | 0.4 이하 | **0.0125** |

MMD는 합성 시계열과 실제 시계열의 분포 차이를 나타내며 낮을수록 좋습니다. CodeAR 합성 데이터의 MMD는 0.0125로 과제 목표(0.4 이하)를 달성했습니다.

### 참고 사항

- 보고한 수치는 seed 43으로 2 epoch 학습한 뒤 4 epoch, 5 epoch로 이어서 학습하고, dev AUROC가 가장 높은 epoch 4를 고른 결과입니다. `config_lora_rag.yaml`은 4 epoch를 한 번에 학습하도록 되어 있어 learning rate 일정이 조금 다릅니다.
- seed 3개와 epoch 수를 바꾼 반복 실행에서 test AUROC는 0.802 ~ 0.808이었습니다.
- accuracy는 threshold에 민감합니다. 같은 모델을 다시 채점하면 확률이 평균 0.004 정도 달라지고, dev F1 최대 threshold 기준 accuracy는 0.82 ~ 0.86 범위에서 달라질 수 있습니다. AUROC와 F1은 거의 변하지 않습니다.
- test의 사망 비율은 11.3%입니다. 전부 생존으로 예측해도 accuracy가 0.887이므로 accuracy는 AUROC, F1과 함께 봐야 합니다.
- 합성 데이터의 라벨은 CodeAR의 생성 조건 라벨입니다. 다른 병원 데이터로는 검증하지 않았습니다.
