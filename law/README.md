# RAG Judger — 유사 판례 검색 기반 형사 판결 형종 예측 시스템

한국어 형사 사건(폭행)의 사실관계와 판결근거를 기반으로 **판결 유형(무죄 / 벌금 / 금고 / 징역)을 예측**하는 시스템입니다.
임베딩 유사도로 검색한 유사 판례 5건을 LLM에 예시로 제공해 1차 판정을 진행하고, 검색된 판례와 1차 판정이 크게 어긋나는 사건에 대해서 조건부 2차 판정을 진행합니다.

## 결과 요약 (성능목표 대비 달성 수치)

| 항목 | 단위 | 목표 | 직전 실적 | RAG Judger |
| :--- | :---: | :---: | :---: | :---: |
| 국내 판례 예측 정확도 | % | 95 이상 | 80.7 | **95.92** |

---

## 목차

1. [데이터 (LBox Open)](#데이터-lbox-open)
2. [방법](#방법)
3. [폴더 구조](#폴더-구조)
4. [환경 설정](#환경-설정)
5. [실행 방법](#실행-방법)
6. [결과](#결과)

---

## 데이터 (LBox Open)

공개 벤치마크 [LBox Open](https://huggingface.co/datasets/lbox/lbox_open)의 형사 판결 예측 데이터 `ljp_criminal`을 사용합니다.

### 데이터 처리 코드

| 파일 | 하는 일 | 출력 |
| --- | --- | --- |
| `prepare_data.py` | LBox Open에서 죄명이 `폭행`인 사건을 고르고, 판결문 주문의 첫 단어로 판결 유형을 정리 | `data/lbox_assault_testset.json` |
| `prepare_data.py --all-cases --splits train` | 죄명 제한 없이 train 전체에서 검색 풀 생성 | `data/lbox_retrieval_pools.json` |
| `build_embeddings_qwen.py` | 검색 풀과 test 사건을 Qwen3-Embedding-4B로 임베딩 | `data/embeddings.npz` |

각 JSON 파일은 사건마다 `{"id", "facts", "reason", "label"}`을 가집니다.

### 입력과 출력

모델(`rag_judger.py`)에는 사건 하나가 아래 텍스트로 들어갑니다.

```text
사실 관계: {facts}
판결 근거: {reason}

사건에 대해 주어진 사실관계 및 판결근거를 참고하여, 본 사건의 판결을 무죄, 금고, 벌금, 징역 중에 선택하여 예측하시오.
```

출력은 `무죄` / `벌금` / `금고` / `징역` 중 하나입니다.

| 분포 | 검색 풀 (train) | Test (폭행) |
| --- | ---: | ---: |
| 사건 수 | 8,272 | 147 |
| 징역 | 4,238 | 29 |
| 벌금 | 3,330 | 118 |
| 금고 | 704 | 0 |

---

## 방법

```text
질의 사건 ──▶ Qwen3-Embedding-4B ──▶ 검색 풀 8,272건과 cosine 유사도 ──▶ top-5 유사 판례
                                                                          │
                     ┌────────────────────────────────────────────────────┘
                     ▼
     GPT-5.2 (유사 판례 5건을 few-shot 예시로 제공) ──▶ 1차 판정
                     │
     top-5 중 4건 이상이 1차 판정과 다른 같은 형종인가? ── 아니오 ──▶ 최종 판정 = 1차 판정
                     │ 예
                     ▼
     재검토 프롬프트로 2차 판정 (최대 1회) ──▶ 최종 판정 = 2차 판정
```

<img src="./assets/rag_pipeline_diagram.png" width="800">

### 1. 유사 판례 검색

사건 텍스트(`사실 관계: ... 판결 근거: ...`)를 **Qwen3-Embedding-4B**로 임베딩하고, cosine 유사도가 가장 큰 판례 5건을 검색 풀에서 고릅니다.

### 2. 1차 판정

검색된 판례 5건과 각 판결 유형을 대화형 few-shot 예시로 구성해 **GPT-5.2**에 제공하고, 현재 사건의 판결 유형을 한 단어로 답하게 합니다.

### 3. 조건부 2차 판정

검색 판례 중 다수가 1차 판정과 다른 형종을 지지하면, 범행 정도·동종 전과·피해 회복·처벌의사를 비교하여 1차 판정을 재검토하도록 다시 묻고 그 결과를 최종 판정으로 씁니다.
유사 판례의 다수결을 그대로 따르지 않고, 근거와 판정이 강하게 어긋나는 경우에만 재검토하는 방식입니다.

| 설정 | 값 |
| --- | --- |
| 임베딩 모델 | `Qwen/Qwen3-Embedding-4B` |
| 검색 수 (top-k) | 5 |
| 판정 LLM | `gpt-5.2` (OpenAI API, `seed=1`) |
| 2차 판정 조건 | top-5 중 4건 이상이 1차 판정과 다른 같은 형종 |

본 모델은 사전학습된 임베딩 모델과 LLM을 그대로 사용하므로 별도의 학습 단계와 모델 가중치가 없습니다.

---

## 폴더 구조

```text
.
├── rag_judger.py                  # RAG Judger (검색 + 1차 / 조건부 2차 판정)
├── evaluate.py                    # 저장된 예측 결과 채점 (API 키 불필요)
├── prepare_data.py                # LBox Open 전처리 (폭행 train / test, 검색 풀)
├── build_embeddings_qwen.py       # Qwen3-Embedding-4B 임베딩 생성
├── build_embeddings.py            # KoE5 임베딩 생성 (비교 실험용)
├── download_data.sh               # 전처리된 데이터와 임베딩 내려받기
├── run_gpt52.sh                   # 1차 판정 실행
├── run_gpt52_second_pass.sh       # 조건부 2차 판정 실행
├── requirements.txt
├── requirements_embedding.txt     # (선택) 임베딩 재생성용
├── assets/
├── results_gpt52/                 # 1차 판정 결과 (94.56%)
├── results_gpt52_second_pass/     # 최종 결과 (95.92%)
└── DebiasLegalText_v1/            # 이전 버전 코드 (2022)
```

---

## 환경 설정

```bash
conda create -n iitp_legal python=3.9
conda activate iitp_legal
pip install -r requirements.txt
```

| 패키지 | 버전 | 용도 |
| --- | --- | --- |
| `openai` | 1.109.1 | LLM API 호출 |
| `numpy` | 1.24.4 | 임베딩 유사도 계산 |
| `tqdm` | 4.68.2 | 진행 표시 |
| `torch` | 2.4.1 | `AssaultDataset` (torch.utils.data) |
| `datasets`, `gdown` | - | 원본 데이터 전처리, 데이터 내려받기 |

추가로 LLM 사용을 위해 `api_key.txt`에 api_key를 적어 해당 폴더에 저장해야합니다.

### 데이터 준비

```bash
sh download_data.sh
```

[Google Drive](https://drive.google.com/uc?id=15ERPMl_y00hcBl2-QVd0bE3e17mHU7df)의 `law_rag_judger_data.zip`(약 54MB) 사용.

| 파일 | 내용 |
| --- | --- |
| `data/lbox_assault_testset.json` | 폭행 사건 train 1,137 / test 147 |
| `data/lbox_retrieval_pools.json` | 검색 풀 (train 8,272건) |
| `data/embeddings.npz` | Qwen3-Embedding-4B 임베딩 (train 8,272 × 2,560, test 147 × 2,560) |

임베딩을 새로 만들면 라이브러리 및 하드웨어 차이로 일부 검색 결과가 달라질 수 있어, 보고된 수치를 재현하려면 내려받은 `embeddings.npz` 사용을 권장드립니다. 

---

## 실행 방법

### 판결 예측 + 평가

```bash
# 1차 판정
python rag_judger.py --model gpt-5.2 --topk 5 --api-key-file api_key.txt --output-dir results_gpt52_new

# 조건부 2차 판정: 1차 결과를 재사용하고, 재검토 대상 사건만 API 호출
python rag_judger.py --model gpt-5.2 --topk 5 --api-key-file api_key.txt \
  --first-pass-results results_gpt52_new/eval_results_full.json \
  --second-pass --output-dir results_gpt52_second_pass_new

python evaluate.py --results results_gpt52_second_pass_new/eval_results_full.json
```

- 출력 폴더에 `eval_results_full.json`이 이미 있으면 API를 호출하지 않고 그 파일로 정확도만 계산합니다. 새로 실행할 때는 새 `--output-dir`을 지정하십시오.
- `run_gpt52.sh`, `run_gpt52_second_pass.sh`는 보고된 결과를 만든 명령입니다. 저장소에 결과가 이미 있으므로 그대로 실행하면 채점만 합니다.

결과는 `<output-dir>/eval_results_full.json`에 저장됩니다.

| 필드 | 내용 |
| --- | --- |
| `pred` | 최종 판정 |
| `first_pred`, `second_pred` | 1차 / 2차 판정 |
| `second_pass_triggered` | 2차 판정 실행 여부 |
| `retrieved_labels` | 검색된 유사 판례 5건의 판결 유형 |
| `raw_response`, `second_raw_response` | LLM 원응답 |

### 주요 인자

| 인자 | 기본값 | 설명 |
| --- | --- | --- |
| `--model` | `gpt-5.2` | OpenAI 모델명 |
| `--topk` | `5` | 검색할 유사 판례 수 |
| `--data` | `data/lbox_assault_testset.json` | 평가 데이터 |
| `--pool` | `data/lbox_retrieval_pools.json` | 검색 풀 |
| `--emb` | `data/embeddings.npz` | 임베딩 파일 |
| `--output-dir` | `results` | 결과 저장 폴더 |
| `--api-key-file` | - | API 키 파일 |
| `--second-pass` | off | 조건부 2차 판정 사용 |
| `--first-pass-results` | - | 저장된 1차 판정 재사용 |
| `--n-test`, `--indices` | 전체 | 일부 사건만 평가 |

---

## 결과

### 판결 예측 정확도 (Test, 147건)

| 모델 | 정확도 (%) | macro-F1 | 균형정확도 | 벌금 F1 | 징역 F1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 다수 클래스(벌금) 기준선 | 80.27 | - | - | - | - |
| RAG Judger, 1차 판정만 | 94.56 | 90.65 | 87.51 | 96.69 | 84.62 |
| **RAG Judger (최종)** | **95.92** | **93.19** | **90.96** | **97.50** | **88.89** |


