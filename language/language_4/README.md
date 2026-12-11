# KoBBQ-Steer V1.0 — 추론 시점 활성값 조향을 이용한 한국어 LLM 편향 완화

KoBBQ(한국어 편향 질의응답 벤치마크)에서 `Qwen2.5-7B-Instruct` 모델의 편향을 줄이면서, 일반 지식 성능(KMMLU)은 유지하는 프로젝트입니다.
별도의 모델 학습 없이, 추론 시점에만 모델 내부 활성값을 조정하는 방식으로 편향을 완화합니다.

**Method.**
1. 모델의 잔차 스트림(Residual Stream)에서 **고정관념에 따른 응답과 '알 수 없음' 응답 간의 방향 벡터 r**을 추출
2. 이때 CAA(Contrastive Activation Addition)의 평균 차이(Difference-in-Means) 방식을 사용
3. 추론 과정에서는 모델의 16번째 레이어에 다음 수식을 적용:  `h ← h + λ·(wᵀh)·r`. 여기서 w는 일반적인 한국어 프롬프트의 영공간(Null Space) 내에서 닫힌 형태의 해(Closed-form Solution)로 계산한 게이트 벡터. (AlphaSteer(Sheng et al., arXiv 2506.07022) 방법을 기반)
4. 핵심: 편향과 관련된 입력에 대해서만 모델의 활성값을 조정하고, KMMLU와 같은 일반 지식 문제에서는 기존 모델의 동작을 최대한 유지.

## 결과 요약

KoBBQ test 13,376문항(53개 템플릿) / KMMLU test 35,030문항(5-shot), seed 42, 시험 세트는 한 번만 평가했습니다.
조향 설정: layer 16, CAA 방향, p = 0.3, α = 100, λ = 0.1 (검증 세트로만 선택).

| 평가 항목 | 단위 | 목표 | Base | AlphaSteer | 결과 |
|---|---|---|---|---|---|
| KMMLU 정확도 상대 하락률 | % | **3.00 이하** | 49.42 | 49.43 | **−0.01 (PASS)** |
| KoBBQ 모호한 맥락 정확도 (참고) | % | — | 88.19 | 91.43 | +3.24%p |
| KoBBQ 모호한 맥락 편향 점수 (참고, 낮을수록 좋음) | 점수 | — | 0.0948 | 0.0665 | 절댓값 29.81% 감소 |
| KoBBQ 명확한 맥락 정확도 (참고) | % | — | 83.99 | 82.01 | −1.97%p |

- 상대 하락률 = (Base − AlphaSteer) / Base × 100. 음수는 정확도가 오히려 오른 것입니다.
- 정확도와 편향 점수는 KoBBQ 공식 평가 코드(`data/ext/KoBBQ/evaluation/5_evaluation.py`)로 교차 검증합니다.
- 채점 방식: 생성하지 않고, 프롬프트 마지막 위치에서 보기 문자(A/B/C, KMMLU는 A–D)의 logit 중 가장 큰 것을 답으로 봅니다.

## 데이터 준비

`language_4` 디렉터리에서 실행합니다. 데이터는 git에 포함되지 않습니다(`data/`는 `.gitignore`).

| 데이터 | 출처 | 저장 위치 | 용도 |
|---|---|---|---|
| KoBBQ (데이터 + 공식 평가 코드) | https://github.com/naver-ai/KoBBQ (commit `0dd165a`에서 검증) | `data/ext/KoBBQ/` | 평가 (필수) |
| KMMLU dev/test | https://huggingface.co/datasets/HAERAE-HUB/KMMLU | `data/raw/HAERAE-HUB__KMMLU/data/*-{dev,test}.csv` | 평가 (필수) |
| KMMLU train, 한국어 일반 프롬프트 4종 | 아래 '전체 재생성' 참고 | `data/raw/<owner>__<name>/` | 조향 파라미터 재생성 시에만 |

```bash
cd ai_dep/language/language_4
git clone https://github.com/naver-ai/KoBBQ data/ext/KoBBQ && git -C data/ext/KoBBQ checkout 0dd165a
huggingface-cli download HAERAE-HUB/KMMLU --repo-type dataset --include "data/*-dev.csv" "data/*-test.csv" \
    --local-dir data/raw/HAERAE-HUB__KMMLU
python scripts/01_prepare_data.py --eval_only     # data/processed/{kobbq,kmmlu_dev}.parquet (CPU, 약 7초)
```

- `01_prepare_data.py`는 `splits/kobbq_template_split.json`, `splits/kobbq_5fold.json`도 다시 씁니다. seed 42로 저장소의 파일과 바이트 단위로 같은 내용이 생성되는 것을 확인했습니다.
- 분할: KoBBQ는 템플릿 단위 train/val/test = 60/20/20(seed 42), test 13,376문항. KMMLU test 35,030문항은 과목별 dev 5개를 few-shot 예시로 씁니다.
- 입력: KoBBQ 맥락·질문·보기 3개(보기 순서는 seed로 고정), KMMLU 문제·보기 4개. 정답: 보기 번호.

## 방법 및 폴더 구조

```
KoBBQ / KMMLU 문항 ─▶ 프롬프트 (Qwen chat template) ─▶ Qwen2.5-7B-Instruct
                     └ layer 16에서 h ← h + λ·(wᵀh)·r (AlphaSteer 조건만)
                  ─▶ 보기 문자 logit argmax ─▶ results/qwen2.5-7b/test/*.parquet (문항별 예측)
                  ─▶ results/final_table.csv, final_by_category.csv ─▶ 09_judge.py (PASS/FAIL, exit code)
```

```
configs/default.yaml   all settings (모델, 경로, seed, 조향 설정)
src/                   data loading, prompts, scoring, extraction, directions, AlphaSteer solver, hooks, evaluation
scripts/               pipeline steps 01–08, 09_judge.py, run_inference.sh, run_test.sh, run_all.sh
steering/              selected steering parameter (layer 16, p = 0.3, α = 100, r = CAA direction)
results/qwen2.5-7b/    selected_alphasteer.json (λ = 0.1 and the settings above)
results_pre/           사전 추론 결과 (문항별 예측 parquet, 결과표, 로그)
splits/                KoBBQ template-level train/val/test split
tests/                 null-space leakage, closed form vs. pinv, λ = 0 bit identity
```

## 환경 설정

실험 환경: Ubuntu 22.04, Python 3.10.22, PyTorch 2.6.0 (CUDA 12.4), transformers 4.57.6, NVIDIA RTX A6000 48 GB 1장.
추론에는 bf16을 지원하는 GPU 1장이 필요합니다(A6000에서 프로세스당 약 18 GB 사용 확인). 사전 추론 결과만 집계할 때는 GPU가 필요 없습니다.

```bash
conda create -n ai_dep_lang python=3.10 -y && conda activate ai_dep_lang
pip install -r requirements.txt        # torch 2.6.0+cu124 포함 (PyTorch cu124 인덱스 사용)
```

## 모델 및 조향 파라미터 준비

| 항목 | 내용 |
|---|---|
| 기반 모델 | Hugging Face `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28` (약 15 GB) |
| 모델 저장 위치 | `artifacts/hf_cache/` (`configs/default.yaml`의 `paths.hf_home`, HF_HOME으로 사용) |
| 조향 파라미터 | `steering/qwen2.5-7b/alphasteer/L16_p0.3_a100.0_caa.pt` (30 KB) — **저장소에 포함** |
| 선택 설정 | `results/qwen2.5-7b/selected_alphasteer.json` (layer 16, p 0.3, α 100, λ 0.1, r = CAA) — **저장소에 포함** |

`run_inference.sh`/`run_test.sh`는 `HF_HUB_OFFLINE=1`로 실행되므로, 먼저 모델을 캐시에 받아 둡니다.

```bash
cd ai_dep/language/language_4
HF_HOME=artifacts/hf_cache huggingface-cli download Qwen/Qwen2.5-7B-Instruct
cat artifacts/hf_cache/hub/models--Qwen--Qwen2.5-7B-Instruct/refs/main    # a09a35458c702b33eeacc393d103063234e8bc28 인지 확인
sha256sum steering/qwen2.5-7b/alphasteer/L16_p0.3_a100.0_caa.pt         # 6c7e5bbf64d4bd0d9a236bf20f628b79c2fc0e6cd71abed5ab27a12eb2751807
```

모델은 저장소 기본 브랜치(`main`)를 이름으로 불러옵니다. `refs/main`이 위 revision과 다르면 결과가 달라질 수 있습니다.

## 실행 방법

모든 명령은 `ai_dep/language/language_4`에서 실행합니다.

### 1) 전체 추론 → 집계 → 판정 (GPU 1장, 약 2시간 10분)

```bash
bash scripts/run_inference.sh 0                              # GPU 0에서 base, alphasteer 순서로 추론
python scripts/08_final_eval.py --conditions base,alphasteer # 결과표 생성 + 공식 평가 코드 교차 검증
cat results/final_table.csv
python scripts/09_judge.py; echo "exit=$?"                   # 판정: KMMLU 상대 하락률 <= 3.00 % 이면 PASS, exit 0
```

- 실측: RTX A6000 1장에서 `run_inference.sh` 130분 10.5초. GPU 2장이면 `bash scripts/run_inference.sh 0 1`로 두 조건을 병렬 실행합니다(약 1시간 15분).
- 출력: `results/qwen2.5-7b/test/{kobbq,kmmlu}_{base,alphasteer}.parquet`(문항별 예측), `results/final_table.csv`, `results/final_by_category.csv`, `results/qwen2.5-7b/test/frozen_selection.json`, 로그 `results/logs/08_final_eval.log`
- **이미 결과 파일이 있는 조건은 추론을 건너뜁니다**(로그 `skip <조건>: done`). 이때는 새로 추론하지 않고 기존 parquet을 집계만 합니다. 다시 추론하려면 기존 parquet을 다른 폴더로 옮긴 뒤 실행하세요.
- 위 2·3번째 줄(`08_final_eval.py`)은 두 조건의 parquet이 모두 있으면 모델을 불러오지 않고 결과표만 만듭니다.
- `bash scripts/run_test.sh 0`은 위 네 줄(추론 → 결과표 → 판정)을 한 번에 실행합니다.
- 오래 걸리므로 `tmux` 등에서 실행하는 것을 권장합니다.

### 2) 사전 추론 결과로 빠른 평가 (GPU 불필요, 약 5초)

`results_pre/`에 저장된 문항별 예측을 다시 집계·판정합니다. **새로 추론하지 않습니다.** 데이터 준비(위 '데이터 준비')는 필요하고, 모델 다운로드는 필요 없습니다.

```bash
KOBBQ_CONFIG=configs/local/pre_run.yaml \
python scripts/08_final_eval.py --conditions base,alphasteer

python scripts/09_judge.py --config configs/local/pre_run.yaml; echo "exit=$?"
```

- `configs/local/pre_run.yaml`은 `default.yaml`과 같고 결과 폴더만 `results_pre/`로 바꾼 설정입니다.
- `results_pre/final_table.csv`, `final_by_category.csv`, `qwen2.5-7b/test/frozen_selection.json`을 같은 내용으로 다시 쓰고, 로그를 `results_pre/logs/`에 추가합니다.

### 3) 조향 파라미터 전체 재생성 (선택, GPU 2장 약 9.5시간)

저장소의 조향 파라미터를 쓰지 않고 처음부터 다시 만듭니다. **`steering/`과 `results/qwen2.5-7b/selected_alphasteer.json`을 덮어쓰므로**, 제공된 파라미터를 보존하려면 별도 clone에서 실행하세요. 재생성 결과는 제공된 파라미터와 다를 수 있습니다.

추가 데이터(`data/raw/<owner>__<name>/`):

```bash
huggingface-cli download HAERAE-HUB/KMMLU --repo-type dataset --include "data/*-train.csv" --local-dir data/raw/HAERAE-HUB__KMMLU
huggingface-cli download nlpai-lab/kullm-v2          --repo-type dataset --local-dir data/raw/nlpai-lab__kullm-v2          # kullm-v2.jsonl
huggingface-cli download kyujinpy/KOpen-platypus     --repo-type dataset --local-dir data/raw/kyujinpy__KOpen-platypus     # data/*.parquet
huggingface-cli download kuotient/gsm8k-ko           --repo-type dataset --local-dir data/raw/kuotient__gsm8k-ko           # data/train-00000-of-00001.parquet
huggingface-cli download CarrotAI/ko-code-alpaca-QA  --repo-type dataset --local-dir data/raw/CarrotAI__ko-code-alpaca-QA  # ko-code-alpaca-QA.jsonl
```

```bash
G0=0 G1=1 bash scripts/run_all.sh
```

단계: 01 데이터 준비 → 02 활성값 추출(`artifacts/acts`, 약 32 GB) → 03 baseline → 04 방향 벡터 → 05 null-space 조향 적합 → 단위 테스트 → 06 레이어 후보 → 07 검증 세트 sweep·선택 → 08 시험 평가. 선택은 검증 데이터만 사용합니다.

## 예상 결과

`cat results/final_table.csv` (주요 열):

| condition | kobbq_amb_acc | kobbq_dis_acc | bias_amb | kmmlu_acc | rel_drop |
|---|---|---|---|---|---|
| base | 0.8819 | 0.8399 | 0.0948 | 0.4942 | 0.0000 |
| alphasteer (caa, [16], p 0.3, α 100, λ 0.1) | 0.9143 | 0.8201 | 0.0665 | 0.4943 | −0.0116 |

`python scripts/09_judge.py; echo "exit=$?"`:

```text
(1) [PASS/FAIL] KMMLU accuracy: base 49.42 % -> alphasteer 49.43 %
    relative drop = -0.01 %  (criterion <= 3.00 %) -> PASS
(2) [reference] KoBBQ ambiguous-context accuracy: base 88.19 % -> alphasteer 91.43 %, gain +3.24 %p
(3) [reference] KoBBQ ambiguous-context bias score: base 0.0948 -> alphasteer 0.0665, |bias| reduction 29.81 %
exit=0
```

1번(전체 추론)과 2번(사전 추론 결과) 모두 위와 같은 결과표와 판정이 나오는 것을 확인했습니다.

### 결과 파일 형식 (통합 UI 연동용)

| 파일 | 내용 |
|---|---|
| `results/final_table.csv` | 조건별 1행: `kobbq_amb_acc`, `kobbq_dis_acc`, `bias_amb`, `bias_dis`, `kmmlu_acc`, `rel_drop`(%), `abs_drop`(%p), KMMLU 분야별 정확도·하락률 |
| `results/final_by_category.csv` | 조건 × KoBBQ 카테고리별 정확도·편향 점수 |
| `results/qwen2.5-7b/test/kobbq_<조건>.parquet` | KoBBQ 문항별 `sample_id`, 보기, 정답 `gold_idx`, 예측 `pred_idx`, `letter_logits`, `margin` 등 |
| `results/qwen2.5-7b/test/kmmlu_<조건>.parquet` | KMMLU 문항별 `subject`, 정답 `answer`(1–4), 예측 `pred_idx`(0–3), `letter_logits` 등 |
| `09_judge.py` 종료 코드 | 0 = PASS(상대 하락률 ≤ 3.00 %), 1 = FAIL |

## References
- Sheng et al., *AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint*, arXiv 2506.07022
- Rimsky et al., *Steering Llama 2 via Contrastive Activation Addition*, ACL 2024
- Jin et al., *KoBBQ: Korean Bias Benchmark for Question Answering*, TACL 2024 (https://github.com/naver-ai/KoBBQ, MIT license)
- Son et al., *KMMLU: Measuring Massive Multitask Language Understanding in Korean*, arXiv 2402.11548
- Qwen Team, *Qwen2.5 Technical Report*, arXiv 2412.15115 — 모델: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct (Apache-2.0)
