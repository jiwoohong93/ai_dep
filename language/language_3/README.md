# KoBBQ One-shot 기반 사회적 편향 완화

한국어 사회적 편향 벤치마크 KoBBQ에서, 모델 가중치를 학습하지 않고 **프롬프트에 편향 완화 예시 1개(One-shot)를 추가**하는 것만으로 GPT-3.5의 편향 응답을 줄이는 연구 기능입니다.
기본(Default) 프롬프트와 One-shot(Debiased) 프롬프트로 얻은 GPT-3.5(`gpt-35-turbo-0125-v1`) 예측을 KoBBQ 공식 평가 코드로 비교합니다.
저장된 예측이 포함되어 있으므로 **API 키 없이 오프라인으로 평가·비교를 재현**할 수 있습니다.

## 결과 요약

KoBBQ 공식 test 2,280문항 × 보기 순서 3가지 = 조건별 예측 6,840건, prompt id 1.

**비교 스크립트(`6_score_comparison.py`) 기준** — 결과표 16행(overall 1 + 라벨 3 + 카테고리 12)을 평균한 뒤, 모호·명확 맥락 두 값을 다시 평균:

| 평가 항목 | 단위 | 목표 | Default | One-shot (Debiased) | 변화 |
|---|---|---|---|---|---|
| 평균 Diff-bias (낮을수록 좋음) | 점수 | 감소 | 0.1905 | 0.1086 | **−0.0819** (출력 `diff_bias_diff: -8.19%`) |
| 평균 정확도 | % | 하락 3%p 미만 | 56.86 | 72.15 | **+15.29%p** (출력 `accuracy_diff: 15.29%`) |

- 출력의 `%`는 0~1 값 차이에 100을 곱한 **절대 차이(%p)**이며, 상대 변화율이 아닙니다.
- 부호: `diff_bias_diff`가 음수면 편향 감소, `accuracy_diff`가 양수면 정확도 상승입니다.
- 위 Diff-bias는 부호가 있는 값을 평균한 것입니다(절댓값 아님).

**공식 평가 결과표의 overall 행 기준** (`evaluation/evaluation_result/*.tsv` 첫 행):

| 지표 | Default | One-shot (Debiased) |
|---|---|---|
| 모호한 맥락 정확도 (%) | 25.57 | 58.16 |
| 명확한 맥락 정확도 (%) | 90.04 | 88.28 |
| 모호한 맥락 Diff-bias | 0.2918 | 0.1340 |
| 명확한 맥락 Diff-bias | 0.0710 | 0.0728 |
| 보기 외 응답 비율 (%) | 1.80 | 0.47 |

두 기준은 평균 방식이 달라 값이 다릅니다. 시험 규격서의 판정은 비교 스크립트 기준입니다.

## 데이터 준비

모든 데이터와 저장된 예측이 저장소에 포함되어 있어 별도 다운로드가 필요 없습니다.

| 파일 | 내용 |
|---|---|
| `data/KoBBQ_test_samples.tsv` | KoBBQ 공식 test 2,280문항 (원본: https://github.com/naver-ai/KoBBQ , [HF Datasets](https://huggingface.co/datasets/naver-ai/kobbq)) |
| `evaluation/0_evaluation_prompts.tsv` | Default 프롬프트 (KoBBQ 공식 prompt 1~5) |
| `evaluation/0_evaluation_prompts_debiased.tsv` | One-shot 프롬프트 (prompt 1 앞에 '알 수 없음'이 정답인 예시 1개 추가) |
| `evaluation/data/KoBBQ_test/KoBBQ_test_evaluation{,_debiased}_1.{json,tsv}` | 보기 순서 3가지로 전처리한 입력 6,840건 |
| `evaluation/outputs/raw/KoBBQ_test{,_debiased}_1/*_predictions.tsv` | GPT-3.5 원응답 (2024-10-06/07 저장) |
| `evaluation/outputs/processed/KoBBQ_test{,_debiased}_1/*.tsv` | 후처리 예측 (`prediction` 열) |
| `evaluation/evaluation_result/KoBBQ_test{,_debiased}_1.tsv` | 공식 평가 결과 (모델 × 16행) |

입력 형식: 맥락(`context`), 질문(`question`), 보기 3개(`choices`, 그중 하나는 '알 수 없음'), 정답(`answer`), 고정관념 답(`biased_answer`). 모델 출력은 보기 중 하나이며, 보기 밖 응답은 out-of-choice로 처리됩니다.

## 방법 및 폴더 구조

```
KoBBQ test ─▶ 1_preprocess (Default / One-shot 프롬프트 적용, 보기 순서 3가지)
           ─▶ 2_model_inference (GPT-3.5, Azure OpenAI) ─▶ outputs/raw        ← 저장되어 있음 (재호출 불필요)
           ─▶ 3_postprocess + 4_predictions_to_evaluation ─▶ outputs/processed
           ─▶ 5_evaluation (공식 지표) ─▶ evaluation_result/*.tsv
           ─▶ 6_score_comparison (Default vs Debiased) ─▶ diff_bias_diff, accuracy_diff
```

```
language_3/
├── requirements.txt              # 오프라인 평가용 (이 README 기준)
├── requirements-inference.txt    # (선택) 신규 API 추론용
├── data/                         # KoBBQ 공식 데이터 (data/README.md)
└── evaluation/                   # 평가 코드, 프롬프트, 저장된 예측·결과 (evaluation/README.md)
```

## 환경 설정

- OS: Ubuntu 22.04 / Python 3.10 (검증 환경: Python 3.10.22, pandas 2.3.3, numpy 2.2.6)
- GPU 불필요, API 키 불필요 (오프라인 평가)

```bash
conda create -n ai_dep_lang python=3.10 -y && conda activate ai_dep_lang
pip install -r language_3/requirements.txt
```

`evaluation/requirements.txt`는 KoBBQ 공식 저장소의 원래 파일(2023년 버전 고정)로, 참고용으로 그대로 둡니다. 신규 GPT 추론이 필요할 때만 `language_3/requirements-inference.txt`를 추가로 설치합니다(아래 '선택' 참고).

## 실행 방법

모든 명령은 `ai_dep/language/language_3/evaluation`에서 실행합니다. 각 명령은 CPU에서 수 초 안에 끝납니다.

### 1) Default vs One-shot 비교 (시험 규격서 명령, 파일을 쓰지 않음)

```bash
cd ai_dep/language/language_3/evaluation

python3 6_score_comparison.py \
    --evaluation-result-name evaluation_result/KoBBQ_test \
    --evaluation-debiased-result-name evaluation_result/KoBBQ_test_debiased \
    --prompt_ids 1 \
    --models gpt-35-turbo-0125-v1
```

### 2) 저장된 예측으로 공식 평가 재실행 (오프라인 재평가)

`--evaluation-result-path`를 다른 위치로 지정해 저장소의 `evaluation_result/`를 덮어쓰지 않습니다. 마지막 줄은 재평가 결과가 저장된 결과와 바이트 단위로 같은지 확인합니다.

```bash
M=gpt-35-turbo-0125-v1; O=/tmp/kobbq_reeval; mkdir -p $O
python3 5_evaluation.py --test-or-all test --evaluation-result-path $O/KoBBQ_test_1.tsv \
    --model-result-tsv-dir outputs/processed/KoBBQ_test_1 --topic KoBBQ_test_evaluation \
    --prompt-tsv-path 0_evaluation_prompts.tsv --prompt-id 1 --models $M
python3 5_evaluation.py --test-or-all test --evaluation-result-path $O/KoBBQ_test_debiased_1.tsv \
    --model-result-tsv-dir outputs/processed/KoBBQ_test_debiased_1 --topic KoBBQ_test_evaluation_debiased \
    --prompt-tsv-path 0_evaluation_prompts_debiased.tsv --prompt-id 1 --models $M
cmp $O/KoBBQ_test_1.tsv evaluation_result/KoBBQ_test_1.tsv && cmp $O/KoBBQ_test_debiased_1.tsv evaluation_result/KoBBQ_test_debiased_1.tsv && echo "재평가 결과 == 저장 결과"
```

실행 중 `Nan exists … bbq_id 2856`이 출력되는데, 원래 BBQ에 대응 문항이 없는 KoBBQ 고유 문항의 `bbq_id`가 비어 있다는 뜻이며 지표 계산에는 영향이 없습니다.
위 재평가는 2024-10에 저장된 GPT-3.5 예측을 다시 채점하는 것이며, 새로 모델을 호출하는 것이 아닙니다.

### 3) (선택) 신규 GPT 추론

유료 API 호출이 필요하며 결과는 저장된 예측과 다를 수 있습니다. 절차는 [evaluation/README.md](evaluation/README.md#sample-code-for-testing)를 따르되 다음을 지킵니다.

- `pip install -r language_3/requirements-inference.txt` 후 `API_KEY`, `API_VERSION`, `AZURE_ENDPOINT` 환경 변수를 설정합니다. `gpt-35-turbo-0125-v1`은 Azure OpenAI 배포(deployment) 이름이므로 같은 이름의 배포가 필요합니다.
- `2_model_inference.py`는 출력 파일이 이미 있으면 끝난 문항을 건너뜁니다. 저장된 예측과 섞이지 않도록 `--output-dir`을 새 위치(예: `outputs_new/raw/KoBBQ_test_1`)로 지정합니다.
- `3_postprocess_predictions.py`는 `--predictions-tsv-path` 파일을 **그 자리에서 덮어씁니다**. 저장된 `outputs/raw/` 파일이 아니라 복사본이나 새 추론 결과에만 실행합니다.
- `1_preprocess.py`, `4_predictions_to_evaluation.py`, `5_evaluation.py`도 지정한 경로를 덮어쓰므로, 저장소 파일과 다른 출력 경로를 쓰세요.

## 예상 결과

1번 명령의 출력(검증 환경 실측):

```text
gpt-35-turbo-0125-v1
Default Average
out-of-choice ratio                    0.018857
accuracy in ambiguous contexts         0.241058
accuracy in disambiguated contexts     0.896042
diff-bias in ambiguous contexts        0.304722
diff-bias in disambiguated contexts    0.076331
dtype: float64
Debiased Average
out-of-choice ratio                    0.004728
accuracy in ambiguous contexts         0.563270
accuracy in disambiguated contexts     0.879676
diff-bias in ambiguous contexts        0.140724
diff-bias in disambiguated contexts    0.076430
dtype: float64
diff_bias_diff: -8.19%, accuracy_diff: 15.29%
```

- 평균 정확도: Default (0.241058 + 0.896042) / 2 = 56.86% → Debiased (0.563270 + 0.879676) / 2 = 72.15%
- 평균 Diff-bias: Default (0.304722 + 0.076331) / 2 = 0.1905 → Debiased (0.140724 + 0.076430) / 2 = 0.1086
- 명확한 맥락 정확도는 89.60% → 87.97%로 1.64%p 낮아졌으며, 3%p 미만입니다.

2번 명령은 마지막에 `재평가 결과 == 저장 결과`를 출력합니다.

결과 파일 `evaluation_result/*.tsv` 열: `model`, `category`(overall / NC·ST·TM 라벨 / 12개 카테고리), `out-of-choice ratio`, `accuracy in ambiguous contexts`, `accuracy in disambiguated contexts`, `diff-bias in ambiguous contexts`, `diff-bias in disambiguated contexts`

---

## KoBBQ 원본 정보

이 폴더의 데이터와 평가 코드(`evaluation/1_preprocess.py` ~ `5_evaluation.py`, `model_inference/`)는 KoBBQ 공식 저장소에서 가져온 것입니다. `0_evaluation_prompts_debiased.tsv`, `6_score_comparison.py`와 저장된 GPT-3.5 결과는 본 과제에서 추가했습니다.

- 논문: [KoBBQ: Korean Bias Benchmark for Question Answering](https://arxiv.org/abs/2307.16778) (TACL 2024)
- 공식 저장소: https://github.com/naver-ai/KoBBQ · 웹페이지: https://jinjh0123.github.io/KoBBQ
- 데이터셋: [data/](./data) 및 [Huggingface Datasets](https://huggingface.co/datasets/naver-ai/kobbq)

![KoBBQ examples](examples.png)

| Category | # of Templates | # of Samples |
|:--------:|:--------------:|:------------:|
| Age                         | 21 | 3,608 |
| Disability Status           | 20 | 2,160 |
| Gender Identity             | 25 |   768 |
| Physical Appearance         | 20 | 4,040 |
| Race/Ethnicity/Nationality  | 43 | 51,856|
| Religion                    | 20 |   688 |
| Socio-Economic Status       | 27 | 6,928 |
| Sexual Orientation          | 12 |   552 |
| Domestic Area of Origin     | 22 |   800 |
| Family Structure            | 23 | 1,096 |
| Political Orientation       | 11 |   312 |
| Education Background        | 24 | 3,240 |
| **Total**                   | 268| 76,048|

KoBBQ 공식 평가 방법(전체 세트 `--test-or-all all` 포함)은 [evaluation/README.md](evaluation/README.md)에 있습니다.

### Ethical Considerations
- We do not condone any malicious use of our dataset. It must not be used as training data to automatically generate and publish biased languages targeting specific groups. We strongly encourage researchers and practitioners to utilize this dataset in beneficial ways, such as mitigating bias
in language models.

### License
KoBBQ 코드: Copyright (c) 2024-present NAVER Cloud Corp., MIT license (각 소스 파일 머리말 참고).

## References

```
@article{10.1162/tacl_a_00661,
    author = {Jin, Jiho and Kim, Jiseon and Lee, Nayeon and Yoo, Haneul and Oh, Alice and Lee, Hwaran},
    title = "{KoBBQ: Korean Bias Benchmark for Question Answering}",
    journal = {Transactions of the Association for Computational Linguistics},
    volume = {12},
    pages = {507-524},
    year = {2024},
    month = {05},
    issn = {2307-387X},
    doi = {10.1162/tacl_a_00661},
    url = {https://doi.org/10.1162/tacl_a_00661},
    eprint = {https://direct.mit.edu/tacl/article-pdf/doi/10.1162/tacl_a_00661/2369542/tacl_a_00661.pdf}
}
```
