# K-SafeLang Detector V1.0 — 한국어 혐오 표현 탐지

KOLD 데이터(`KOLD/data/kold_v1.json`)로 KLUE BERT/RoBERTa를 fine-tuning해, 댓글(기사·영상 제목 포함)의 혐오 여부를 판별합니다(Level A, OFF vs NOT).
같은 방식으로 학습한 대상 유형(Level B)·대상 집단(Level C)·혐오/대상 표현 위치(span) 모델을 묶어, 문장 하나를 넣으면 단계별 분석 결과를 출력하는 데모(`demo.py`)를 제공합니다.

## 결과 요약

| 평가 항목 | 단위 | 목표 | 실제 결과 |
|---|---|---|---|
| Level A 혐오 여부 test 정확도 (KLUE RoBERTa-large, seed 1) | % | 70 이상 | **84.57** (F1 84.49) |
| Level A test 정확도, seed 5개 평균 ± 표준편차 | % | 70 이상 | **84.62 ± 0.19** |

모델별 Level A 결과(test 4,043개, seed 5개 평균 ± 표준편차):

| Model | lr / epoch | Accuracy | F1 (OFF) |
|---|---|---|---|
| klue/bert-base | 5e-5 / 1 | 83.2 ± 0.3% | 83.1 |
| klue/roberta-base | 3e-5 / 2 | 83.4 ± 0.3% | 83.4 |
| klue/roberta-large | 1e-5 / 2 | **84.6 ± 0.2%** | 84.6 |

모든 run(3 모델 × 5 seed)이 70%를 넘었고, 가장 낮은 값은 82.6%입니다.
lr과 epoch은 dev F1 기준으로 골랐으며, test는 최종 평가에만 사용했습니다.
Level B/C와 span 결과는 `runs/results.md`(논문 Table 5·6 형식)에 있습니다.

## 데이터 준비

| 항목 | 내용 |
|---|---|
| 데이터셋 | KOLD v1 (40,429건). 공식 출처 https://github.com/boychaboy/KOLD |
| 원본 위치 | `language/KOLD/data/kold_v1.json` (배치 방법은 [language_1 README](../language_1/README.md#데이터-준비)) |
| 분할 | 80/10/10, split seed 42: **train 32,343 / dev 4,043 / test 4,043** (OFF·TGT·Level C 속성으로 층화) |
| 분할 파일 | `language_2/data/{train,dev,test}.jsonl` — **저장소에 포함** |

분할 파일은 저장소에 들어 있으므로 바로 학습할 수 있습니다. 원본에서 다시 만들려면 다음을 실행합니다(같은 seed 42로 같은 파일이 생성되며, 기존 파일을 덮어씀).

```bash
cd ai_dep/language
python language_2/prepare_data.py            # [--data PATH] [--out DIR] [--seed 42]
```

`*.jsonl` 한 줄 형식(입력: `title`+`comment` 문장쌍, 정답: `off`, `tgt`, `grp_fine`, span):

```json
{"guid": "kold-v1_28942", "title": "...", "comment": "...", "off": 1, "tgt": "UNT", "grp": null, "grp_fine": null, "off_spans": [[4, 8]], "tgt_spans": []}
```

## 방법 및 폴더 구조

```
(제목, 댓글) ─▶ KLUE 토크나이저 (문장쌍, 최대 160 토큰)
             ─▶ Level A 분류 (OFF/NOT) ─▶ OFF이면 Level B 대상 유형 (UNT/IND/OTH/GRP)
                                        ├▶ offensive span / target span (BIO 토큰 분류 → 문자 구간)
                                        └▶ GRP이면 Level C 대상 집단 (27개 세부 그룹)
```

```
language_2/
├── prepare_data.py     # KOLD → data/{train,dev,test}.jsonl (80/10/10, seed 42)
├── train.py            # 단일 task fine-tuning → <out>/metrics.json (--save_model 시 <out>/model)
├── sweep.py            # lr·epoch 탐색(search) + seed 5개 최종 학습(final), 여러 GPU 병렬
├── aggregate.py        # runs/ → runs/results.{md,json}
├── demo.py             # 학습된 5개 모델로 단계별 추론 (CLI / 대화형 / --json / --web)
├── requirements.txt
├── data/               # 분할 파일 (저장소 포함)
└── runs/
    ├── best_config.json, results.{md,json}       # 선택된 설정, 집계 결과
    ├── search/…/metrics.json                      # 탐색 결과
    └── final/<task>/<model>/s<seed>/metrics.json  # 최종 결과 (model/ 체크포인트는 git 제외)
```

## 환경 설정

- OS: Ubuntu 22.04 / Python 3.10 / CUDA 12.4 (검증 환경: RTX A6000 48 GB, driver 595)
- 학습: bf16을 지원하는 GPU 1장 필요(48 GB A6000에서 검증, 배치 32 기준. 최소 메모리는 따로 측정하지 않음)
- 데모(`demo.py`): GPU가 있으면 GPU, 없으면 CPU로 자동 실행

```bash
conda create -n ai_dep_lang python=3.10 -y && conda activate ai_dep_lang
pip install -r language_2/requirements.txt        # torch 2.6.0+cu124 포함 (PyTorch cu124 인덱스 사용)
```

language_4와 같은 `ai_dep_lang` 환경을 그대로 써도 됩니다. 웹 데모(`--web`)를 쓸 때만 `pip install gradio==5.49.1`이 추가로 필요합니다(검증 환경에는 미설치).

## 모델 및 가중치 준비

| 구분 | 내용 |
|---|---|
| 사전학습 모델 | Hugging Face `klue/roberta-large` (`klue/bert-base`, `klue/roberta-base`). 학습 시 자동 다운로드 |
| 학습된 체크포인트 | git에 포함되지 않음(`.gitignore`). 외부 저장소 링크: **(업로드 후 기재 예정)** |

`demo.py`는 **5개 task 체크포인트가 모두 있어야** 실행됩니다(Level A만으로는 실행되지 않음). 검증에 사용한 체크포인트는 모두 KLUE RoBERTa-large, seed 1입니다.

| task | 역할 | 학습 설정 (lr / epoch) | 크기 |
|---|---|---|---|
| `A` | 혐오 여부 OFF/NOT | 1e-5 / 2 | 1.35 GB |
| `B` | 대상 유형 UNT/IND/OTH/GRP | 1e-5 / 4 | 1.35 GB |
| `C` | 대상 집단 27-class | 5e-5 / 4 | 1.35 GB |
| `off_span` | 혐오 표현 위치 | 1e-5 / 3 | 1.34 GB |
| `tgt_span` | 대상 표현 위치 | 3e-5 / 3 | 1.34 GB |

배치 위치(둘 중 하나):

```
language_2/runs/final/<task>/roberta-large/s1/model/     # 기본 위치 (demo.py가 자동 탐색)
<DIR>/<task>/model/  또는  <DIR>/<task>/                  # --models_dir DIR 로 지정
```

각 `model/` 폴더에 필요한 파일: `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`

외부 링크가 없을 때는 아래 명령으로 직접 만들 수 있습니다(GPU 1장, 5개 합계 약 1시간). 기존 `runs/final/*/roberta-large/s1/metrics.json`을 덮어쓰므로, 기존 결과를 보존하려면 `--out`을 다른 경로로 지정하고 `--models_dir`로 데모를 실행하세요.

```bash
cd ai_dep/language
O=language_2/runs/ckpt                                   # 새 출력 위치 (기존 결과 보존)
CUDA_VISIBLE_DEVICES=0 python language_2/train.py --task A        --model klue/roberta-large --lr 1e-5 --epochs 2 --seed 1 --out $O/A        --save_model
CUDA_VISIBLE_DEVICES=0 python language_2/train.py --task B        --model klue/roberta-large --lr 1e-5 --epochs 4 --seed 1 --out $O/B        --save_model
CUDA_VISIBLE_DEVICES=0 python language_2/train.py --task C        --model klue/roberta-large --lr 5e-5 --epochs 4 --seed 1 --out $O/C        --save_model
CUDA_VISIBLE_DEVICES=0 python language_2/train.py --task off_span --model klue/roberta-large --lr 1e-5 --epochs 3 --seed 1 --out $O/off_span --save_model
CUDA_VISIBLE_DEVICES=0 python language_2/train.py --task tgt_span --model klue/roberta-large --lr 3e-5 --epochs 3 --seed 1 --out $O/tgt_span --save_model
# 이후 데모: python language_2/demo.py --models_dir language_2/runs/ckpt --text "..."
```

## 실행 방법

모든 명령은 `ai_dep/language` 디렉터리에서 실행합니다.

### 1) 성능 재현: Level A 학습·평가 (GPU 1장, 약 6~12분)

```bash
cd ai_dep/language
CUDA_VISIBLE_DEVICES=0 python language_2/train.py \
    --task A --model klue/roberta-large \
    --lr 1e-5 --epochs 2 --seed 1 \
    --out language_2/runs/kgct_test
```

- 학습이 끝나면 dev/test 점수가 출력되고 `--out` 디렉터리의 `metrics.json`에 저장됩니다. `test.accuracy`가 정확도입니다.
- `runs/kgct_test`는 시험 때 사용한 출력 경로입니다. 같은 경로로 다시 실행하면 그 안의 `metrics.json`을 덮어씁니다. 새로 재현할 때는 `--out language_2/runs/repro/A_s1`처럼 다른 경로를 쓰세요.
- 학습 시간은 RTX A6000 1장에서 약 6분이며(실측 train 334초 + 평가), 다른 작업과 GPU를 같이 쓰면 최대 12분 정도 걸립니다. 같은 seed로 다시 학습하면 test 정확도가 똑같이 나옵니다(seed 1: 84.57%).
- 체크포인트는 저장하지 않습니다. 저장하려면 `--save_model`을 붙입니다(`<out>/model`, 약 1.3 GB).

저장된 5개 seed의 정확도를 한 번에 확인:

```bash
python -c "import json,glob; [print(f, round(json.load(open(f))['test']['accuracy'],2)) for f in sorted(glob.glob('language_2/runs/final/A/*/s*/metrics.json'))]"
```

### 2) 학습된 모델로 추론: `demo.py` (체크포인트 5개 필요, GPU 또는 CPU)

```bash
cd ai_dep/language
python language_2/demo.py --text "댓글" --title "기사 제목(선택)"          # 텍스트 출력
python language_2/demo.py --text "댓글" --title "기사 제목(선택)" --json   # JSON 출력 (통합 UI 연동용)
python language_2/demo.py                                                  # 대화형: '제목 || 댓글' 한 줄씩, 빈 줄로 종료
python language_2/demo.py --models_dir DIR --text "댓글"                   # 다른 위치의 체크포인트 사용
python language_2/demo.py --web --port 7860                                # 웹 UI (gradio 필요)
```

- 모델 5개를 불러오는 데 GPU에서 약 20~50초, CPU에서는 약 10초가 걸렸습니다(검증 환경 실측 기준, 디스크 캐시 상태에 따라 다름).
- 사용한 체크포인트 경로가 stderr로 출력됩니다. 결과만 받으려면 `2>/dev/null`을 붙입니다.
- `--share`는 gradio 공개 링크를 만들어 외부에 노출되므로 필요할 때만 씁니다.

### 3) 전체 재현 (선택, 장시간)

논문 Table 5·6 전체(Level A/B/C, span)를 재현하려면 `python language_2/sweep.py --gpus 0,1,2,3`(lr·epoch 탐색 후 seed 5개 학습)과 `python language_2/aggregate.py`를 차례로 실행합니다. 결과는 `runs/results.md`에 저장되며 기존 `runs/` 결과를 덮어씁니다.

## 예상 결과

`train.py` (1번 명령, 터미널 마지막 출력):

```json
{
  "dev":  {"precision": 84.918, "recall": 81.782, "f1": 83.321, "accuracy": 83.552},
  "test": {"precision": 85.334, "recall": 83.653, "f1": 84.485, "accuracy": 84.566}
}
```

(실제 출력은 소수점 이하 전체 자릿수로 표시됩니다. `metrics.json`에는 `args`, `n`(train 32,343 / dev 4,043 / test 4,043), `train_time_sec`도 저장됩니다.)

`demo.py` (가상 문장 예시):

```text
$ python language_2/demo.py --title "가상의 뉴스 제목: 지역 축제 개최" --text "이런 기사 쓰는 기자는 진짜 멍청한 놈이다" 2>/dev/null
댓글: 이런 기사 쓰는 기자는 진짜 멍청한 놈이다   (제목: 가상의 뉴스 제목: 지역 축제 개최)
[A] 공격적 (OFF)  P(OFF)=0.99
[B] 대상 유형: 개인 (individual)  (0.90)
[span] 공격 표현: '진짜', '멍청한 놈이다'
[span] 대상 표현: '기자'
```

`--json` 출력 구조:

```json
{
  "title": "가상의 뉴스 제목: 지역 축제 개최",
  "comment": "이런 기사 쓰는 기자는 진짜 멍청한 놈이다",
  "offensive": {"label": "OFF", "prob_off": 0.9946},
  "target_type": {"label": "IND", "probs": {"IND": 0.9036, "GRP": 0.0905, "UNT": 0.0032, "OTH": 0.0027}},
  "offensive_span": [[13, 15, "진짜"], [16, 23, "멍청한 놈이다"]],
  "target_span": [[9, 11, "기자"]]
}
```

| 키 | 존재 조건 | 내용 |
|---|---|---|
| `offensive` | 항상 | `label`(OFF/NOT), `prob_off`(0~1, 0.5 이상이면 OFF) |
| `target_type` | OFF일 때 | `label`(UNT/IND/OTH/GRP), `probs` |
| `offensive_span` | OFF일 때 | `[시작, 끝(미포함), 문자열]` 목록 — `comment` 기준 문자 위치 |
| `target_span` | OFF이고 대상 유형이 UNT가 아닐 때 | 위와 같은 형식 |
| `target_group` | 대상 유형이 GRP일 때 | `label`, `top3`(`[그룹, 확률]` 3개) |

NOT으로 판정되면 `title`, `comment`, `offensive`만 출력됩니다.

## References

- Jeong et al., *KOLD: Korean Offensive Language Dataset*, EMNLP 2022. https://github.com/boychaboy/KOLD
- Park et al., *KLUE: Korean Language Understanding Evaluation*, NeurIPS 2021 Datasets and Benchmarks. https://huggingface.co/klue
