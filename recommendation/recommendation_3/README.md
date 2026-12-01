# 공정한 뉴스 추천을 위한 기사 섹션 분류

뉴스 기사를 **정치 / 사회 / 경제** 섹션으로 분류하는 모델입니다.

2026년에는 2025 모델을 2024년 신규 기사에 맞게 다시 학습하면서 기존 성능을 잃지 않도록 Replay 추가 학습을 적용했습니다.

## 결과 요약

| 항목 | 단위 | 적용 전 (2025 모델) | 적용 후 (2026 모델) |
| :--- | :---: | :---: | :---: |
| 예측 성능 (전체 테스트셋) | weighted F1 (%) | 83.17 | **88.49** |
| 예측 성능 (내부 테스트셋) | weighted F1 (%) | 81.11 | **89.39** |
| 예측 성능 (KLUE-TC validation, 공개) | weighted F1 (%) | 85.39 | **87.57** |

- 전체 테스트셋은 2023년 뉴스 데이터 테스트셋 6,388건과 KLUE-TC validation 5,771건(정치·사회·경제)을 합친 12,159건입니다.
- KLUE-TC validation 수치는 배포 모델과 공개 데이터만으로 누구나 재현할 수 있습니다.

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

학습 데이터는 내부 DB의 뉴스 기사이며, 저작권 및 보안 문제로 공개하지 않습니다.
대신 같은 코드를 공개 데이터(KLUE-TC)로도 실행할 수 있습니다.

| 구분 | 내용 | 규모 |
| --- | --- | ---: |
| old | 2023년 뉴스 데이터 | 25,495 |
| new | 2024년 뉴스 데이터 (9~11월), 섹션별 10,000건 샘플링 | 30,000 |
| KLUE | KLUE-TC(ynat) train 중 정치·사회·경제 (보조 학습) | 18,630 |
| test | 2023년 뉴스 데이터 테스트셋 + KLUE-TC validation | 12,159 |

- 입력은 기사 제목과 본문 앞부분이며, 정답은 정치 = 0, 사회 = 1, 경제 = 2 입니다.
- `--data`로 데이터를 고릅니다. `db`는 내부 데이터, `klue`는 KLUE-TC를 기사 연도로 나눈 공개 데이터(2016~2018 old / 2019 new)입니다.

---

## 학습된 모델

```bash
sh download_weights.sh
```

[Google Drive 폴더](https://drive.google.com/drive/folders/1SlGYKgBzRZbT-CaMQZfrnDDZr39P8pjO)의 두 파일이 `./release/` 에 내려받아집니다. 파일을 옮기거나 이름을 바꿀 필요는 없습니다.
  
---

## 방법

```text
2025 모델 ──▶ Replay 추가 학습 ──▶ 2026 모델
              학습 데이터 = old 2 : new 1 + KLUE + hard pool
              입력 = 제목 + 본문 앞 800자
              loss = 사회 클래스 가중 cross entropy
```

2025 모델은 klue/bert-base를 2023년 뉴스 데이터와 KLUE-TC로 학습한 모델입니다.
신규 데이터만으로 다시 학습하면 기존 데이터에서 배운 내용을 잊어(catastrophic forgetting) 기존 테스트셋 성능이 떨어지므로, 기존 데이터를 함께 다시 학습하는 Replay 방식을 사용했습니다.

- **Replay 혼합**: old와 new를 2 : 1로 섞고 KLUE-TC train을 더합니다.
- **Hard pool**: 2025 모델은 맞혔지만 신규 데이터 단독 학습 모델은 틀린 old 샘플을 한 번 더 학습합니다.
- **사회 클래스 가중치**: 가장 많이 헷갈리는 사회 클래스의 loss에 가중치를 줍니다.
- **제목 + 본문 입력**: 제목과 함께 정제한 본문 앞부분을 입력합니다.

전체 학습 설정은 [configs/experiments/replay_2026.json](configs/experiments/replay_2026.json)에 있습니다.

---

## 폴더 구조

```text
.
├── configs/
│   ├── datasets/                  # 데이터 설정 (db.example.json, klue.json)
│   └── experiments/               # 학습 설정 (replay_2026.json, replay_klue.json)
├── data_sources/                  # 데이터 로더 (db / klue / csv)
├── models/                        # Dataset, 모델 로드
├── trainers/                      # 가중 loss Trainer, Replay 데이터 구성
├── utils/                         # 전처리, 지표, seed
├── resources/                     # 전처리 사전
├── tools/                         # 보조 학습 스크립트 (단독 학습, 비교 실험)
├── train.py                       # Replay 추가 학습
├── evaluate.py                    # 테스트셋 평가
├── download_weights.sh            # 학습된 모델 내려받기
├── section_eval.sh                # 학습된 모델 평가
├── section_train_eval.sh          # 학습 + 평가
└── recommendation_3_v1/           # 이전 버전 코드 (2025)
```

---

## 환경 설정

```bash
conda create -n recommendation3 python=3.10
conda activate recommendation3
pip install -r requirements.txt
sh download_weights.sh             # release/base_2025, release/replay_2026
```

`klue` 데이터는 처음 실행할 때 자동으로 내려받습니다.
`db` 데이터(내부 사용자만)는 접속 정보와 테이블명을 설정합니다.

```bash
cp .env.example .env
cp configs/datasets/db.example.json configs/datasets/db.json
```

---

## 실행 방법

### 학습된 모델 평가

```bash
sh section_eval.sh base 0 klue      # 2025 모델, GPU 0, KLUE-TC validation
sh section_eval.sh replay 0 klue    # 2026 모델
sh section_eval.sh replay 0 db      # 2026 모델, 내부 테스트셋 (내부 사용자)
```

### 학습 + 평가

```bash
sh section_train_eval.sh klue 0     # 공개 KLUE 데이터로 Replay 방법 재현
sh section_train_eval.sh db 0       # 내부 데이터로 2026 모델 재현 (내부 사용자)
```

결과는 `output/`에 저장됩니다 (모델: `output/replay_<exp>/best_model/`, 평가: `output/eval/<모델>_<데이터>/`).

---

## 결과

### 적용 전 / 후 비교 (전체 테스트셋 12,159건)

| 모델 | weighted F1 | 내부 테스트셋 | KLUE-TC |
| --- | :---: | :---: | :---: |
| 2025 모델 (적용 전) | 83.17 | 81.11 | 85.39 |
| old + new 단순 결합 학습 (비교) | 80.75 | 78.68 | 83.11 |
| **2026 모델 (Replay 추가 학습)** | **88.49** | **89.39** | **87.57** |

신규 데이터를 단순히 합쳐 학습하면 2025 모델보다 성능이 떨어지지만, Replay 추가 학습은 두 테스트셋 모두에서 성능이 올랐습니다.
