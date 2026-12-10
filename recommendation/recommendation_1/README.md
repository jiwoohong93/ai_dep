# Recommendation 1 — DEE-MC

**Equal-Experience Regularization for Matrix Completion Recommendation**

MovieLens 1M의 사용자–영화 평점 행렬에서 관측하지 않은 평점을 예측하고,
사용자 성별과 영화 장르 그룹의 조합별 선호 예측 편중을 DEE 정규화로 완화하는 추천 모델입니다.
AI-DEP의 기존 `AI_DEP_minimal` 성능 평가 모델과 MAF 연동 코드를 실행·재현할 수 있도록 정리했습니다.

**담당:** KAIST 윤철희 교수님 연구실 · 송제리 (sjerry0316@kaist.ac.kr)

**최종 업데이트:** 2026-12-10 · 통합 저장소 `recommendation/recommendation_1`

기존 MovieLens 1M 추천 모델의 PyTorch 개선 버전입니다. 아래의 고정 체크포인트로
성능을 재현하며, 이전 TensorFlow 구현은 이 폴더의 Git 이력에서 확인할 수 있습니다.

GLocal-K 모델 두 개의 SWA 체크포인트와 MF 예측을 다음과 같이 결합합니다.

```text
prediction = 0.85 × mean(GLocal-K_1, GLocal-K_2) + 0.15 × MF
```

평가 시 최종 예측을 1–5점으로 제한합니다. 사용자는 기존 MovieLens 사용자 6,040명으로
고정되어 있으며, 입력 행렬과 사용자·영화 ID 순서도 고정되어 있습니다.
모델 구조, 학습 손실과 공정성 정의는 [알고리즘 설명](docs/ALGORITHM.md)에 정리했습니다.

## 1. 설치

Python **3.10–3.12**를 사용합니다. 저장소를 받은 뒤 **이 모델 폴더**에서 설치·실행합니다.

```bash
git clone https://github.com/jiwoohong93/ai_dep.git
cd ai_dep/recommendation/recommendation_1
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

주요 패키지: PyTorch 2.5.1, NumPy 1.26.3, pandas 2.2.3, SciPy 1.14.1,
scikit-learn 1.5.2, AIF360 0.6.1.
CUDA 실행에는 PyTorch와 호환되는 NVIDIA GPU 및 드라이버가 필요합니다.

## 2. 데이터와 학습된 모델 준비

```bash
python scripts/download_data.py
python scripts/download_weights.py
python scripts/verify_setup.py
```

- **데이터:** [GroupLens 공식 MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)에서 다운로드합니다.
  원본 평점·사용자·영화 데이터는 Git에 포함하지 않습니다.
- **모델:** [v1.0.0 Releases](https://github.com/thdwpfl/dee-mc/releases/tag/v1.0.0)의
  `model_001.pt`, `model_002.pt`, `mf_model.pt`를 내려받습니다. 합계 약 74.3 MB입니다.
- 각 파일의 **SHA-256**을 확인하고 원래 경로에 배치합니다. 기존 파일이 예상 내용과 다르면
  덮어쓰지 않고 중단합니다. 고정 분할 파일은 저장소에 포함되어 있습니다.

별도로 받은 파일을 사용하는 경우:

```bash
python scripts/download_data.py --archive /path/to/ml-1m.zip
python scripts/download_weights.py --from-directory /path/to/checkpoints
```

체크포인트 폴더에는 위 세 `.pt` 파일이 있어야 합니다. 데이터 이용 조건과 필드는
[데이터 설명](docs/DATA.md), 가중치 크기와 해시는 [weights.json](weights.json)을 참고합니다.

## 3. 평가 실행

```bash
python scripts/run_maf.py --device auto --output reports/run_001
```

CUDA 장치를 지정하려면:

```bash
python scripts/run_maf.py --device cuda:0 --output reports/run_cuda_001
```

출력 폴더는 매 실행마다 새로운 이름을 사용합니다. 명령은 저장된 가중치로 추론하고 평가하며,
학습을 다시 실행하지 않습니다. `auto`는 CUDA가 있으면 사용하고, 그렇지 않으면 일반 연산 장치를 사용합니다.
실행 장치, 패키지 버전, 구성과 해시 검증 결과는 실행 보고서에 기록됩니다.

생성 파일:

- `report.json`: RMSE·DEE, MAF 공통 지표, 집단별 통계, 실행 환경과 검증 결과.
- `metrics.csv`: MF 참조 모델과 DEE-MC의 지표 비교.

평가 함수는 두 모델에 대해 각각 MAF 공통 지표 18개를 반환합니다.
단독 Python 사용법과 기존 MAF에 연결하는 방법은 [MAF 연동 설명](docs/MAF_INTEGRATION.md)에 있습니다.

## 4. 기대 결과와 성능목표

2026년 12월 2일 배포본을 다시 실행해 아래 결과가 기존 평가 기록과 동일함을 확인했습니다.

| 평가 항목 | 결과 | 목표 | 확인 결과 |
| --- | ---: | ---: | --- |
| Test RMSE | 0.8195715547 | < 0.82 | 충족 |
| DEE | 0.0341674163 | < 0.05 | 충족 |

전체 1,000,209개 평점 중 학습 900,189개, 평가 100,020개를 사용합니다.
평가 대상은 사용자 6,040명과 평점이 있는 영화 3,706개이며, 학습 입력에 평가 평점을 넣지 않습니다.
분할 seed는 1234, 평가 비율은 0.1입니다. 실행 시 저장된 분할을 복원하고 데이터·행렬 해시를 검증합니다.
환경에 따라 수치의 마지막 자릿수에는 차이가 날 수 있습니다.

DEE는 예측 평점이 **3 이상**인 비율을 성별 × 장르 그룹 네 조합에서 계산합니다.
전체 기준 비율과 각 조합의 차이를 합산하며, 원래 구현과 동일하게 모든 사용자와
민감 장르 그룹 영화의 조합을 사용합니다. RMSE는 관측된 평가 평점에서 계산합니다.
MAF 공통 분류 지표 역시 관측된 평가 기록만 사용하므로 DEE와 평가 모집단이 다릅니다.

`metrics_orig`는 **MF 단독 참조 모델**, `metrics_transf`는 **DEE-MC 전체 모델**입니다.
서로 구조가 다른 비교이므로 이를 DEE 적용 전후의 동일 구조 비교나
‘정책 반영에 따른 성능 저하율’ 산출에 사용하지 않습니다. 그 비교에는 아래의
동일 구조 `λ_dee=0` 체크포인트를 사용합니다.

### 동일 구조의 공정성 적용 전후 비교

```bash
python scripts/download_baseline.py
python scripts/compare_checkpoints.py --device auto --output reports/comparison_001.json
```

`download_baseline.py`는 [외부 공개 모델](https://github.com/thdwpfl/dee-mc/releases/tag/maf-checkpoints-20261202)의
[DEE-MC-baseline-lambda0.zip](https://github.com/thdwpfl/dee-mc/releases/download/maf-checkpoints-20261202/DEE-MC-baseline-lambda0.zip)을
다운로드하고 ZIP 및 개별 파일의 SHA-256을 검사합니다. 파일은 `checkpoints/`에 설치되며
원본 공정성 모델을 덮어쓰지 않습니다. 이미 받은 ZIP은 `--archive /path/to/DEE-MC-baseline-lambda0.zip`으로 지정합니다.
공정성 모델의 ZIP도 [DEE-MC-fair-lambda0.5.zip](https://github.com/thdwpfl/dee-mc/releases/download/maf-checkpoints-20261202/DEE-MC-fair-lambda0.5.zip)에서
받을 수 있습니다. 위 기본 설치 명령은 동일한 공정성 가중치 세 개를 개별 파일로 받습니다.

| 모델 | Test RMSE | DEE |
| --- | ---: | ---: |
| DEE 미적용 (`λ_dee=0`) | 0.8194907904 | 0.1201394232 |
| DEE 적용 (`λ_dee=0.5`) | 0.8195715547 | 0.0341674163 |

예측 오차 증가율을 `100 × (적용 모델 RMSE / 미적용 모델 RMSE − 1)`로 계산하면
약 **0.00986%**로 3% 이내이며, DEE는 약 **71.56%** 감소합니다. 이 수치는 위 산식으로
산출한 재현 결과이고, 공인시험의 최종 판정은 시험 규격에 따릅니다.

비교는 동일한 데이터 분할, 구조, 초기화 seed `[0, 1]`, SWA 설정 및 공통 MF 가중치를 사용합니다.
미적용 모델은 12월 2일 추가 학습한 모델이므로 기존 공정성 모델과 학습 시점·환경은 다릅니다.
원본 손실은 `(1 − λ_dee) × 기본 손실 + λ_dee × 공정성 손실`이므로 λ 변경은 기본 손실의
계수도 바꿉니다. 비교 보고서에는 이 조건과 가중치 해시를 기록합니다.
MAF의 `metrics_orig`와 이 `λ_dee=0` 모델은 서로 다른 비교 기준입니다.

## 5. 학습

원본 학습 코드는 `original/AI_DEP_minimal/GLocal_K_torch.py`입니다.
DEE 가중치 0.5, SWA 모델 2개, MF 혼합 비중 0.15 등 기존 설정을 사용한 전체 학습 명령은
[학습 방법](docs/TRAINING.md)에 있습니다. 새로운 학습 결과는 별도 폴더에 저장합니다.
공개 체크포인트 평가 재현에는 재학습이 필요하지 않습니다.

## 6. 구성과 검증

```text
configs/                  평가 설정과 목표
src/dee_mc/               모델 실행, 지표 계산, 무결성 검증
src/MAF/                  MAF 진입점
original/AI_DEP_minimal/  보존된 학습·추론 코드, 고정 분할과 모델 설정
scripts/                  데이터·가중치 다운로드 및 평가 명령
docs/                     알고리즘, 데이터, 학습, MAF 연동 설명
reports/                  기존 평가 기록과 배포 검증 기록
tests/                    지표·입출력·다운로드 검증
weights.json              공정성 모델 파일과 SHA-256
baseline_weights.json     DEE 미적용 모델 ZIP과 개별 파일 SHA-256
SOURCE_PROVENANCE.json    보존한 파일의 출처·해시와 배포 변경 사항
```

```bash
python -m unittest discover -s tests -v
```

GLocal-K 핵심 학습 코드와 모델 가중치, 평가 분할 및 지표 정의는 기존 MAF 제출본과 동일합니다.
MF 가중치는 기존 MF 학습 함수로 재생성해 저장했던 파일을 그대로 사용합니다.
상세 이력은 [검증 기록](docs/VALIDATION.md)과 `mf_export_report.json`에 있습니다.

## 참고 자료

- GLocal-K: [논문](https://arxiv.org/abs/2108.12184), [원본 저장소](https://github.com/usydnlp/Glocal_K).
- Equal Experience in Recommender Systems: [논문](https://arxiv.org/abs/2210.05936).
- MovieLens: [데이터](https://grouplens.org/datasets/movielens/1m/), [데이터셋 논문](https://doi.org/10.1145/2827872).
- [MAF2025](https://github.com/konanaif/MAF2025).

DEE-MC는 이 구현을 식별하는 명칭입니다. 기반 아키텍처나 DEE 정의의 신규 발명을 주장하지 않습니다.
출처와 이용 조건은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고합니다.
