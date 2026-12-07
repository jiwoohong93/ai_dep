# 공정성 제약 광고 경매의 결제 금액 정제 (Fair Ad Auction Payment Refinement)

공정성 제약(fairness constraint)이 적용된 온라인 광고 경매에서, 공정성을 악화시키지 않으면서 수익 손실을 줄이는 알고리즘입니다.
[Towards Controlling Discrimination in Online Ad Auctions](https://arxiv.org/abs/1901.10450) (Celis et al., ICML 2019)의
gradient 기반 공정 경매 결과를 시작점으로, 광고주(advertiser)별 shift를 실제 경매 결제 금액(payment) 기준으로 다시 최적화하고,
과적합 방지 검증을 통과한 결과만 채택합니다. 진입점은 `reproduce.py` 하나이며, 모든 명령은 이 폴더에서 실행합니다.

## 목차

1. [기대 결과 및 성능목표 대비 달성 수치](#1-기대-결과-및-성능목표-대비-달성-수치)
2. [실행 환경 설정 방법 (필요 패키지 및 버전)](#2-실행-환경-설정-방법-필요-패키지-및-버전)
3. [데이터 다운로드 및 준비 방법](#3-데이터-다운로드-및-준비-방법)
4. [모델 학습 및 평가 실행 방법](#4-모델-학습-및-평가-실행-방법)
5. [방법](#5-방법)
6. [프로젝트 구조](#6-프로젝트-구조)
7. [주의사항](#7-주의사항)

## 1. 기대 결과 및 성능목표 대비 달성 수치

성능 지표는 **Revenue Ratio**(공정성 제약 경매 수익 / 무제약 경매 수익)이며, 가장 강한 공정성 제약인 `ell=0.5`의 평균값을 최종 점수로 사용합니다.
평가는 Yahoo! Webscope A1 기반 3,130개 유효 keyword pair 중 무작위로 뽑은 10% mini 표본(313 pair)에서 수행합니다.

| 항목 | 목표 | 달성 |
|:--|:--:|:--:|
| Revenue Ratio (`ell=0.5`, 공식 seed-42 표본 313 pair) | 0.97 이상 | **0.9807** (0.9806526169) |
| 기존 gradient 방식 대비 | – | 0.9675 → 0.9807 (+0.0132) |
| 새로운 표본 (sample seed 43, evaluator seed 42 / 43) | 0.97 이상 | **0.9797 / 0.9798** |

- 후보 생성 결과: 313 pair 중 281 pair 채택(accepted), 32 pair는 기존 shift 유지(rejected), 오류 0건
- 평가 cohort: 308 pair 성공, 5 pair 실패 (점수는 성공한 308 pair의 평균)
- 별도 held-out seed 5개에서도 281/281 pair가 개선되었습니다.
- seed 43 표본은 공식 seed-42 표본과 313 pair 중 28 pair만 겹칩니다.

공식 seed-42 결과의 공정성 제약별 Revenue Ratio 평균입니다. 결제 금액 정제는 `ell=0.5`에만 적용합니다.

| `ell` | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.45 | 0.5 |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Revenue Ratio | 0.9999 | 1.0000 | 0.9989 | 0.9935 | 0.9826 | 0.9757 | **0.9807** |

각 명령의 기대 출력은 다음과 같습니다.

```text
python reproduce.py quick --score-only   ->  0.9806526169472732
python reproduce.py full ...             ->  final score (ell=0.5): 0.9806526169472732
```

## 2. 실행 환경 설정 방법 (필요 패키지 및 버전)

- 검증 환경: Linux x86_64, CPU만 사용(GPU 불필요). 파일 잠금에 `fcntl`을 쓰므로 Windows에서는 실행되지 않습니다.
- 필요 패키지(`requirements.txt`): **Python 3.9.13, NumPy 1.21.5, SciPy 1.11.4**. 그 외에는 Python 표준 라이브러리만 사용합니다.

```bash
# venv 사용 시
python3.9 -m venv .venv
source .venv/bin/activate
# 또는 conda 사용 시
conda create -n fair_auction python=3.9.13 -y
conda activate fair_auction

python -m pip install --upgrade pip
python -m pip install --no-deps -r requirements.txt
```

- SciPy 1.11.4는 NumPy 1.21.6 이상을 요구한다고 선언하지만, 기록된 실행 환경은 NumPy 1.21.5였으므로 `--no-deps`로 설치합니다.
  import 시 NumPy 버전 경고가 출력되지만 실행에는 영향이 없습니다.
- `reproduce.py`는 실행 전에 Python, NumPy, SciPy 버전을 확인하고, 기록된 환경과 다르면 실행을 거부합니다.
  다른 버전에서 호환성만 시험하려면 `full`, `generate`, `evaluate`, `explore`에 `--allow-environment-mismatch`를 추가합니다.
  이 경우 공식 재현이 아닌 탐색적 실행으로 해석해야 합니다.
- 기록된 실행 환경의 상세 정보(NumPy/SciPy 빌드 등)는 `reference/environment.json`에 있습니다.

## 3. 데이터 다운로드 및 준비 방법

데이터 없이 실행할 수 있는 명령: `quick`(저장된 최고 기록으로 점수 재계산)과 reference 기반 테스트.
그 외의 명령에는 아래의 전처리된 데이터가 필요합니다.

### 3.1 원본 데이터
- [Yahoo! Webscope](https://webscope.sandbox.yahoo.com/catalog.php?datatype=a) A1 데이터셋(`ydata-ysm-advertiser-bids-v1_0.txt`)을 사용합니다.
- Webscope 데이터는 학술 목적으로 신청해 받아야 하며, 이용 약관상 재배포할 수 없어 이 저장소에는 포함하지 않습니다.

### 3.2 전처리
원본 데이터를 [Fair-Online-Advertising](https://github.com/AnayMehrotra/Fair-Online-Advertising) 저장소의 파이프라인으로 전처리합니다.

```bash
git clone https://github.com/AnayMehrotra/Fair-Online-Advertising.git
cd Fair-Online-Advertising
# Webscope_A1/ydata-ysm-advertiser-bids-v1_0.txt 배치 후, run.sh의 Python 경로와 코어 수를 환경에 맞게 수정
bash run.sh
```

- 데이터 정제, 입찰가 분포 추정, coverage 배열 계산, implicit fairness pair 선정, gradient 기반 기준 결과 계산을 차례로 수행합니다.
- 13개 CPU 코어에서 약 3일이 걸리고, 결과 `data/` 폴더는 약 68 GB입니다.

### 3.3 데이터 배치
기본 경로는 이 폴더의 상위 폴더입니다. 다른 위치라면 모든 데이터 사용 명령에 `--data-root`(절대경로)를, `explore`에는 `--cohort-source`도 지정합니다.

```text
상위 폴더/
  data/
    keys-K1-K2/experiment_gradient_algorithm_Result      # pair별 기준 결과 (pickle)
    keys-K-advID/cdf_array_virtual_valuation             # 광고주별 coverage 배열
    keys-K-advID/pdf_array_virtual_valuation
  implicit_fairness                                      # 3,130개 후보 pair 정의
  2026_fair_auction/                                     # 이 폴더
```

- 공식 seed-42 재현에는 기준 결과 pickle 313개와 이들이 참조하는 coverage 배열 1,518개, 총 1,831개 파일(6,707,269,513 bytes)이 필요합니다.
  파일별 크기와 SHA-256은 `reference/original_generation_config.json`에 기록되어 있으며, `verify-inputs`로 확인합니다.
- 신뢰된 `implicit_fairness` 파일의 SHA-256: `7d36d6e5e53430ddc76d54adfc7c02f0508cec140c85ec889da15558d754594f`
- 전처리에는 고정되지 않은 난수(입찰가 분포 추정)가 포함되어 있어, 새로 전처리한 데이터는 위 해시와 일치하지 않습니다.
  이 경우 공식 재현(`full`)은 입력 검증에서 중단되며, 실행 시점의 데이터를 기준으로 하는 `explore`로 실험할 수 있습니다.
- `explore`에는 새 표본이 선택한 pair의 기준 결과와 coverage가 모두 들어 있는 전체 전처리 `data/`가 필요합니다.

## 4. 모델 학습 및 평가 실행 방법

이 알고리즘은 신경망을 학습하지 않습니다. **학습**은 pair별로 광고주 shift를 결제 금액 기준으로 최적화해 후보를 만드는 단계(`generate`)이고,
**평가**는 7개 공정성 제약에서 경매를 시뮬레이션해 Revenue Ratio를 계산하는 단계(`evaluate`, `score`)입니다.

| 목적 | 명령 |
|:--|:--|
| 저장된 최고 기록의 점수 재계산 (데이터 불필요) | `python reproduce.py quick` (점수만: `--score-only`) |
| 공식 seed-42 입력의 해시 검사 | `python reproduce.py verify-inputs` |
| 공식 seed-42 결과를 처음부터 끝까지 재현 (학습 + 평가) | `python reproduce.py full` |
| 새로운 mini 표본으로 전체 실험 | `python reproduce.py explore --sample-seed N` |
| 학습과 평가를 따로 실행 | `generate`, `evaluate`, `score` |
| 전체 옵션 확인 | `python reproduce.py COMMAND --help` |

### 4.1 공식 결과 전체 재현 (학습 + 평가)

```bash
python reproduce.py full \
  --data-root ../data \
  --work-root work/official-seed42 \
  --workers 2
```

다음을 차례로 수행하며, 대략 35~45분이 걸립니다.

1. 고정된 313개 기준 결과와 coverage 입력 검증
2. 3개 train seed와 3개 validation seed로 `ell=0.5` 후보 생성 (학습)
3. 281 accepted / 32 rejected / 0 error 결과 검증
4. 공식 seed-42 호출 순서로 7개 공정성 제약 평가 (평가)
5. 실패 cohort, Revenue Ratio 해시와 최종 점수 검증

결과는 `work/official-seed42/candidates/`(후보)와 `work/official-seed42/evaluation/`(`revenue_ratio_mini`, `revenue_ratio_summary_mini.json`)에 저장됩니다.
중단된 실행은 같은 명령에 `--resume`을 추가해 재개하고, `error` 상태인 pair까지 다시 실행하려면 `--resume --retry-errors`를 함께 씁니다.

### 4.2 학습과 평가를 따로 실행

```bash
python reproduce.py generate --data-root ../data --candidate-root work/manual/candidates --workers 2
python reproduce.py evaluate --data-root ../data --candidate-root work/manual/candidates --output-root work/manual/evaluation
python reproduce.py score --evaluation-root work/manual/evaluation
```

- 후보 생성 재개는 `generate --resume`을 사용합니다. `evaluate`는 출력이 이미 있으면 덮어쓰지 않습니다.
- 실행 경로만 빠르게 확인하려면 `generate`와 `evaluate`에 같은 `--limit 5`를 지정합니다(313-pair 공식 점수가 아님).

### 4.3 새로운 표본으로 실험 (일반화 확인)

```bash
python reproduce.py explore \
  --sample-seed 44 --evaluator-seed 42 --sample-fraction 0.1 \
  --data-root ../data --cohort-source ../implicit_fairness \
  --work-root work/explore-s44 --workers 2
```

- sample seed는 pair 표본을, evaluator seed는 경매 시뮬레이션 draw를 결정합니다. 최적화 설정은 고정되어 있으며 두 seed와 분리됩니다.
- 같은 후보를 다른 evaluator seed로 평가하려면 `--sample-seed`와 `--work-root`를 유지하고 `--evaluator-seed`만 바꾼 뒤 `--resume`을 추가합니다.
- 새 sample seed나 sample fraction에는 별도의 작업 경로를 사용합니다.

### 4.4 검증과 테스트

```bash
sha256sum --check MANIFEST.sha256          # 배포된 소스와 reference 파일 21개 검사
python -m unittest -v test_reproduction.py   # 데이터가 없으면 데이터 필요 테스트는 skip
```

데이터가 다른 위치라면 `BEST_MINI_DATA_ROOT`, `BEST_MINI_COHORT_SOURCE` 환경변수에 절대경로를 지정합니다.

## 5. 방법

1. **실제 평가 지표와 목적함수 정렬**: 기존 최적화의 analytic virtual-surplus 대신 실제 경매 결제 금액을 직접 최대화합니다.
   seed별 10,000개 auction draw를 캐시해 같은 draw에서 기존 shift와 후보 shift를 비교합니다. 가장 큰 성능 향상 요인입니다.
2. **Multi-seed COBYLA 정제**: 기존 gradient 방식 shift를 시작점이자 실패 시 대체값(fallback)으로 사용하고,
   현재 `ell=0.5` shift와 이전 `ell=0.45` shift를 공통 시작점으로 씁니다. 3개 고정 train seed의 평균 결제 금액을 COBYLA로 최적화하며,
   마지막 점이 아니라 탐색 중 발견한 결제 금액이 가장 높은 공정성 만족 지점을 보존합니다. 마지막 광고주의 shift는 0으로 고정합니다.
3. **과적합 방지 검증(validation gate)**: 다음을 모두 만족하는 후보만 채택하고, 하나라도 실패하면 기존 shift로 되돌립니다.
   train 결제 금액 개선, 겹치지 않는 3개 validation seed의 평균 결제 금액 개선, validation seed 3개 중 2개 이상에서 기존보다 우수,
   결제 금액 계산 실패 없음, 최대 공정성 위반(normalized selection share 기준)이 기존보다 악화되지 않음(허용 오차 1e-6, shift 범위 ±30).
- 특정 pair 선별이나 수익 손실 순위를 사용하지 않았고, 평가용 evaluator seed 42의 결과를 최적화에 사용하지 않았습니다.
- 보조적으로 기존 gradient 최적화의 coverage loss gradient를 완전한 2 Jᵀ(q - target)로 수정했습니다(점수 변화 없음, 안정성 개선).

## 6. 프로젝트 구조

```text
reproduce.py             전체 CLI 진입점
payment_refinement.py    multi-seed 결제 금액 최적화
generate_candidates.py   후보 생성과 acceptance gate
evaluate.py              경매 평가 (원 저장소 evaluator의 호출 순서를 옮긴 replica)
explore.py               새 표본 추출, 후보 생성, 평가 orchestration
metric.py                Revenue Ratio 최종 집계
repro_data.py            입력 및 reference 검증
advertiser.py            기준 결과 pickle 호환용 광고주 클래스
coverage.py              coverage 배열 계산
test_reproduction.py     테스트
reference/               고정 설정과 검증된 결과 (해시, 기대값)
requirements.txt
MANIFEST.sha256
```

## 7. 주의사항

- Pickle은 코드를 실행할 수 있는 형식입니다. 출처를 신뢰하고 해시가 맞는 기준 결과만 사용하세요.
- `--skip-input-verification`은 단계별 `generate`, `evaluate`의 탐색적 실행에만 사용하세요. 공식 결과로 간주할 수 없습니다.
- 하나의 작업 경로(`--work-root`)를 여러 프로세스가 동시에 사용하지 마세요.
- `coverage.py`가 제3자 `coverage` 패키지와 이름이 겹치므로, 이 폴더에서 `python reproduce.py ...`로 실행하는 방식만 지원합니다.
- Yahoo 원본 데이터에서 기준 결과를 만드는 전처리는 이 폴더에 포함되어 있지 않습니다(3.2절 참고).
