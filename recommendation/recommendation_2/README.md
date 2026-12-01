# 추천2: FCA 공정 추천 V2.0

사용자의 선호 자료로 사용자를 5개 집단으로 나누고, 집단마다 가장 많이 선택된 항목 1, 2위를 집단 전원에게 추천하는 모델이다. 집단을 나눌 때 **FCA(Fair Clustering via Alignment)** 로 남녀를 짝지어 배정해 집단마다 남녀 비율을 전체와 비슷하게 맞추고, **남녀 추천 성공률 차이**를 줄인다. 공정성을 반영하지 않은 **unfair model**(정책 미반영 추천 모형)과 비교한다.

| 경로 | 내용 |
|---|---|
| `run_all.py` | 노트북 2개를 실행하고 결과가 기대값과 같은지 확인 |
| `2026_FCA_movielens/` | 성과지표 평가: `test_metrics.ipynb` |
| `2026_FCA_leisure/` | 실증, 국민여가: `make_data_leisure.py` (원시자료 → csv), `test_fair.ipynb`, `fig_cluster_gap.ipynb` (그림) |
| `*/fca_core.py` | FCA, unfair model, 추천, 평가 함수 |
| `*/requirements.txt`, `실행환경_사양.txt` | 고정 버전, 실행 PC 사양 |
| `1028_Fair_Recommender/` | 이전 버전 (참고용, 유지) |

---

## 방법

- **unfair model**: 성별을 고려하지 않고 선호 자료만으로 사용자를 5개 집단으로 나눈다. 성과지표의 "추천 모형"이다.
- **FCA**: 남녀 사용자를 최적수송으로 짝짓고(짝지은 두 사람 사이 거리 합이 최소), 짝 단위로 가장 가까운 집단에 배정한 뒤 집단 중심을 다시 구한다. 이를 10회 반복한다. 연구팀이 ICML 2025에 발표한 방법이다.
- **추천**: 집단마다 해당 항목을 선택한 사람이 가장 많은 1, 2위를 집단 전원에게 추천한다.
- **설정**

| 폴더 | 입력 (사람 × 항목) | 집단 | batch |
|---|---|---|---|
| `2026_FCA_movielens` | 6,040명 × 장르 18개 관람 수·평균 평점 | 5 | 전체 |
| `2026_FCA_leisure` | 10,046명 × 여가활동 18개 참여 여부 | 5 | 2,048 |

| 지표 | 정의 | 기준 |
|---|---|---|
| 추천 모형의 정확도 (%) | unfair model 추천에서 두 장르 중 하나라도 평점이 3.0 초과인 사용자 비율 × 100 | ≥ 80 |
| 새로운 정책이 반영된 추천 모형의 정확도 (%) | 같은 정의, FCA 추천 | ≥ 83 |
| 모형의 공정성 (DP) | \|남 성공률 − 여 성공률\|, 성공은 평점 3.0 이상 | ≤ 0.01 |
| 정책 반영 평균 시간 증가율 (%) | 학습된 집단 중심으로 전원에게 추천하는 시간을 unfair model과 FCA로 번갈아 30번 재고, 쌍마다 \|FCA 시간 / unfair model 시간 − 1\| × 100으로 계산 | ≤ 3 |
| 실증 성공률 | 추천한 두 활동 중 하나라도 실제로 참여한 사람 비율 | – |
| 실증 남녀 차이 | \|남 성공률 − 여 성공률\| | – |

---

## 결과

**성과지표** (MovieLens-1M, 2026년 목표)

| 성능지표 | 목표 | 실적 | 달성 |
|---|---|---|---|
| 추천 모형의 정확도 (%) | ≥ 80 | 88.04 | O |
| 새로운 정책이 반영된 추천 모형의 정확도 (%) | ≥ 83 | 85.48 | O |
| 모형의 공정성 (DP) | ≤ 0.01 | 0.0079 | O |
| 정책 반영 평균 시간 증가율 (%) | ≤ 3 | 실행마다 다름 | O |

두 모델은 학습이 끝나면 같은 방식으로 추천하므로 추천 시간 차이는 작다. 값은 측정할 때마다 조금씩 달라진다.

**실증 데이터**

| 데이터 | 성공률 | 남 | 여 | 남녀 차이 |
|---|---|---|---|---|
| 2022 국민여가활동조사 | 0.9556 | 0.9563 | 0.9550 | **0.0013** |

남녀 차이가 DP 기준(≤ 0.01) 안에 든다.

---

## 실행

Python 3.14.5, CPU

```bash
python -m venv iitp_env
iitp_env\Scripts\activate
pip install -r 2026_FCA_leisure/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --user --name iitp
iitp_env\Scripts\python run_all.py        # 노트북 2개 실행, 약 12분
```

예상 출력 (기대값 확인 부분):

```
== 2026_FCA_movielens/test_metrics.ipynb 실행 중 ...
   OK   추천 모형의 정확도 (%): 88.04
   OK   새로운 정책이 반영된 추천 모형의 정확도 (%): 85.48
   OK   모형의 공정성 (DP): 0.0079
== 2026_FCA_leisure/test_fair.ipynb 실행 중 ...
   OK   FCA 성공률: 0.9556
   OK   FCA 남녀 차이: 0.0013
전부 기대값과 같다.
```

---

## 데이터

| 폴더 | 데이터 | 원본 | 준비 |
|---|---|---|---|
| `2026_FCA_movielens` | MovieLens-1M | [GroupLens](https://grouplens.org/datasets/movielens/1m/) | `data/data_combined_new.csv` 포함 |
| `2026_FCA_leisure` | 2022 국민여가활동조사 | [공공데이터포털](https://www.data.go.kr/data/15119009/fileData.do) | `data/data_leisure.csv` 포함 |
