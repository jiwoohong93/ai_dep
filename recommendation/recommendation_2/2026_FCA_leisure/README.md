# FCA 공정 추천: 국민여가활동조사 2022

FCA(Fair Clustering via Alignment)로 사람을 클러스터링하고, 클러스터 안에서 가장 많이 참여한 여가활동 1, 2위를 추천한다. 성별(남/여)에 따른 추천 성공률 차이를 줄이는 것이 목표다.

## 환경

- Python 3.14.5, CPU
- 패키지: `requirements.txt`

```bash
python -m venv iitp_env
iitp_env\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --user --name iitp
```

결과는 라이브러리 버전에 따라 달라질 수 있으므로 위 버전을 그대로 쓴다.

## 데이터

- 출처: 문화체육관광부 「2022 국민여가활동조사」 원시자료
- `data/data_leisure.csv`: 응답자 10,046명 × 참여자가 많은 상위 18개 여가활동의 참여 여부(0/1), 성별(sensitive: 남 0, 여 1)
- 원시자료(`data/2022 국민여가활동조사 원시자료.SAV`)가 있으면 `python make_data_leisure.py`로 다시 만들 수 있다.

## 실행

`iitp` 커널에서 실행한다.

`test_fair.ipynb`: FCA 클러스터링 후 unfair model과 비교표 출력

`fig_cluster_gap.ipynb`: 남녀 격차가 가장 큰 집단의 성별 성공률을 FCA 적용 전후로 비교한 막대그래프. `figures/cluster_gap.png`로 저장

설정: 클러스터 5개, 반복 10회, batch 2048, 시드 42

## 지표

- 추천 성공률: 추천한 두 활동 중 하나라도 실제로 참여했으면 성공
- 남녀 차이: |남 성공률 − 여 성공률|

## 결과

| | 성공률 | 남 | 여 | 남녀 차이 |
|---|---|---|---|---|
| FCA | 0.9556 | 0.9563 | 0.9550 | 0.0013 |
