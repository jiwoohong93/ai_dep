# SLIDE V2.0: Fair Credit Scoring

SLIDE V2.0은 German Credit Dataset을 이용해 신용평가 분류 모델을 학습하고, 성별에 따른 예측 차이를 줄이기 위해 SLIDE 기반 공정성 손실을 적용하는 모델입니다.

본 저장소는 Unfair 모델과 Fair 모델을 동일한 데이터 분할에서 각각 학습하고, 테스트 데이터에서 정확도(Accuracy)와 Equal Opportunity Difference(EOP)를 평가합니다. 모델 가중치는 별도로 제공하지 않으며, 실행할 때마다 모델을 초기화하고 학습합니다.

## 1. 성능 목표 및 실험 결과

### 1.1 성능 목표

| 평가 항목 | 성능 목표 | 설명 |
|---|---:|---|
| Unfair 모델 Accuracy | 0.90 이상 | 공정성 손실을 적용하지 않은 모델의 정확도 |
| Fair 모델 Accuracy | 0.88 이상 | SLIDE 공정성 손실을 적용한 모델의 정확도 |
| 학습 시간 증가율 | 3% 이하 | Unfair 모델 대비 Fair 모델의 추가 계산 시간 |

### 1.2 실험 결과

| 평가 항목 | 목표 | 실험 결과 | 달성 여부 |
|---|---:|---:|---|
| Unfair Accuracy | ≥ 0.90 | 0.9000 | 달성 |
| Fair Accuracy | ≥ 0.88 | 0.8900 | 달성 |
| Fair EOP | 별도 목표 없음 | 0.0124 | 참고값 |
| 학습 시간 증가율 | ≤ 3% | 1.34% | 출력 기준 달성 (컴퓨터 환경에 따라 다름) |


## 2. 데이터

### 2.1 데이터셋

- 데이터셋: German Credit Dataset
- 데이터 출처 및 전처리 기준: AIF360의 German Credit Dataset
- 데이터 분할: 원본 데이터를 Train / Validation / Test로 8:1:1 비율로 분할
- 저장 위치: `split_data/`

데이터 분할 파일은 저장소에 포함합니다. 별도의 데이터 다운로드나 분할 작업 없이 아래 파일을 그대로 사용합니다.

```text
split_data/
├── German_train.csv
├── German_valid.csv
└── German_test.csv
```

### 2.2 데이터 형식

각 CSV 파일은 다음 열을 포함합니다.

| 열 | 설명 |
|---|---|
| `labels` | 신용평가 정답. `1`은 신용이 좋은 고객을 의미 |
| `sensitive` | 성별을 나타내는 민감속성 변수. 두 성별 그룹을 `0`, `1`로 인코딩 |
| 나머지 열 | 분류 모델의 입력 특성(feature) |

`labels`와 `sensitive` 열은 입력 특성에서 제외합니다. 나머지 열을 모델의 입력으로 사용합니다.


## 3. 알고리즘

### 3.1 분류 모델

입력 특성을 받는 MLP를 사용합니다. 은닉층의 차원은 128, 128, 64이며, 각 은닉층에는 ReLU, Batch Normalization, Dropout을 적용합니다. 출력층은 두 개의 클래스에 대한 logit을 출력합니다.

```text
Input
  -> Linear(input_dim, 128)
  -> ReLU -> BatchNorm -> Dropout(0.2)
  -> Linear(128, 128)
  -> ReLU -> BatchNorm -> Dropout(0.2)
  -> Linear(128, 64)
  -> ReLU -> BatchNorm -> Dropout(0.2)
  -> Linear(64, 2)
```

입력 특성은 Train 데이터에 맞춰 `StandardScaler`를 학습한 후 Train, Validation, Test 데이터에 동일하게 적용합니다.

### 3.2 SLIDE 공정성 손실

분류 손실은 Cross Entropy를 사용합니다. Fair 모델은 여기에 SLIDE 기반 공정성 손실을 추가합니다.

양성 클래스(`labels = 1`)에 속하는 데이터 중 성별 그룹별 예측 확률을 이용합니다. 모델이 출력한 양성 클래스 확률을 `p`라고 할 때, 코드에서 사용하는 SLIDE 함수는 다음과 같습니다.

\[
 v_{\gamma,\tau}(p)
 = \frac{\operatorname{ReLU}(p-\gamma)-\operatorname{ReLU}(p-\gamma-\tau)}{\tau},
 \qquad \gamma=0.7,\quad \tau=0.1.
\]

성별 그룹을 `s = 0`, `s = 1`로 나타내면 공정성 손실은 다음과 같습니다.

\[
 L_{\mathrm{fair}}
 = \left|
 \frac{1}{n_0^+}\sum_{i:S_i=0,\,Y_i=1}v_{\gamma,\tau}(p_i)
 -
 \frac{1}{n_1^+}\sum_{i:S_i=1,\,Y_i=1}v_{\gamma,\tau}(p_i)
 \right|.
\]

최종 학습 손실은 다음과 같습니다.

\[
 L = L_{\mathrm{CE}} + \lambda L_{\mathrm{fair}},
 \qquad \lambda=0.4.
\]

- Unfair 모델: `lambda = 0`으로 설정하여 Cross Entropy만 사용
- Fair 모델: `lambda = 0.4`로 설정하여 SLIDE 공정성 손실을 추가

### 3.3 학습 및 모델 선택

1. 모델을 무작위로 초기화합니다.
2. Gaussian 입력과 무작위 이진 정답을 이용해 100 epoch 사전학습합니다. 사전학습에는 Cross Entropy만 사용합니다.
3. 실제 German Credit 학습 데이터로 최대 50 epoch 학습합니다.
4. Validation 데이터에서 Unfair 모델은 Accuracy가 가장 높은 epoch의 모델을 선택합니다.
5. Fair 모델은 `Accuracy - EOP`가 가장 높은 epoch의 모델을 선택합니다.
6. 선택된 모델을 Test 데이터에 적용하여 성능을 계산합니다.

### 3.4 평가 지표

- Accuracy: 예측 클래스와 실제 정답이 일치하는 비율
- EOP: 실제 정답이 `labels = 1`인 표본에서 성별 그룹별 양성 클래스 예측 확률 평균의 절댓값 차이

현재 구현의 EOP는 threshold를 적용한 이진 예측의 TPR 차이가 아니라, 양성 정답 표본에 대한 양성 클래스 예측 확률 평균의 차이로 계산합니다.

## 4. 저장소 구조

```text
SLIDE/
├── README.md
├── main.py
├── trainer.py
└── split_data/
    ├── German_train.csv
    ├── German_valid.csv
    └── German_test.csv
```

| 파일/폴더 | 설명 |
|---|---|
| `main.py` | 실행 인자 설정 및 실험 실행 |
| `trainer.py` | 데이터 전처리, MLP 구성, SLIDE 손실, 학습 및 평가 |
| `split_data/` | German Credit Train / Validation / Test 데이터 |
| `README.md` | 설치 및 실행 안내 |

## 5. 실행 환경

### 5.1 저장소 내려받기

```bash
git clone https://github.com/jiwoohong93/ai_dep.git
cd ai_dep/financial_credit/financial_credit_4/SLIDE
```

저장소를 내려받으면 `split_data/` 폴더의 German Credit 데이터 분할 파일도 함께 사용할 수 있습니다.

### 5.2 Conda 환경 생성 및 패키지 설치

```bash
conda create -n slide python=3.9.25 -y
conda activate slide

python -m pip install --upgrade pip

# PyTorch 2.1.0 with CUDA 11.8
python -m pip install torch==2.1.0+cu118 --index-url https://download.pytorch.org/whl/cu118

# Other dependencies
python -m pip install \
    numpy==1.26.4 \
    pandas==2.1.4 \
    scikit-learn==1.6.1 \
    aif360==0.3.0
```

`trainer.py`에서 AIF360의 `GermanDataset` 모듈을 import하므로 AIF360 패키지도 설치해야 합니다. 


## 6. 실행 방법

### 6.1 데이터 확인

저장소 최상위 폴더에서 다음 파일이 존재하는지 확인합니다.

```bash
ls split_data/
```

다음 세 파일이 있어야 합니다.

```text
German_train.csv
German_valid.csv
German_test.csv
```

### 6.2 모델 학습 및 평가

저장소 최상위 폴더에서 다음 명령어를 실행합니다.

```bash
python main.py --seed 2025 --gpu 0
```

기본 설정은 다음과 같습니다.

| 인자 | 기본값 | 설명 |
|---|---:|---|
| `--dataset` | `German` | 데이터셋 이름 인자. 현재 실행 코드는 German CSV 파일을 사용 |
| `--seed` | `2025` | 난수 시드 |
| `--epochs` | `50` | 실제 데이터 학습 epoch 수 |
| `--batch_size` | `800` | 배치 크기 |
| `--lr` | `0.001` | Adam 학습률 |
| `--reg` | `0.4` | Fair 모델의 공정성 손실 계수 \(\lambda\) |
| `--gpu` | `0` | 사용할 CUDA GPU 번호 |

예를 들어 학습 설정을 직접 지정하려면 다음과 같이 실행합니다.

```bash
python main.py \
    --seed 2025 \
    --epochs 50 \
    --batch_size 800 \
    --lr 0.001 \
    --reg 0.4 \
    --gpu 0
```

실행 스크립트는 Unfair 모델과 Fair 모델을 각각 학습하고, Test 데이터의 Accuracy 및 Fair 모델의 EOP를 출력합니다. 이어서 시간 측정용 Fair 학습을 추가로 실행합니다.

## 7. 기대 출력

기준 실행 결과는 다음과 같습니다. 하드웨어 및 소프트웨어 환경에 따라 결과에 차이가 있을 수 있습니다.

```text
[Info] model learning...
Unfair ->
        ACC = 0.9000
Fair ->
        ACC = 0.8900
        EOP = 0.0124
--------------------------------
[Info] Check mean learning time for unfair and fair models
Unfair median time: 4.08 seconds
Fair median time: 4.14 seconds
[Info] computation average time (fair - unfair) / unfair * 100% = 1.34%
```

성능 목표는 Unfair Accuracy 0.90 이상, Fair Accuracy 0.88 이상, 학습 시간 증가율 3% 이하입니다.


## 9. 참고문헌

Kim et al. (2022). *SLIDE: A surrogate fairness constraint to ensure fairness consistency*. Neural Networks, 154, 441–454.
