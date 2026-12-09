# ALINMed V1.0 — 흉부 X선 기흉 판별의 성별 공정성 개선

흉부 X선 영상에서 기흉 여부를 판별하는 모델이 **남녀 중 한쪽에서만 더 자주 틀리지 않도록** 학습하는 알고리즘입니다.
학습 데이터를 (라벨 × 성별) 그룹별로 균형 맞춰 뽑는 **그룹 균형 리샘플링**(pre-processing)을 적용하며,
MAF 알고리즘 형식(`algorithms/preprocessing/` 클래스, `run()` → `(metrics_orig, metrics_transf)`,
`metrics/common_utils.compute_metrics`, AIF360 `aifData`)을 따릅니다.

- **백본**: 사전학습 흉부 X선 인코더 [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino) (ViT-B/14, revision `110cbc18d5133582e320b43d53bf5c44e410c936`로 고정)를 미세조정
- **정책 미적용 모델 (`metrics_orig`, `nofair.pt`)**: 같은 모델을 일반 셔플로 학습
- **정책 적용 모델 (`metrics_transf`, `fair.pt`)**: 그룹 균형 리샘플링으로 학습

이 폴더는 이전 버전(ALINPneumothorax V1.0)과 같은 데이터(Four-Findings 라벨 CSV)와 입출력 형식을 쓰므로 덮어썼습니다. 이전 코드는 git 기록에서 볼 수 있습니다.

## 결과 요약 (성능목표 대비 달성 수치)

Four-Findings 테스트 영상 438장 기준입니다.

| 항목 | 단위 | 목표 | 공개 가중치 평가 (seed 42) | 처음부터 학습 (시드 1–4 평균) |
|:--|:--:|:--:|:--:|:--:|
| 예측정확도 (정책 적용 모델) | % | 94 이상 | **94.06** | **95.32** |
| 공정성 DEO (정책 적용 모델) | % | 5 이하 | **1.85** | **0.64** (미적용 0.80) |
| 정책 반영 성능 평균 하락률 | % | 3 이하 | **0.72** | **−0.24** |

- **공개 가중치 평가**: 아래 [학습된 모델](#학습된-모델-다운로드)의 `fair.pt`, `nofair.pt`로 평가만 한 값입니다. KGcT 공인시험에서 쓴 체크포인트와 같은 파일이며, 공인시험 결과와 같은 값이 나옵니다.
- **처음부터 학습**: 결정적(deterministic) 모드로 시드 1, 2, 3, 4를 각각 학습한 결과의 평균입니다. 시드별 값은 [시드별 결과](#시드별-결과-처음부터-학습)에 있습니다.
- 정책 반영 성능 평균 하락률이 음수이면 정책 적용 모델의 정확도가 더 높다는 뜻입니다.

### 지표 정의

- **예측정확도**: 테스트 438장 중 맞힌 비율 (정책 적용 모델 `fair.pt`).
- **DEO** (Difference of Equal Opportunity): `|TPR_여성 − TPR_남성| × 100`. TPR은 label 1(기흉 음성, `Pneumothorax ≠ YES`) 기준이며, 이전 버전 `train.py`의 `evaluate_DEO` 정의와 같습니다.
- **정책 반영 성능 평균 하락률**: `(Acc_미적용 − Acc_적용) / Acc_미적용 × 100`.

## 실행 환경

- 검증 환경: Ubuntu 22.04, Python 3.10, CUDA 12.1, NVIDIA RTX 2080 Ti 11 GB 1장.
- 주요 패키지: torch 2.3.0+cu121, torchvision 0.18.0+cu121, transformers 4.44.2, scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.3, aif360 0.6.1, Pillow 12.3.0.
  `requirements.txt`는 최소 버전, `environment.txt`는 결과를 측정한 정확한 버전입니다.
- 평가만 할 때는 GPU 메모리 약 3 GB, 학습할 때는 GPU 1장(11 GB)이면 됩니다.

## 설치

```bash
git clone https://github.com/jiwoohong93/ai_dep.git
cd ai_dep/medical/medical_3

python3.10 -m venv .venv && source .venv/bin/activate      # 또는 conda create -n alinmed python=3.10
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

rad-DINO 백본(약 350 MB)은 처음 실행할 때 Hugging Face에서 자동으로 내려받습니다.

## 데이터 다운로드 및 준비

| 데이터 | 위치 | 비고 |
|:--|:--|:--|
| Four-Findings 전문가 판독 라벨 (4,376장) | `performance_targets/data/` (저장소에 포함) | NIH ChestX-ray14 영상을 영상의학 전문의가 다시 판독한 라벨 (Majkowska et al., *Radiology* 2020) |
| NIH ChestX-ray14 영상 | `python performance_targets/download_nih_subset.py` | Hugging Face `alkzar90/NIH-Chest-X-ray-dataset` (원본: NIH Clinical Center)에서 라벨에 있는 4,376장만 추출 |

```bash
python performance_targets/download_nih_subset.py
# 영상을 이미 받아 둔 경우: export NIH_ROOT=<영상 폴더 경로>

# (선택) 영상 4,376장이 원본과 같은지 확인
(cd $NIH_ROOT && sha256sum -c --quiet $OLDPWD/nih_subset_sha256.txt) && echo "ALL 4376 IMAGES OK"
```

- 다운로드는 전송량 약 45 GB, 보관 용량 약 2 GB입니다.
- 분할은 이전 버전과 같은 이미지 단위 분할 `train_test_split(test_size=0.10, random_state=42)`입니다: 학습 3,938장 / 테스트 438장 (테스트 기흉 양성 30장: 여 16 / 남 14).

## 학습된 모델 다운로드

| 파일 | 크기 | SHA-256 |
|:--|--:|:--|
| `fair.pt` (정책 적용 모델) | 346 MB | `e8a0b196de29b6db6fa89df542ec2d831cd29f2e2a82b62f8921cc95425b7143` |
| `nofair.pt` (정책 미적용 모델) | 346 MB | `8bbc7c46af651fa35fadfeabef5167372cbfd072234c2ee9104a367c9e4fcb78` |

[Google Drive에서 내려받기](https://drive.google.com/drive/folders/1TGhOdzqQwN1ZoezOTnhe7QiBcnZr8xfd?usp=sharing) 후 아래 위치에 둡니다.

```
medical/medical_3/checkpoints/alinmed_s42/fair.pt
medical/medical_3/checkpoints/alinmed_s42/nofair.pt
```

## 실행 명령어

### 평가 (학습된 모델 사용, 학습 없음)

```bash
# 성과지표 3종 한 번에 (약 1 분)
python algorithms/preprocessing/SubgroupBalancedResampling.py --ckpt_dir checkpoints/alinmed_s42

# 항목별로 (각 약 25 s)
python algorithms/preprocessing/SubgroupBalancedResampling.py --ckpt_dir checkpoints/alinmed_s42 --item accuracy  # 예측정확도
python algorithms/preprocessing/SubgroupBalancedResampling.py --ckpt_dir checkpoints/alinmed_s42 --item deo       # 공정성 DEO
python algorithms/preprocessing/SubgroupBalancedResampling.py --ckpt_dir checkpoints/alinmed_s42 --item drop      # 정책 반영 성능 평균 하락률
```

기대 출력 (`--item drop`의 마지막 부분):

```
[FAIR] FINAL acc=0.9406 DEO=0.0185 TPR_f=0.980 TPR_m=0.961
[NOFAIR] FINAL acc=0.9475 DEO=0.0057 TPR_f=0.987 TPR_m=0.992
[ITEM 3] policy drop = (acc_nofair - acc_fair) / acc_nofair x 100
  policy drop = 0.72 %   (target <= 3 %)  => PASS
```

결과 파일은 `performance_targets/results/test_item_{accuracy,deo,drop}.json`에 저장됩니다. 저장소에 들어 있는 같은 이름의 파일이 기대 결과입니다.
실행 직후 aif360이 `WARNING:root:No module named 'tensorflow'` 등 선택 기능 안내를 몇 줄 출력하는데, 결과와 무관합니다.

### 학습 (처음부터)

```bash
# 정책 미적용·적용 모델을 학습하고 성과지표 3종 출력 (시드 3 기본값, 1회 약 39 분)
python algorithms/preprocessing/SubgroupBalancedResampling.py

# 다른 시드 / 학습한 모델 저장
python algorithms/preprocessing/SubgroupBalancedResampling.py --seed 1
python algorithms/preprocessing/SubgroupBalancedResampling.py --seed 3 --save_dir checkpoints/my_run
```

결정적 모드가 기본으로 켜져 있어, 같은 GPU 모델과 같은 라이브러리 버전에서는 같은 시드로 몇 번을 돌려도 같은 값이 나옵니다(시드 3을 두 번 학습해 결과 JSON과 로그가 완전히 같음을 확인).
GPU 모델이나 CUDA·PyTorch 버전이 다르면 연산 순서가 달라져 값이 조금 다를 수 있습니다(테스트 1장 = 0.23 %p).
`--nondeterministic`을 붙이면 결정적 모드를 끕니다.

### 시드별 결과 (처음부터 학습)

| 시드 | 정확도 미적용 → 적용 (%) | DEO 미적용 → 적용 (%) | 하락률 (%) |
|:--:|:--:|:--:|:--:|
| 1 | 95.89 → 95.21 | 0.96 → 1.14 | 0.71 |
| 2 | 94.98 → 94.52 | 0.30 → 0.75 | 0.48 |
| 3 | 94.75 → 96.12 | 0.86 → 0.18 | −1.45 |
| 4 | 94.75 → 95.43 | 1.08 → 0.47 | −0.72 |
| **평균** | **95.09 → 95.32** | **0.80 → 0.64** | **−0.24** |

모든 시드에서 세 목표를 모두 달성했습니다. 로그와 JSON은 `performance_targets/results/`에 있습니다.

## 프로젝트 구조

```
medical_3/
├── algorithms/preprocessing/SubgroupBalancedResampling.py   # 실행 파일 (MAF 형식)
├── performance_targets/
│   ├── target_push.py              # 학습·평가 코드 (위 실행 파일이 호출)
│   ├── download_nih_subset.py      # 영상 다운로드
│   ├── data/                       # Four-Findings 라벨 CSV 2 개
│   ├── results/                    # 기대 결과 (시드별 로그·JSON, 항목별 평가 JSON)
│   └── README.md                   # 학습 설정 상세
├── metrics/common_utils.py         # AIF360 지표 (MAF2024_guide 재사용)
├── nih_subset_sha256.txt           # 영상 4,376장 SHA-256
├── requirements.txt
├── environment.txt                 # 측정 환경의 정확한 버전
└── LICENSE
```

## 라이선스

MIT (`LICENSE`). `metrics/common_utils.py`와 `aifData` 클래스는 MAF2024_guide 코드를 재사용했습니다.
NIH ChestX-ray14 영상과 Four-Findings 라벨은 각 원 출처의 이용 조건을 따릅니다.
