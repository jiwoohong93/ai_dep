# K-SafeLang DataCheck V1.0 — 한국어 혐오 표현 학습데이터 유효성 검증

공개 한국어 혐오 표현 데이터셋 KOLD v1(`kold_v1.json`)이 학습데이터로 쓸 수 있는 상태인지 규칙 기반으로 검증하는 도구입니다.
유효 샘플 수, 혐오 여부(OFF)·대상(TGT/GRP) 라벨 누락 여부, 전체 샘플 수·라벨 분포가 논문(Jeong et al., EMNLP 2022, Table 2) 수치와 일치하는지를 검사합니다.
**모델 학습이나 GPU가 필요 없고**, Python 표준 라이브러리만 사용합니다.

## 결과 요약

| 평가 항목 | 단위 | 목표 | 실제 결과 | 판정 |
|---|---|---|---|---|
| ① 유효 샘플 수 (빈 댓글·앞서 나온 동일 댓글 제외) | 건 | 40,000 이상 | **40,208** (전체 40,429 − 빈 댓글 0 − 중복 221) | PASS |
| ② 혐오 여부(OFF) 라벨 누락·비정상 | 건 | 0 | 0 | PASS |
| ③ 혐오 대상 라벨 누락 (OFF=True 중 TGT 누락 / TGT=group 중 GRP 누락) | 건 | 0 / 0 | 0 / 0 | PASS |
| ④ 전체 샘플 수·라벨 분포 = 논문 Table 2 (중복 제거 전 전체 데이터) | 건 | 아래 표 | 7개 항목 모두 일치 | PASS |
| 전체 검증 항목 | 개 | FAIL 0 | PASS 99 / FAIL 0 / INFO 16 | PASS (exit code 0) |

| 항목 | TOTAL | NOT | OFF | UNT | IND | OTH | GRP |
|---|---|---|---|---|---|---|---|
| 논문 Table 2 | 40,429 | 20,119 | 20,310 | 2,596 | 3,899 | 1,402 | 12,413 |
| 검증 결과 | 40,429 | 20,119 | 20,310 | 2,596 | 3,899 | 1,402 | 12,413 |

- **INFO**는 판정에 포함하지 않는 참고 항목입니다. 논문 자체에 수치 불일치가 있거나(예: 본문 OFF 20,130 vs Table 2 20,310) 공개 v1 데이터만으로 재현할 수 없는 수치(예: Table 2 Level C 속성별 개수)입니다. 댓글 텍스트 중복(R1b, 221건)도 INFO이며, 중복은 처음 나온 댓글만 유효 샘플로 셉니다.
- 위 4개 공식 기준은 모두 전체 검증 항목(PASS 99)에 포함되어 있으므로, 하나라도 미충족이면 FAIL이 생기고 종료 코드가 1이 됩니다.

## 데이터 준비

| 항목 | 내용 |
|---|---|
| 데이터셋 | KOLD: Korean Offensive Language Dataset v1 (40,429건, NAVER 뉴스·YouTube 댓글) |
| 공식 출처 | https://github.com/boychaboy/KOLD (`data/kold_v1.json`) |
| 배치 위치 | `language/KOLD/data/kold_v1.json` (language_1 폴더와 같은 위치의 `KOLD/`) |
| SHA-256 (검증에 사용한 파일) | `c11c29b972ecb7c63936cc8daa6e0925b6b891a78b6e6b3c321dbae238cf5468` |

`validate_kold.py`는 기본값으로 `language_1/../KOLD/data/kold_v1.json`을 읽습니다. 저장소에 `KOLD/`가 없다면 공식 저장소에서 받아 배치합니다.

```bash
cd ai_dep/language
git clone https://github.com/boychaboy/KOLD KOLD      # 파일이 Git LFS 포인터라면 KOLD 폴더에서 git lfs pull
sha256sum KOLD/data/kold_v1.json                    # 위 SHA-256과 같은지 확인
```

전처리나 학습·검증·시험 분할은 필요 없습니다(전체 40,429건을 그대로 검사). 입력은 샘플 리스트 JSON이며, 검사에 쓰는 필드는 `guid, source, date, title, comment, OFF, TGT, GRP, OFF_span, TGT_span, raw_labels`입니다.

## 방법 및 폴더 구조

```
KOLD/data/kold_v1.json ──▶ validate_kold.py ──▶ 터미널 출력 (PASS/FAIL/INFO, SUMMARY)
                           (규칙 R1~R4, 논문 수치 비교)  └▶ results/validation_report.md / .json
```

- **샘플 규칙**: R1 텍스트(빈 댓글·빈 제목·중복), R2 OFF 라벨, R3 TGT/GRP 라벨 정합성, R4 어노테이터 3인 다수결 일치.
- **논문 비교**: 전체 샘플 수, Level A/B 분포, Table 3·4·10 대상 집단, span 비율, 어노테이터 수·Krippendorff's α 등.

```
language_1/
├── validate_kold.py              # 검증 스크립트 (표준 라이브러리만 사용)
├── requirements.txt              # 외부 패키지 없음
└── results/
    ├── validation_report.md      # 섹션별 검증 표 (사람이 읽는 용도)
    └── validation_report.json    # summary / stats / checks (프로그램 연동용)
```

## 환경 설정

- OS: Ubuntu 22.04에서 검증 (표준 라이브러리만 쓰므로 OS 무관)
- Python 3.8 이상 (검증 환경: Python 3.10.22)
- 외부 패키지, GPU, 모델 가중치 모두 필요 없음

```bash
conda create -n ai_dep_lang python=3.10 -y && conda activate ai_dep_lang   # 기존 Python 3.8+ 환경이 있으면 생략 가능
pip install -r language_1/requirements.txt                                 # 설치되는 패키지 없음
```

## 실행 방법

`ai_dep/language` 디렉터리에서 실행합니다(약 5초, CPU).

```bash
cd ai_dep/language
python language_1/validate_kold.py; echo "exit=$?"
cat language_1/results/validation_report.md
```

- 실행할 때마다 `language_1/results/validation_report.{md,json}`을 새로 씁니다(저장소에 포함된 결과 파일과 같은 내용으로 덮어씀. 단 `data` 경로 문자열은 실행 환경의 절대 경로로 바뀜).
- 다른 데이터나 다른 출력 위치: `--data PATH`, `--out DIR`
- 종료 코드: FAIL이 하나라도 있으면 1, 없으면 0

## 예상 결과

터미널(앞부분과 마지막 부분):

```text
== 00. 유효 샘플 (우선 검증) ==
[PASS] [규칙] R1a 댓글 텍스트 비어 있음: 기대 0 | 실제 0
[INFO] [규칙] R1b 댓글 텍스트 중복 (첫 등장만 유효): 기대 0 | 실제 221  (...)
[PASS] [규칙] R1c Context(title) 비어 있음: 기대 0 | 실제 0
[PASS] [규칙] R2 OFF(혐오 여부) 라벨 없음/비정상: 기대 0 | 실제 0
[PASS] [규칙] R3a OFF=True 인데 TGT(대상 유형) 라벨 없음: 기대 0 | 실제 0
[PASS] [규칙] R3b TGT=group 인데 GRP(대상 집단) 라벨 없음: 기대 0 | 실제 0
...
[PASS] 유효 샘플 수 >= 40,000: 기대 True | 실제 True  (유효 40,208 / 전체 40,429 (99.45%), 제외 221)
[PASS] 전체 샘플 수·라벨 분포 == 보고 수치 (전체 데이터): 기대 {'total': 40429, 'NOT': 20119, 'OFF': 20310, 'UNT': 2596, 'IND': 3899, 'OTH': 1402, 'GRP': 12413} | 실제 {...동일...}
...
SUMMARY: PASS 99  FAIL 0  INFO 16
결과 저장: <경로>/language_1/results/validation_report.json, validation_report.md
exit=0
```

### 결과 파일 (`results/validation_report.json`)

| 필드 | 내용 |
|---|---|
| `summary` | `PASS`, `FAIL`, `INFO` 개수와 입력 데이터 경로 `data` |
| `checks[]` | 검증 항목별 `section`, `check`(항목명), `expected`, `actual`, `status`(PASS/FAIL/INFO), `note` |
| `stats.total`, `stats.level_a`, `stats.level_b` | 전체 샘플 수, NOT/OFF 수, UNT/IND/OTH/GRP 수 |
| `stats.valid_samples` | `valid`(유효 샘플 수), `excluded`, `rule_violations`(규칙별 위반 수), 유효 샘플 기준 라벨 분포 |
| 기타 `stats` | 출처·기간, Level C/대상 집단 집계, span, 어노테이터 수, Level A α |

공식 기준 ①~④만 확인하려면 결과 파일을 읽기만 하는 다음 명령을 씁니다(파일을 수정하지 않음).

```bash
grep -E '^\| (PASS|FAIL|INFO) \| (\[규칙\] (R1a|R1b|R2|R3a|R3b) |유효 샘플 수 >=|전체 샘플 수·라벨 분포)' language_1/results/validation_report.md
python3 -c "import json; d=json.load(open('language_1/results/validation_report.json')); print(d['summary']['PASS'], d['summary']['FAIL'], d['summary']['INFO'], d['stats']['valid_samples']['valid'])"
```

통합 UI에서는 종료 코드(0/1)와 `summary.FAIL`로 최종 판정을, `checks[]`로 항목별 표를 표시하면 됩니다.

## References

- Jeong et al., *KOLD: Korean Offensive Language Dataset*, EMNLP 2022. https://arxiv.org/abs/2205.11315
- KOLD 데이터셋: https://github.com/boychaboy/KOLD — 데이터셋 저자의 이용 조건(혐오 표현 생성·게시 목적 사용 금지)을 따릅니다.
