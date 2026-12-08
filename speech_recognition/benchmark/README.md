# SAP 벤치마크 채점

SAP 개발셋 중 KAIST가 임계값 조정에 사용한 화자와 평가 화자는 서로 겹치지 않는다. 이 페이지의 값은 기존 평가 발화에서 SAP 2단계 모집 대상 네 질환의 화자를 질환 표지로 골라 사후 집계한 결과다. 세 집단 비교는 ALS·뇌성마비, 다운증후군, 뇌졸중 사이에서 각각 계산한 CER의 최댓값과 최솟값을 뺀다. 네 질환을 각각 비교한 격차도 함께 출력한다. 모든 수치는 원음 인식과 원음·U0 선택 결과에 같은 발화 및 단일 정답 전사를 사용한다.

아래 명령은 `speech_recognition/`에서 실행한다. 채점은 Python 3 표준 라이브러리만 사용한다.

## 공개 집계로 결과 확인

```bash
python benchmark/score_sap.py counts
```

위 명령은 아래 네 행에서 지표를 다시 계산한다. 표의 숫자는 KAIST의 발화별 채점 결과를 질환별로 합한 값이다. `source`는 원음의 전사, `selective`는 시스템이 최종 선택한 음성의 전사다. 사용자별 ID, 음성, 전사는 포함하지 않는다.

<!-- published-counts -->
```csv
etiology,speakers,utterances,reference_words,reference_chars,source_word_edits,source_char_edits,selective_word_edits,selective_char_edits
ALS,18,5762,37842,160832,7589,20549,5249,16930
Cerebral Palsy,15,5750,30943,132108,15284,44448,9299,29057
Down Syndrome,10,3390,18095,76129,7113,21447,5188,16552
Stroke,5,1745,9595,41200,2731,7152,2013,6161
```

전체 48명·16,647발화에서 원음 CER는 22.81%, 선택 후 CER는 16.75%다. 세 집단의 최대 격차는 10.81%p에서 6.79%p로, 네 질환 간 최대 격차는 20.87%p에서 11.47%p로 줄었다. 같은 스키마의 CSV를 쓰려면 `python benchmark/score_sap.py counts group_metrics.csv`로 전달한다.

## 자체 추론 결과를 채점하는 방법

동일한 ID를 사용하는 CSV를 준비한다. 가장 먼저 평가 대상 명단을 고정한다. 원래의 48명 결과를 발화 단위로 재계산하려면 KAIST의 해당 평가 분할과 같은 발화를 사용해야 한다. SAP 자료 이용은 [UIUC 공식 절차](https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project)를 따른다. SAP 자료를 제공받아 구성한 다른 분할은 그 분할의 평가 결과로 보고한다.

| 파일 | 필수 열 | 의미 |
|---|---|---|
| manifest.csv | id, speaker, etiology, split | 발화 ID, 내부 화자 ID, 원인 질환, 분할. 평가 음성은 `eval`, 임계값 조정 음성은 `tune`. 평가 화자만 담아도 된다. 추론에도 같은 파일을 사용하려면 `audio_filepath` 열을 더한다. |
| references.csv | id, text | 평가에 사용할 사람이 작성한 정답 전사 |
| source_predictions.csv | id, raw_hypos | `dsr run`이 저장한 원음 ASR 출력 |
| predictions.csv | id, raw_hypos | 같은 실행이 저장한 선택 후 ASR 출력 |

```bash
python benchmark/score_sap.py predictions \
  --manifest /path/to/manifest.csv --reference /path/to/references.csv \
  --source /path/to/run/source_predictions.csv --selected /path/to/run/predictions.csv
```

화자는 하나의 평가 또는 조정 분할, 하나의 질환에 속해야 한다. 같은 화자의 일부 평가 행에서 질환이 비어 있으면 그 화자의 일관된 질환 표지를 활용한다. 평가 명단에 있는 대상 발화가 어느 출력에서든 빠지면 채점을 중단한다. 인식 결과가 빈 문자열이면 해당 행은 남기고 삭제 오류로 채점한다. 부분 결과를 채점하고자 명단 자체를 줄인 경우에는 화자 수·발화 수와 표본 범위가 달라진다.

## 연구팀 보관 전사로 당시 평가를 재채점하는 방법

연구팀이 보관 중인 아래 두 파일이 있으면 음성 모델 재실행 없이 발화 단위 원음과 선택 후 전사를 비교할 수 있다. 두 파일은 공개 SAP 데이터 배포본과 별도로 KAIST가 만든 평가 기록이다. 기존 실험 폴더를 환경변수 `DSR_RESEARCH_ROOT`로 지정해 실행한다.

```bash
python benchmark/score_sap.py archive \
  --routing "$DSR_RESEARCH_ROOT/results/icassp_figure_data/routing_dev.csv" \
  --per-sample "$DSR_RESEARCH_ROOT/results/utility_uniform_rebuilt_v2_full/routing_metrics/per_sample.csv"
```

`archive`는 전체 평가 명단에서 ID, 화자, 선택, 정답 단어 수와 두 분기의 단어 오류 수를 검증한 뒤, 네 질환에 해당하는 평가 발화의 CER·WER를 다시 계산한다. 이 경로에서 단어 오류가 기존 기록과 다르거나 정렬된 행들의 SHA-256이 다르면 실패한다. 전사만 있는 새로운 실험은 위 `predictions` 경로로 채점한다.

## 집계 및 출력

전사는 소문자화한 뒤 ASCII 문장부호와 `，。！？；：（）【】`를 삭제하고 공백을 정리한다. 문장마다 정답과 예측 사이의 단어 또는 문자 편집 거리(삽입, 삭제, 대치)를 구한다. CER에서 단어 사이 공백은 제외한다. 오류 합계를 정답 문자 수 또는 정답 단어 수의 합계로 나누어 백분율로 표시한다. 그룹을 합칠 때도 분자와 분모를 각각 합한다. 지표 판정에는 반올림 전 값을 사용한다.

결과는 JSON으로 표준 출력된다. `input_mode`가 집계표·보관 전사·새 모델 출력을 구분한다. `pooled_counts`는 분자·분모의 합계, 각 시스템의 `pooled`는 전체 CER·WER, `three_groups`와 `etiologies`는 집단별 CER·WER다. `three_group_gap_pp`와 `four_etiology_gap_pp`는 각 집단 정의의 최대 CER 격차다. `meets_33_and_8_on_three_groups`는 전체 CER ≤ 33%와 세 집단 격차 ≤ 8%p의 동시 충족 여부다.
