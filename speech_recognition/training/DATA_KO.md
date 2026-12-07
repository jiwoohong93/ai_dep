# 학습용 음성 쌍 준비

학습 단위는 SAP 발화 한 건이다. 각 행은 화자의 원음, 그 발화의 정답 전사, 같은 문장을 합성한 목표 음성을 연결한다. 전단 Whisper는 원음과 정답 전사를 사용한다. 길이 예측기는 원음에서 목표 음성의 프레임 수를 예측한다. 복원기(teacher와 U0)는 목표 음성의 멜 스펙트로그램을 학습한다.

## 사용할 자료

1. UIUC에서 SAP 연구용 데이터 이용 승인을 받고 원음과 정답 전사를 준비한다. 연구팀의 합성 과정은 SAP 학습 목록 `manifest/Train.csv`의 `norm_text_without_disfluency` 열을 사용했다. [SAP 데이터 신청](https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project)
2. 이미 Stage 2 품질 검사를 통과한 음성 쌍을 보유했다면 아래 JSONL 형식에 맞춰 경로를 연결한다. 새로 생성할 때에는 아래 두 단계를 거친다. SAP 녹음, 합성 WAV 및 발화별 학습 목록은 각 연구 환경에서 준비한다.
3. README의 48명·16,647발화는 SAP 개발셋에서 선정한 **평가** 표본이다. 합성 목표를 만드는 데에는 학습 분할의 전사를 사용한다. 별도의 평가 명단이나 SAPC2 시험 자료는 학습 입력에 넣지 않는다.

## 합성 목표 생성

실제 합성 명령과 단계별 QC 명령은 [합성 목표 생성 스크립트 사용법](targets/README.md)에 있다.

| 단계 | 입력과 처리 | 다음 단계로 보내는 자료 |
|---|---|---|
| 1. 정답 문장 합성 | F5-TTS v1 Base에 SAP 정답 문장과 LibriTTS `train-clean-100`의 참조 음성을 입력한다. 합성 음성을 Whisper-large-v3로 전사하고 정답과 비교한다. | 최종 QC 집계 코드에서 WER ≤ 0.30인 합성 음성과 `stage1_passed.jsonl` |
| 2. 화자 음색 변환 | EZ-VC에 Stage 1 통과 음성을 내용 입력으로, 해당 SAP 원음을 화자 참조로 준다(`same_utterance`). 변환된 음성을 Whisper turbo로 전사하고 Resemblyzer로 참조 음성과의 화자 유사도를 계산한다. | WER ≤ 0.20이고 화자 임베딩 코사인 유사도 ≥ 0.70인 WAV와 `stage2_passed.jsonl` |

Stage 1은 F5-TTS 환경, Stage 2는 EZ-VC 환경에서 수행한다. 두 단계 사이는 통과 목록과 WAV 경로로 연결된다. EZ-VC 실행에는 해당 저장소의 XEUS 특성 추출기, k-means 및 보코더가 필요하다. EZ-VC 가중치의 접근 승인을 받은 뒤 모델 설정 파일은 소스 저장소의 `src/f5_tts/configs/F5TTS_Base_EZ-VC.yaml`을 지정한다. [F5-TTS](https://github.com/SWivid/F5-TTS) · [LibriTTS](https://www.openslr.org/60/) · [EZ-VC 설치](https://github.com/EZ-VC/EZ-VC) · [EZ-VC 가중치](https://huggingface.co/SPRINGLab/EZ-VC)

## 학습 목록 작성

`stage2_passed.jsonl`은 UTF-8 JSON Lines 형식으로, 한 줄에 한 발화를 넣는다. 다음은 열과 경로 형식을 보여 주는 가상 예다.

```json
{"sap_id":"example_001","sap_speaker":"speaker_a","sap_audio_path":"processed/speaker_a/example_001.wav","output_path":"stage2_outputs/wavs/example_001.wav","sap_duration":2.4,"text":"Please turn on the light."}
```

| 열 | 의미 |
|---|---|
| `sap_id` | 원음과 목표 음성을 연결하는 고유 발화 ID |
| `sap_speaker` | 원음의 화자 ID. 기본 전단 학습 스크립트의 내부 검증 분할은 발화 단위다. |
| `sap_audio_path` | SAP 입력 WAV의 절대 경로 또는 SAP 원음 루트 기준 상대 경로 |
| `output_path` | Stage 2 QC를 통과한 목표 WAV의 절대 경로 또는 Stage 2 루트 기준 상대 경로 |
| `sap_duration` | 원음 길이(초). 복원기와 길이 예측기의 기본 데이터 로더는 0.3초 이상 15초 이하의 발화를 사용한다. |
| `text` | Stage 1에서 합성한 정답 문장. 전단 인식기의 예측문은 이 필드에 넣지 않는다. |

위 예에서 SAP 원음 루트가 `/data/sap`, Stage 2 루트가 `/data/ezvc`라면 두 파일은 각각 `/data/sap/processed/speaker_a/example_001.wav`, `/data/ezvc/stage2_outputs/wavs/example_001.wav`다. 전단 인식기에는 SAP 원음 루트를 `--audio_dir`로 지정한다. 복원기와 길이 예측기에는 두 루트를 각각 `--sap_audio_dir`, `--stage2_output_dir`로 지정한다. 평가용 `id,audio_filepath` CSV와 학습용 JSONL은 입력 형식이 다르다.
