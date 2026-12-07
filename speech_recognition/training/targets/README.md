# SAP 학습 표적 음성 생성

학습에 쓰는 각 쌍은 SAP 원음과 같은 전사를 말하는 합성 표적 음성으로 구성된다. Stage 1은 LibriTTS 화자의 발화와 정답 전사를 F5-TTS에 넣어 가이드 음성을 만든다. Stage 2는 그 가이드의 발음과 SAP 원음의 화자 특성을 이용해 EZ-VC로 표적 음성을 생성한다. 각 단계에서 QC를 통과한 발화만 다음 단계에 사용한다. 이미 통과한 표적 WAV와 JSONL을 보유하고 있으면 [훈련 입력 형식](../DATA_KO.md)부터 시작한다.

## 준비

SAP의 이용 승인을 받아 원음과 학습용 명단을 준비한다. 아래 `Train.csv`에는 `id,speaker,etiology,audio_filepath,duration,norm_text_without_disfluency` 열이 필요하다. `audio_filepath`는 SAP 루트 기준 경로, `duration`은 초 단위다. LibriTTS의 `train-clean-100`은 WAV와 대응하는 `.normalized.txt`를 포함하는 원래 디렉터리 구조로 푼다. [SAP 이용 신청](https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project) · [LibriTTS](https://www.openslr.org/60/)

`speech_recognition/`에서 다음 변수를 설정한다. 합성 출력은 새 디렉터리를 사용하고 비공개 작업 공간에 보관한다.

```bash
export TARGET_TOOLS="$PWD/training/targets"
export F5_VOCAB="$PWD/src/dsr_pipeline/data/f5_vocab.txt"
export SAP_ROOT=/path/to/SpeechAccessibility_Research_Release
export LIBRITTS=/path/to/LibriTTS/train-clean-100
export PAIR_WORK=/absolute/path/to/sap-pairs
mkdir -p "$PAIR_WORK"
```

## Stage 1 · 가이드 음성

Stage 1에는 전체 F5-TTS 패키지가 필요하다. Linux에서 예를 들어 Python 3.11 환경에 GPU와 호환되는 PyTorch와 torchaudio를 설치한 뒤 아래 패키지를 설치한다. QC에서 WAV를 읽는 데 쓰는 FFmpeg 실행 파일도 PATH에 둔다. [F5-TTS](https://github.com/SWivid/F5-TTS) · [Whisper](https://github.com/openai/whisper)

```bash
python -m pip install 'f5-tts==1.1.16' openai-whisper jiwer
python "$TARGET_TOOLS/stage1_tts_synthesis.py" \
  --sap_manifest "$SAP_ROOT/manifest/Train.csv" --sap_audio_dir "$SAP_ROOT" \
  --libritts_dir "$LIBRITTS" --vocab_file "$F5_VOCAB" \
  --text_field norm_text_without_disfluency --seed 42 \
  --output_dir "$PAIR_WORK/stage1"
python "$TARGET_TOOLS/quality_filter.py" stage1 "$PAIR_WORK/stage1"
```

Whisper-large-v3가 생성 음성을 전사한다. 영문 대소문자·문장부호·공백을 정리한 뒤 단어 오류율이 0.30 이하인 발화를 `stage1/qc_results/stage1_passed.jsonl`에 쓴다.

## Stage 2 · 표적 음성

EZ-VC와 Stage 1의 F5-TTS는 모두 `f5_tts` 모듈을 제공하므로 별도의 Python 환경에서 실행한다. [EZ-VC 설치 안내](https://github.com/EZ-VC/EZ-VC#installation)에 따라 저장소와 하위 모듈, 호환되는 PyTorch·torchaudio, ESPnet의 지정 브랜치(`wanchichen/espnet@ssl`)를 설치한다. [EZ-VC 모델 페이지](https://huggingface.co/SPRINGLab/EZ-VC)에서 모델 이용 조건에 동의하고, 실행 환경에서 해당 Hugging Face 계정으로 인증한다. EZ-VC는 XEUS 특징 추출기, k-means 모델, 16 kHz BigVGAN을 사용한다.

```bash
export EZVC_ROOT=/absolute/path/to/EZ-VC
python -m pip install openai-whisper jiwer resemblyzer
cd "$EZVC_ROOT/src/f5_tts/infer"
PYTHONPATH="$EZVC_ROOT/src" python "$TARGET_TOOLS/stage2_voice_conversion.py" \
  --stage1_manifest "$PAIR_WORK/stage1/qc_results/stage1_passed.jsonl" \
  --stage1_output_dir "$PAIR_WORK/stage1" --sap_audio_dir "$SAP_ROOT" \
  --ezvc_config "$EZVC_ROOT/src/f5_tts/configs/F5TTS_Base_EZ-VC.yaml" \
  --ref_selection same_utterance --seed 42 --output_dir "$PAIR_WORK/stage2"
python "$TARGET_TOOLS/quality_filter.py" stage2 "$PAIR_WORK/stage2" --sap-root "$SAP_ROOT"
```

Whisper turbo의 WER가 0.20 이하이고 Resemblyzer로 구한 SAP 원음과 표적 음성 간 화자 임베딩 코사인 유사도가 0.70 이상인 발화만 `stage2/qc_results/stage2_passed.jsonl`에 남는다. 이 명단과 관련 WAV를 [모델 학습](../README.md)에 전달한다. 실행 예는 GPU 한 대를 사용한다. 기존 실험의 가이드 참조 선택에는 프로세스 수, 파일 순서와 재시도 기록도 영향을 준다. 새로 만든 명단의 발화 수와 최종 학습 결과는 원래 실험과 달라질 수 있다.
