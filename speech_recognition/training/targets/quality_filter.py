"""Apply the original two target-selection rules to synthesis or conversion output."""
import argparse
import json
import os
import re
import tempfile
from pathlib import Path


def normalize(text):
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "stage2"))
    parser.add_argument("directory", type=Path, help="Output directory of the selected stage")
    parser.add_argument("--sap-root", type=Path, help="Root for source SAP recordings (stage2)")
    args = parser.parse_args()
    second = args.stage == "stage2"
    if second and args.sap_root is None:
        parser.error("--sap-root is required for stage2")

    import torch
    import whisper
    from jiwer import wer

    metadata = args.directory / f"{args.stage}_metadata.jsonl"
    dest = args.directory / "qc_results" / f"{args.stage}_passed.jsonl"
    if not metadata.is_file():
        raise FileNotFoundError(metadata)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr = whisper.load_model("turbo" if second else "large-v3", device=device)
    if second:
        import librosa
        import numpy as np
        from resemblyzer import VoiceEncoder, preprocess_wav

        encoder = VoiceEncoder(device=device)

        def embedding(path):
            wave, _ = librosa.load(str(path), sr=16000)
            return encoder.embed_utterance(preprocess_wav(wave)).flatten()

    seen = set()
    accepted = 0
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        intermediate = Path(tmp) / dest.name
        with metadata.open(encoding="utf-8") as source, intermediate.open("w", encoding="utf-8") as out:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["sap_id"] in seen:
                    raise ValueError(f"Duplicate sap_id in {metadata}: {row['sap_id']}")
                seen.add(row["sap_id"])
                audio = Path(row["output_path"])
                target = normalize(row["text"])
                text = asr.transcribe(str(audio), language="en", task="transcribe")["text"].strip()
                hypothesis = normalize(text)
                score = wer(target, hypothesis) if target and hypothesis else 1.0
                if score > (0.20 if second else 0.30):
                    continue
                row.update(asr_text=text, wer=score)
                if second:
                    left = embedding(audio)
                    right = embedding(args.sap_root / row["sap_audio_path"])
                    similarity = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-8))
                    if not similarity >= 0.70:
                        continue
                    row["speaker_similarity"] = similarity
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                accepted += 1
        if accepted == 0:
            raise ValueError(f"No accepted audio out of {len(seen)} items in {metadata}")
        os.link(intermediate, dest)
    print(f"{args.stage}: {accepted}/{len(seen)} accepted. {dest}")


if __name__ == "__main__":
    main()
