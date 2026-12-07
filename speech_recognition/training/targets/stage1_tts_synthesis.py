"""
Stage 1: Zero-shot TTS Synthesis for Dysarthric Speech Reconstruction

Given dysarthric speech transcripts (from SAP dataset), generate clean/intelligible
speech using random healthy speaker prompts from LibriTTS.

Output: Clean audio with healthy speaker identity (to be converted via VC in Stage 2)
"""

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from accelerate import Accelerator
from tqdm import tqdm


from hydra.utils import get_class
from omegaconf import OmegaConf
from importlib.resources import files

from f5_tts.infer.utils_infer import (
    load_vocoder,
    load_checkpoint,
)
from f5_tts.model import CFM
from f5_tts.model.utils import get_tokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 1: Generate clean TTS from dysarthric transcripts using healthy speaker references"
    )

    # Dataset paths
    parser.add_argument(
        "--sap_manifest",
        type=str,
        required=True,
        help="Path to SAP manifest - supports CSV (original) or JSONL (from QC stage1_failed.jsonl)",
    )
    parser.add_argument(
        "--sap_audio_dir",
        type=str,
        default=None,
        help="Base directory containing SAP audio files (required for CSV, optional for JSONL)",
    )
    parser.add_argument(
        "--libritts_dir",
        type=str,
        required=True,
        help="Path to LibriTTS directory (e.g., LibriTTS/train-clean-100)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save generated audio and metadata",
    )

    # Text field selection (only used for CSV input)
    parser.add_argument(
        "--text_field",
        type=str,
        default="norm_text_without_disfluency",
        choices=["text", "norm_text_with_disfluency", "norm_text_without_disfluency"],
        help="Which text field to use from CSV manifest (default: norm_text_without_disfluency)",
    )

    # Model configuration
    parser.add_argument(
        "--model",
        type=str,
        default="F5TTS_v1_Base",
        help="Model name: F5TTS_v1_Base | F5TTS_Base | E2TTS_Base",
    )
    parser.add_argument(
        "--model_cfg",
        type=str,
        default=None,
        help="Path to model config .yaml (optional, will use default if not provided)",
    )
    parser.add_argument(
        "--ckpt_file",
        type=str,
        default=None,
        help="Path to model checkpoint .pt/.safetensors (optional, will download if not provided)",
    )
    parser.add_argument(
        "--vocab_file",
        type=str,
        default="",
        help="Path to vocab file .txt (optional)",
    )

    # Vocoder configuration
    parser.add_argument(
        "--vocoder_name",
        type=str,
        default="vocos",
        choices=["vocos", "bigvgan"],
        help="Vocoder to use (default: vocos)",
    )
    parser.add_argument(
        "--vocoder_local_path",
        type=str,
        default=None,
        help="Local path to vocoder checkpoint",
    )
    parser.add_argument(
        "--load_vocoder_from_local",
        action="store_true",
        help="Load vocoder from local path instead of downloading",
    )

    # Inference parameters
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=32,
        help="Number of function evaluations (denoising steps)",
    )
    parser.add_argument(
        "--ode_method",
        type=str,
        default="euler",
        help="ODE solver method (euler, midpoint, etc.)",
    )
    parser.add_argument(
        "--cfg_strength",
        type=float,
        default=2.0,
        help="Classifier-free guidance strength",
    )
    parser.add_argument(
        "--sway_sampling_coef",
        type=float,
        default=-1.0,
        help="Sway sampling coefficient (-1 to disable)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speed of generated audio",
    )
    parser.add_argument(
        "--target_rms",
        type=float,
        default=0.1,
        help="Target RMS for audio normalization",
    )
    parser.add_argument(
        "--cross_fade_duration",
        type=float,
        default=0.15,
        help="Cross-fade duration between segments",
    )
    parser.add_argument(
        "--fix_duration",
        type=float,
        default=None,
        help="Fix total duration in seconds (optional)",
    )

    # LibriTTS sampling
    parser.add_argument(
        "--min_ref_duration",
        type=float,
        default=3.0,
        help="Minimum reference audio duration in seconds",
    )
    parser.add_argument(
        "--max_ref_duration",
        type=float,
        default=15.0,
        help="Maximum reference audio duration in seconds",
    )
    parser.add_argument(
        "--samples_per_speaker",
        type=int,
        default=1,
        help="Number of reference samples to consider per LibriTTS speaker",
    )

    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--retry_seed_offset",
        type=int,
        default=0,
        help="Seed offset for retry runs (e.g., 1000 for first retry, 2000 for second)",
    )

    # Processing options
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run inference on (default: auto-detect)",
    )
    parser.add_argument(
        "--organize_by_speaker",
        action="store_true",
        default=True,
        help="Organize outputs in speaker subdirectories (default: True)",
    )

    return parser.parse_args()


def load_sap_manifest(manifest_path: str, text_field: str = None) -> list[dict]:
    """
    Load SAP dataset manifest - supports both CSV and JSONL formats.

    CSV format (original SAP manifest):
        Requires text_field argument to select which text column to use.

    JSONL format (from QC stage1_failed.jsonl):
        Already contains 'text' field and all other metadata.
        Also contains 'libritts_speaker' from previous attempt (used for exclusion on retry).
    """
    samples = []
    manifest_path = Path(manifest_path)

    if manifest_path.suffix.lower() == ".csv":
        # Original CSV format
        if text_field is None:
            text_field = "norm_text_without_disfluency"

        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                samples.append({
                    "id": row["id"],
                    "speaker": row["speaker"],
                    "etiology": row["etiology"],
                    "audio_filepath": row["audio_filepath"],
                    "duration": float(row["duration"]),
                    "text": row[text_field],
                    "exclude_libritts_speakers": [],  # No exclusions for initial run
                })

    elif manifest_path.suffix.lower() in [".jsonl", ".json"]:
        # JSONL format from QC (stage1_failed.jsonl)
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)

                # Collect previously used LibriTTS speakers to exclude
                exclude_speakers = []
                if "libritts_speaker" in row:
                    exclude_speakers.append(row["libritts_speaker"])
                # Also support accumulated exclusion list from multiple retries
                if "exclude_libritts_speakers" in row:
                    exclude_speakers.extend(row["exclude_libritts_speakers"])

                samples.append({
                    "id": row["sap_id"],
                    "speaker": row["sap_speaker"],
                    "etiology": row["sap_etiology"],
                    "audio_filepath": row["sap_audio_path"],
                    "duration": row["sap_duration"],
                    "text": row["text"],  # Use original text, not normalized
                    "exclude_libritts_speakers": list(set(exclude_speakers)),  # Deduplicate
                })
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path.suffix}")

    return samples


def build_libritts_reference_pool(
    libritts_dir: str,
    min_duration: float = 3.0,
    max_duration: float = 15.0,
    samples_per_speaker: int = 1,
) -> dict[str, list[dict]]:
    """
    Build a pool of LibriTTS speakers with their reference audio and transcripts.

    LibriTTS structure:
    LibriTTS/train-clean-100/{speaker_id}/{chapter_id}/{speaker_id}_{chapter_id}_{utterance_id}.wav
    LibriTTS/train-clean-100/{speaker_id}/{chapter_id}/{speaker_id}_{chapter_id}_{utterance_id}.normalized.txt

    Returns:
        Dict mapping speaker_id -> list of {audio_path, text, duration}
    """
    libritts_path = Path(libritts_dir)
    speaker_pool = {}

    print("Building LibriTTS reference pool...")

    # Iterate through speaker directories
    speaker_dirs = [d for d in libritts_path.iterdir() if d.is_dir()]

    for speaker_dir in tqdm(speaker_dirs, desc="Scanning speakers"):
        speaker_id = speaker_dir.name
        speaker_samples = []

        # Iterate through chapter directories
        for chapter_dir in speaker_dir.iterdir():
            if not chapter_dir.is_dir():
                continue

            # Find all wav files in this chapter
            for wav_file in chapter_dir.glob("*.wav"):
                # Corresponding normalized text file
                txt_file = wav_file.with_suffix(".normalized.txt")
                if not txt_file.exists():
                    continue

                # Get duration using soundfile (fast metadata read)
                try:
                    info = sf.info(str(wav_file))
                    duration = info.duration
                except Exception:
                    continue

                # Filter by duration
                if duration < min_duration or duration > max_duration:
                    continue

                # Read transcript
                with open(txt_file, "r", encoding="utf-8") as f:
                    text = f.read().strip()

                if not text:
                    continue

                speaker_samples.append({
                    "audio_path": str(wav_file),
                    "text": text,
                    "duration": duration,
                })

        # Keep only a subset per speaker to save memory
        if speaker_samples:
            if len(speaker_samples) > samples_per_speaker:
                speaker_samples = random.sample(speaker_samples, samples_per_speaker)
            speaker_pool[speaker_id] = speaker_samples

    print(f"Found {len(speaker_pool)} speakers with valid references")
    return speaker_pool


def sample_libritts_reference(
    speaker_pool: dict[str, list[dict]],
    exclude_speakers: list[str] = None
) -> tuple[str, dict]:
    """
    Randomly sample a speaker and one of their references.

    Args:
        speaker_pool: Dict mapping speaker_id -> list of references
        exclude_speakers: List of speaker IDs to exclude (from previous failed attempts)

    Returns:
        (speaker_id, reference_dict)
    """
    available_speakers = list(speaker_pool.keys())

    # Exclude previously failed speakers
    if exclude_speakers:
        available_speakers = [s for s in available_speakers if s not in exclude_speakers]

    # Fallback: if all speakers excluded, use full pool (shouldn't happen normally)
    if not available_speakers:
        available_speakers = list(speaker_pool.keys())

    speaker_id = random.choice(available_speakers)
    reference = random.choice(speaker_pool[speaker_id])
    return speaker_id, reference


def load_audio(audio_path: str, target_sample_rate: int) -> torch.Tensor:
    """Load audio and resample if necessary."""
    audio, sr = torchaudio.load(audio_path)
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sr, target_sample_rate)
        audio = resampler(audio)
    return audio


def prepare_inference_input(
    ref_audio_path: str,
    ref_text: str,
    gen_text: str,
    model: CFM,
    target_sample_rate: int,
    n_mel_channels: int,
    hop_length: int,
    mel_spec_type: str,
    target_rms: float,
    speed: float,
    device: str,
):
    """
    Prepare inputs for model.sample() following eval_infer_batch.py pattern.

    Returns:
        ref_mel: reference mel spectrogram
        ref_mel_len: length of reference mel
        total_mel_len: estimated total mel length (ref + gen)
        final_text: concatenated ref_text + gen_text
        ref_rms: RMS of reference audio for post-normalization
    """
    # Load and preprocess reference audio
    ref_audio = load_audio(ref_audio_path, target_sample_rate)
    ref_audio = ref_audio.squeeze(0)  # Remove channel dim -> (T,)

    # Compute RMS before normalization (for later denormalization)
    ref_rms = torch.sqrt(torch.mean(ref_audio ** 2)).item()

    # Normalize RMS
    if ref_rms < target_rms:
        ref_audio = ref_audio * target_rms / ref_rms

    # Use model's internal mel_spec to compute mel spectrogram
    # model.mel_spec expects (B, T) and returns (B, n_mel, T_mel)
    ref_audio_batch = ref_audio.unsqueeze(0).to(device)  # (1, T)
    with torch.inference_mode():
        ref_mel = model.mel_spec(ref_audio_batch)  # (1, n_mel, T_mel)
    ref_mel = ref_mel.squeeze(0).T  # (T_mel, n_mel)
    ref_mel_len = ref_mel.shape[0]

    # Estimate generation length based on text ratio and speed
    ref_text_len = len(ref_text.encode('utf-8'))
    gen_text_len = len(gen_text.encode('utf-8'))

    if ref_text_len > 0:
        gen_mel_len = int(ref_mel_len / ref_text_len * gen_text_len / speed)
    else:
        # Fallback: assume ~10 mel frames per character
        gen_mel_len = int(gen_text_len * 10 / speed)

    total_mel_len = ref_mel_len + gen_mel_len

    # Concatenate texts
    final_text = ref_text + " " + gen_text

    return ref_mel.cpu(), ref_mel_len, total_mel_len, final_text, ref_rms


def main():
    args = parse_args()

    # Initialize accelerator for multi-GPU support
    accelerator = Accelerator()
    device = str(accelerator.device)

    # Override device if explicitly specified
    if args.device:
        device = args.device

    # Set random seed (offset by process index for different sampling across GPUs)
    # Also add retry_seed_offset for retry runs
    seed = args.seed + args.retry_seed_offset + accelerator.process_index
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if accelerator.is_main_process:
        print(f"Using seed: {args.seed} + retry_offset={args.retry_seed_offset} + rank={accelerator.process_index} = {seed}")

    if accelerator.is_main_process:
        print(f"Running with {accelerator.num_processes} process(es)")
    print(f"Process {accelerator.process_index}: Using device {device}")

    # Create output directory (only main process)
    output_dir = Path(args.output_dir).resolve()
    wavs_dir = output_dir / "wavs"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Use a new output directory: {output_dir}")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        wavs_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    # Load SAP manifest (all processes need this to split work)
    if accelerator.is_main_process:
        print(f"Loading SAP manifest from {args.sap_manifest}")
    sap_samples = load_sap_manifest(args.sap_manifest, args.text_field)
    if accelerator.is_main_process:
        print(f"Loaded {len(sap_samples)} samples")

    # Build LibriTTS reference pool (all processes need this)
    speaker_pool = build_libritts_reference_pool(
        args.libritts_dir,
        min_duration=args.min_ref_duration,
        max_duration=args.max_ref_duration,
        samples_per_speaker=args.samples_per_speaker,
    )

    if not speaker_pool:
        raise ValueError("No valid LibriTTS references found!")

    # Load vocoder
    if accelerator.is_main_process:
        print("Loading vocoder...")
    if args.vocoder_local_path:
        vocoder_local_path = args.vocoder_local_path
    elif args.vocoder_name == "vocos":
        vocoder_local_path = "../checkpoints/vocos-mel-24khz"
    else:
        vocoder_local_path = "../checkpoints/bigvgan_v2_24khz_100band_256x"

    vocoder = load_vocoder(
        vocoder_name=args.vocoder_name,
        is_local=args.load_vocoder_from_local,
        local_path=vocoder_local_path,
        device=device,
    )

    # Load TTS model (using CFM directly like eval_infer_batch.py)
    if accelerator.is_main_process:
        print("Loading TTS model...")
    if args.model_cfg:
        model_cfg = OmegaConf.load(args.model_cfg)
    else:
        model_cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{args.model}.yaml")))

    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch

    # Get model config parameters
    dataset_name = model_cfg.datasets.name
    tokenizer = model_cfg.model.tokenizer
    mel_spec_type = model_cfg.model.mel_spec.mel_spec_type
    target_sample_rate = model_cfg.model.mel_spec.target_sample_rate
    n_mel_channels = model_cfg.model.mel_spec.n_mel_channels
    hop_length = model_cfg.model.mel_spec.hop_length
    win_length = model_cfg.model.mel_spec.win_length
    n_fft = model_cfg.model.mel_spec.n_fft

    # Get tokenizer
    vocab_char_map, vocab_size = (get_tokenizer(args.vocab_file, "custom") if args.vocab_file
                                  else get_tokenizer(dataset_name, tokenizer))

    # Build model
    model = CFM(
        transformer=model_cls(**model_arc, text_num_embeds=vocab_size, mel_dim=n_mel_channels),
        mel_spec_kwargs=dict(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mel_channels=n_mel_channels,
            target_sample_rate=target_sample_rate,
            mel_spec_type=mel_spec_type,
        ),
        odeint_kwargs=dict(
            method=args.ode_method,
        ),
        vocab_char_map=vocab_char_map,
    ).to(device)

    # Handle checkpoint
    if args.ckpt_file:
        ckpt_file = args.ckpt_file
    else:
        from cached_path import cached_path
        repo_name, ckpt_step, ckpt_type = "F5-TTS", 1250000, "safetensors"
        if args.model == "F5TTS_Base":
            if args.vocoder_name == "vocos":
                ckpt_step = 1200000
            elif args.vocoder_name == "bigvgan":
                ckpt_type = "pt"
        elif args.model == "E2TTS_Base":
            repo_name = "E2-TTS"
            ckpt_step = 1200000
        ckpt_file = str(cached_path(f"hf://SWivid/{repo_name}/{args.model}/model_{ckpt_step}.{ckpt_type}"))

    # Load checkpoint
    dtype = torch.float32 if mel_spec_type == "bigvgan" else None
    model = load_checkpoint(model, ckpt_file, device, dtype=dtype, use_ema=True)

    for sample in sap_samples:
        for value in (sample["id"], sample["speaker"]):
            if not value or Path(value).name != value or value in (".", ".."):
                raise ValueError(f"Invalid manifest identifier: {value!r}")
    if len({sample["id"] for sample in sap_samples}) != len(sap_samples):
        raise ValueError("Duplicate utterance identifier in the input manifest")
    samples_to_process = sap_samples

    # Each process writes to its own metadata file to avoid conflicts
    metadata_path = output_dir / f"stage1_metadata_rank{accelerator.process_index}.jsonl"

    # Process samples split across GPUs
    if accelerator.is_main_process:
        print("Starting Stage 1 TTS synthesis...")

    accelerator.wait_for_everyone()

    with accelerator.split_between_processes(samples_to_process) as local_samples:
        # Convert to list to get length for tqdm
        local_samples = list(local_samples)

        with open(metadata_path, "a") as meta_file:
            pbar = tqdm(
                local_samples,
                total=len(local_samples),
                desc=f"Rank {accelerator.process_index}/{accelerator.num_processes}",
                disable=not accelerator.is_local_main_process,
            )
            for sample in pbar:
                sap_id = sample["id"]
                speaker = sample["speaker"]

                # Determine output path
                if args.organize_by_speaker:
                    speaker_dir = wavs_dir / speaker
                    speaker_dir.mkdir(parents=True, exist_ok=True)
                    output_path = speaker_dir / f"{sap_id}.wav"
                else:
                    output_path = wavs_dir / f"{sap_id}.wav"


                # Sample a random LibriTTS reference (excluding previously failed speakers)
                exclude_speakers = sample.get("exclude_libritts_speakers", [])
                libritts_speaker, libritts_ref = sample_libritts_reference(
                    speaker_pool, exclude_speakers=exclude_speakers
                )

                # Generate text (from SAP transcript)
                gen_text = sample["text"]

                if not gen_text.strip():
                    continue

                # Prepare inference inputs
                try:
                    ref_mel, ref_mel_len, total_mel_len, final_text, ref_rms = prepare_inference_input(
                        ref_audio_path=libritts_ref["audio_path"],
                        ref_text=libritts_ref["text"],
                        gen_text=gen_text,
                        model=model,
                        target_sample_rate=target_sample_rate,
                        n_mel_channels=n_mel_channels,
                        hop_length=hop_length,
                        mel_spec_type=mel_spec_type,
                        target_rms=args.target_rms,
                        speed=args.speed,
                        device=device,
                    )
                except Exception as e:
                    if accelerator.is_main_process:
                        print(f"Warning: Failed to prepare input for {sap_id}: {e}")
                    continue

                # Run inference with model.sample() directly (no internal tqdm)
                try:
                    with torch.inference_mode():
                        # Prepare tensors
                        ref_mel_tensor = ref_mel.unsqueeze(0).to(device)  # (1, T, n_mel)
                        ref_mel_lens = torch.tensor([ref_mel_len], dtype=torch.long, device=device)
                        total_mel_lens = torch.tensor([total_mel_len], dtype=torch.long, device=device)

                        # Generate
                        generated, _ = model.sample(
                            cond=ref_mel_tensor,
                            text=[final_text],
                            duration=total_mel_lens,
                            lens=ref_mel_lens,
                            steps=args.nfe_step,
                            cfg_strength=args.cfg_strength,
                            sway_sampling_coef=args.sway_sampling_coef,
                            no_ref_audio=False,
                            seed=args.seed,
                        )

                        # Extract generated portion (after reference)
                        gen_mel = generated[0, ref_mel_len:total_mel_len, :].unsqueeze(0)  # (1, T_gen, n_mel)
                        gen_mel_spec = gen_mel.permute(0, 2, 1).to(torch.float32)  # (1, n_mel, T_gen)

                        # Vocoder
                        if mel_spec_type == "vocos":
                            generated_wave = vocoder.decode(gen_mel_spec).cpu()
                        elif mel_spec_type == "bigvgan":
                            generated_wave = vocoder(gen_mel_spec).squeeze(0).cpu()

                        # RMS normalization
                        if ref_rms < args.target_rms:
                            generated_wave = generated_wave * ref_rms / args.target_rms

                        # Convert to numpy
                        audio_segment = generated_wave.squeeze().numpy()

                except Exception as e:
                    if accelerator.is_main_process:
                        print(f"Warning: Inference failed for {sap_id}: {e}")
                    continue

                # Save generated audio
                torchaudio.save(str(output_path), torch.tensor(audio_segment).unsqueeze(0), target_sample_rate)

                # Log metadata
                # Track all excluded speakers (previous + current) for potential future retries
                all_excluded = list(set(exclude_speakers + [libritts_speaker]))
                metadata_entry = {
                    "sap_id": sap_id,
                    "sap_speaker": sample["speaker"],
                    "sap_etiology": sample["etiology"],
                    "sap_audio_path": sample["audio_filepath"],
                    "sap_duration": sample["duration"],
                    "text": gen_text,
                    "libritts_speaker": libritts_speaker,
                    "libritts_ref_audio": libritts_ref["audio_path"],
                    "libritts_ref_text": libritts_ref["text"],
                    "exclude_libritts_speakers": all_excluded,  # Accumulated exclusion list
                    "output_path": str(output_path),
                    "output_sample_rate": target_sample_rate,
                }
                meta_file.write(json.dumps(metadata_entry) + "\n")
                meta_file.flush()

    # Synchronize all processes
    accelerator.wait_for_everyone()

    # Merge metadata files (main process only)
    if accelerator.is_main_process:
        merged_metadata_path = output_dir / "stage1_metadata.jsonl"
        with open(merged_metadata_path, "w") as outfile:
            for rank_file in sorted(output_dir.glob("stage1_metadata_rank*.jsonl")):
                with open(rank_file, "r") as infile:
                    for line in infile:
                        outfile.write(line)

        # Optionally remove per-rank files
        # for rank_file in output_dir.glob("stage1_metadata_rank*.jsonl"):
        #     rank_file.unlink()

        print(f"\nStage 1 complete!")
        print(f"Generated audio saved to: {wavs_dir}")
        print(f"Metadata saved to: {merged_metadata_path}")


if __name__ == "__main__":
    main()
