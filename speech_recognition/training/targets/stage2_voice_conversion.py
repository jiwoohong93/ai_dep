"""
Stage 2: Zero-shot Voice Conversion using EZ-VC

Converts Stage 1 TTS outputs (clean pronunciation, wrong speaker) into
dysarthric speaker's voice while preserving intelligibility.

Input: stage1_passed.jsonl from QC
Output: Synthetic "healthy" speech with dysarthric speaker identity
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from accelerate import Accelerator
from tqdm import tqdm


from cached_path import cached_path
from hydra.utils import get_class
from omegaconf import OmegaConf

from f5_tts.infer.utils_infer import (
    infer_process,
    load_model,
    load_vocoder,
)
from f5_tts.infer.utils_xeus import ApplyKmeans, load_xeus_model, extract_units


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 2: Voice Conversion using EZ-VC"
    )

    # Input/Output paths
    parser.add_argument(
        "--stage1_manifest",
        type=str,
        required=True,
        help="Path to stage1_passed.jsonl from QC",
    )
    parser.add_argument(
        "--stage1_output_dir",
        type=str,
        default=None,
        help="Override Stage 1 output directory (if paths in manifest are relative/wrong)",
    )
    parser.add_argument(
        "--sap_audio_dir",
        type=str,
        required=True,
        help="Base directory containing SAP audio files (parent of 'processed/')",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save converted audio and metadata",
    )

    # EZ-VC Model configuration
    parser.add_argument(
        "--ezvc_config",
        type=str,
        default=None,
        help="Path to EZ-VC model config .yaml (default: installed EZ-VC config)",
    )
    parser.add_argument(
        "--ezvc_ckpt",
        type=str,
        default=None,
        help="Path to EZ-VC checkpoint (default: download from HF)",
    )
    parser.add_argument(
        "--vocab_file",
        type=str,
        default=None,
        help="Path to vocab file (default: download from HF)",
    )

    # Vocoder configuration
    parser.add_argument(
        "--vocoder_name",
        type=str,
        default="bigvgan",
        choices=["bigvgan"],
        help="Vocoder to use (EZ-VC uses bigvgan 16kHz)",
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
        help="Load vocoder from local path",
    )

    # Inference parameters
    parser.add_argument(
        "--nfe_step",
        type=int,
        default=32,
        help="Number of function evaluations (denoising steps)",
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

    # Reference audio selection
    parser.add_argument(
        "--ref_selection",
        type=str,
        default="same_utterance",
        choices=["same_utterance", "random_same_speaker", "longest_same_speaker"],
        help="How to select reference audio for speaker identity",
    )
    parser.add_argument(
        "--min_ref_duration",
        type=float,
        default=3.0,
        help="Minimum reference audio duration (for random/longest selection)",
    )
    parser.add_argument(
        "--max_ref_duration",
        type=float,
        default=15.0,
        help="Maximum reference audio duration",
    )

    # Processing options
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run inference on (default: auto-detect)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--organize_by_speaker",
        action="store_true",
        default=True,
        help="Organize outputs in speaker subdirectories",
    )

    return parser.parse_args()


def load_stage1_manifest(manifest_path: str) -> list[dict]:
    """Load Stage 1 passed samples manifest."""
    samples = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


def build_speaker_audio_pool(
    samples: list[dict],
    sap_audio_dir: str,
    min_duration: float = 3.0,
    max_duration: float = 15.0,
) -> dict[str, list[dict]]:
    """
    Build a pool of audio files per dysarthric speaker for reference selection.

    Returns:
        Dict mapping speaker_id -> list of {audio_path, duration}
    """
    speaker_pool = {}
    sap_base = Path(sap_audio_dir)

    for sample in samples:
        speaker = sample["sap_speaker"]
        audio_rel_path = sample["sap_audio_path"]
        duration = sample["sap_duration"]

        # Filter by duration
        if duration < min_duration or duration > max_duration:
            continue

        audio_path = sap_base / audio_rel_path
        if not audio_path.exists():
            continue

        if speaker not in speaker_pool:
            speaker_pool[speaker] = []

        speaker_pool[speaker].append({
            "audio_path": str(audio_path),
            "duration": duration,
            "sap_id": sample["sap_id"],
        })

    return speaker_pool


def select_reference_audio(
    sample: dict,
    speaker_pool: dict[str, list[dict]],
    sap_audio_dir: str,
    selection_method: str,
) -> str:
    """
    Select reference audio for speaker identity.

    Args:
        sample: Current sample being processed
        speaker_pool: Pool of audio files per speaker
        sap_audio_dir: Base SAP audio directory
        selection_method: "same_utterance", "random_same_speaker", or "longest_same_speaker"

    Returns:
        Path to reference audio
    """
    speaker = sample["sap_speaker"]
    sap_base = Path(sap_audio_dir)

    if selection_method == "same_utterance":
        # Use the original dysarthric audio as reference
        return str(sap_base / sample["sap_audio_path"])

    elif selection_method == "random_same_speaker":
        # Random sample from same speaker (excluding current utterance)
        if speaker not in speaker_pool:
            # Fallback to same utterance
            return str(sap_base / sample["sap_audio_path"])

        candidates = [
            s for s in speaker_pool[speaker]
            if s["sap_id"] != sample["sap_id"]
        ]
        if not candidates:
            return str(sap_base / sample["sap_audio_path"])

        selected = random.choice(candidates)
        return selected["audio_path"]

    elif selection_method == "longest_same_speaker":
        # Longest utterance from same speaker
        if speaker not in speaker_pool:
            return str(sap_base / sample["sap_audio_path"])

        candidates = speaker_pool[speaker]
        if not candidates:
            return str(sap_base / sample["sap_audio_path"])

        longest = max(candidates, key=lambda x: x["duration"])
        return longest["audio_path"]

    else:
        raise ValueError(f"Unknown selection method: {selection_method}")


def main():
    args = parse_args()

    # Initialize accelerator for multi-GPU support
    accelerator = Accelerator()
    device = str(accelerator.device)

    # Override device if explicitly specified
    if args.device:
        device = args.device

    # Set random seed (offset by process index for different sampling across GPUs)
    seed = args.seed + accelerator.process_index
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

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

    # Load Stage 1 manifest
    if accelerator.is_main_process:
        print(f"Loading Stage 1 manifest from {args.stage1_manifest}")
    samples = load_stage1_manifest(args.stage1_manifest)
    if accelerator.is_main_process:
        print(f"Loaded {len(samples)} samples")

    # Build speaker audio pool (for reference selection)
    if args.ref_selection != "same_utterance":
        if accelerator.is_main_process:
            print("Building speaker audio pool for reference selection...")
        speaker_pool = build_speaker_audio_pool(
            samples,
            args.sap_audio_dir,
            min_duration=args.min_ref_duration,
            max_duration=args.max_ref_duration,
        )
        if accelerator.is_main_process:
            print(f"Found {len(speaker_pool)} speakers")
    else:
        speaker_pool = {}

    # Load XEUS model for unit extraction
    if accelerator.is_main_process:
        print("Loading XEUS model...")
    xeus_model = load_xeus_model(device).eval()
    apply_kmeans = ApplyKmeans(device)

    # Load vocoder
    if accelerator.is_main_process:
        print("Loading vocoder...")
    if args.vocoder_local_path:
        vocoder_local_path = args.vocoder_local_path
    else:
        vocoder_local_path = "../checkpoints/bigvgan_v2_16khz"

    vocoder = load_vocoder(
        vocoder_name=args.vocoder_name,
        is_local=args.load_vocoder_from_local,
        local_path=vocoder_local_path,
        device=device,
    )

    # Load EZ-VC model
    if accelerator.is_main_process:
        print("Loading EZ-VC model...")

    # Get config
    if args.ezvc_config:
        model_cfg = OmegaConf.load(args.ezvc_config)
    else:
        from importlib.resources import files
        config_path = files("f5_tts").joinpath("configs/F5TTS_Base_EZ-VC.yaml")
        model_cfg = OmegaConf.load(str(config_path))

    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch

    # Get checkpoint
    if args.ezvc_ckpt:
        ckpt_file = args.ezvc_ckpt
    else:
        ckpt_file = str(cached_path("hf://SPRINGLab/EZ-VC/model_2700000.safetensors"))

    # Get vocab
    if args.vocab_file:
        vocab_file = args.vocab_file
    else:
        vocab_file = str(cached_path("hf://SPRINGLab/EZ-VC/vocab.txt"))

    ema_model = load_model(
        model_cls,
        model_arc,
        ckpt_file,
        mel_spec_type=args.vocoder_name,
        vocab_file=vocab_file,
        device=device,
    )

    for sample in samples:
        for value in (sample["sap_id"], sample["sap_speaker"]):
            if not value or Path(value).name != value or value in (".", ".."):
                raise ValueError(f"Invalid manifest identifier: {value!r}")
    if len({sample["sap_id"] for sample in samples}) != len(samples):
        raise ValueError("Duplicate utterance identifier in the input manifest")
    samples_to_process = samples

    # Each process writes to its own metadata file to avoid conflicts
    metadata_path = output_dir / f"stage2_metadata_rank{accelerator.process_index}.jsonl"

    # Process samples
    if accelerator.is_main_process:
        print("Starting Stage 2 Voice Conversion...")

    accelerator.wait_for_everyone()
    sap_base = Path(args.sap_audio_dir)

    # Counters for debugging
    counters = {
        "processed": 0,
        "skipped_existing": 0,
        "stage1_not_found": 0,
        "ref_not_found": 0,
        "unit_extraction_failed": 0,
        "empty_units": 0,
        "inference_failed": 0,
    }

    with accelerator.split_between_processes(samples_to_process) as local_samples:
        local_samples = list(local_samples)

        with open(metadata_path, "a") as meta_file:
            pbar = tqdm(
                local_samples,
                desc=f"Rank {accelerator.process_index}/{accelerator.num_processes}",
                disable=not accelerator.is_local_main_process,
            )
            for sample in pbar:
                sap_id = sample["sap_id"]
                speaker = sample["sap_speaker"]

                # Determine output path
                if args.organize_by_speaker:
                    speaker_dir = wavs_dir / speaker
                    speaker_dir.mkdir(parents=True, exist_ok=True)
                    output_path = speaker_dir / f"{sap_id}.wav"
                else:
                    output_path = wavs_dir / f"{sap_id}.wav"


                # Get Stage 1 TTS output path (source audio for content)
                stage1_audio_path = sample["output_path"]

                # Remap Stage 1 path if override directory provided
                if args.stage1_output_dir:
                    # Extract just the filename or relative path
                    stage1_path = Path(stage1_audio_path)
                    # Try to find the file in the override directory
                    # Handle both flat and speaker-organized structures
                    possible_paths = [
                        Path(args.stage1_output_dir) / "wavs" / sample["sap_speaker"] / f"{sap_id}.wav",
                        Path(args.stage1_output_dir) / "wavs" / f"{sap_id}.wav",
                        Path(args.stage1_output_dir) / sample["sap_speaker"] / f"{sap_id}.wav",
                        Path(args.stage1_output_dir) / f"{sap_id}.wav",
                        Path(args.stage1_output_dir) / stage1_path.name,
                    ]
                    stage1_audio_path = None
                    for p in possible_paths:
                        if p.exists():
                            stage1_audio_path = str(p)
                            break

                    if stage1_audio_path is None:
                        counters["stage1_not_found"] += 1
                        if counters["stage1_not_found"] <= 3:
                            print(f"[Rank {accelerator.process_index}] Stage 1 not found in override dir. Tried: {possible_paths[0]}")
                        continue
                elif not Path(stage1_audio_path).exists():
                    counters["stage1_not_found"] += 1
                    if counters["stage1_not_found"] <= 3:
                        print(f"[Rank {accelerator.process_index}] Stage 1 not found: {stage1_audio_path}")
                    continue

                # Select reference audio (for speaker identity)
                ref_audio_path = select_reference_audio(
                    sample,
                    speaker_pool,
                    args.sap_audio_dir,
                    args.ref_selection,
                )

                if not Path(ref_audio_path).exists():
                    counters["ref_not_found"] += 1
                    if counters["ref_not_found"] <= 3:
                        print(f"[Rank {accelerator.process_index}] Ref audio not found: {ref_audio_path}")
                    continue

                # Extract units from both audios
                try:
                    # Reference: dysarthric speaker's audio → for speaker identity
                    ref_units = extract_units(ref_audio_path, xeus_model, apply_kmeans, device)

                    # Source: Stage 1 TTS output → for content/pronunciation
                    src_units = extract_units(stage1_audio_path, xeus_model, apply_kmeans, device)
                except Exception as e:
                    counters["unit_extraction_failed"] += 1
                    if counters["unit_extraction_failed"] <= 3:
                        print(f"[Rank {accelerator.process_index}] Unit extraction failed: {e}")
                    continue

                if not ref_units or not src_units:
                    counters["empty_units"] += 1
                    continue

                # Run EZ-VC inference
                try:
                    audio_segment, final_sample_rate, _ = infer_process(
                        ref_audio_path,
                        ref_units,      # Reference units (speaker identity)
                        src_units,      # Source units (content to generate)
                        ema_model,
                        vocoder,
                        mel_spec_type=args.vocoder_name,
                        target_rms=args.target_rms,
                        cross_fade_duration=args.cross_fade_duration,
                        nfe_step=args.nfe_step,
                        cfg_strength=args.cfg_strength,
                        sway_sampling_coef=args.sway_sampling_coef,
                        speed=args.speed,
                        fix_duration=args.fix_duration,
                        device=device,
                    )
                except Exception as e:
                    counters["inference_failed"] += 1
                    if counters["inference_failed"] <= 3:
                        print(f"[Rank {accelerator.process_index}] Inference failed: {e}")
                    continue

                # Save generated audio
                sf.write(str(output_path), audio_segment, final_sample_rate)
                counters["processed"] += 1

                # Log metadata
                metadata_entry = {
                    "sap_id": sap_id,
                    "sap_speaker": speaker,
                    "sap_etiology": sample["sap_etiology"],
                    "sap_audio_path": sample["sap_audio_path"],
                    "sap_duration": sample["sap_duration"],
                    "text": sample["text"],
                    "stage1_output_path": stage1_audio_path,
                    "ref_audio_path": ref_audio_path,
                    "ref_selection_method": args.ref_selection,
                    "output_path": str(output_path),
                    "output_sample_rate": final_sample_rate,
                }
                meta_file.write(json.dumps(metadata_entry) + "\n")
                meta_file.flush()

    # Print counters
    print(f"\n[Rank {accelerator.process_index}] Processing summary:")
    for key, value in counters.items():
        print(f"  {key}: {value}")

    # Synchronize all processes
    accelerator.wait_for_everyone()

    # Merge metadata files (main process only)
    if accelerator.is_main_process:
        merged_metadata_path = output_dir / "stage2_metadata.jsonl"
        with open(merged_metadata_path, "w") as outfile:
            for rank_file in sorted(output_dir.glob("stage2_metadata_rank*.jsonl")):
                with open(rank_file, "r") as infile:
                    for line in infile:
                        outfile.write(line)

        print(f"\nStage 2 complete!")
        print(f"Converted audio saved to: {wavs_dir}")
        print(f"Metadata saved to: {merged_metadata_path}")


if __name__ == "__main__":
    main()
