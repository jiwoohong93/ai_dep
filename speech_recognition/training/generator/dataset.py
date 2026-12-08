"""
Dataset module for Dysarthric Speech Reconstruction

Loads paired (dysarthric, healthy) audio from stage2_passed.jsonl manifest.
Concatenates as [dysarthric_mel || healthy_mel] for F5-TTS style training.
"""

import json
import math
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import default

from f5_tts.dysarthric_reconstruction.content import WHISPER_SR, content_enabled, whisper_features_from_waves


def spec_augment(mel: torch.Tensor, n_freq: int = 2, n_time: int = 2,
                 freq_mask: int = 15, time_frac: float = 0.08) -> torch.Tensor:
    """Zero out random freq/time bands of a (n_mel, T) mel — applied to the
    dysarthric *cond* prefix only, at train time, to weaken the model's ability
    to copy the prefix acoustics and push realization onto the f(X) content
    channel. f(X) reads the raw 16 kHz waveform, so this leaves content intact.
    Time masks are proportional to the prefix length; zeroing matches how F5
    represents a dropped audio cond."""
    mel = mel.clone()
    n_mel, T = mel.shape
    for _ in range(n_freq):
        f = random.randint(0, freq_mask)
        if f > 0:
            f0 = random.randint(0, max(0, n_mel - f))
            mel[f0:f0 + f, :] = 0.0
    t_max = max(1, int(time_frac * T))
    for _ in range(n_time):
        t = random.randint(0, t_max)
        if t > 0:
            t0 = random.randint(0, max(0, T - t))
            mel[:, t0:t0 + t] = 0.0
    return mel


class DysarthricReconstructionDataset(Dataset):
    """
    Dataset for dysarthric-to-healthy speech reconstruction.

    Loads paired samples from stage2_passed.jsonl:
    - Dysarthric audio: original SAP recording
    - Healthy audio: Stage 2 VC output (clean intelligibility + speaker identity)

    Returns concatenated mel: [dysarthric_mel || healthy_mel]
    """

    def __init__(
        self,
        manifest_path: str,
        sap_audio_dir: str,
        stage2_output_dir: str = None,  # Base dir for stage2 outputs if paths are relative
        target_sample_rate: int = 24_000,
        hop_length: int = 256,
        n_mel_channels: int = 100,
        n_fft: int = 1024,
        win_length: int = 1024,
        mel_spec_type: str = "vocos",
        mel_spec_module: Optional[nn.Module] = None,
        min_duration: float = 0.3,
        max_duration: float = 15.0,  # per-utterance, not concatenated
        use_text: bool = True,
        text_field: str = "text",  # which text field to use from manifest
        utility_weights_path: str = None,
        utility_mode: str = "uniform",
        utility_weight_default: float = 1.0,
        specaugment: bool = False,  # mask the dysarthric cond prefix (train only)
        spec_n_freq: int = 2,
        spec_n_time: int = 2,
        spec_freq_mask: int = 15,
        spec_time_frac: float = 0.08,
    ):
        super().__init__()

        self.sap_audio_dir = Path(sap_audio_dir)
        self.stage2_output_dir = Path(stage2_output_dir) if stage2_output_dir else None
        self.target_sample_rate = target_sample_rate
        self.hop_length = hop_length
        self.use_text = use_text
        self.text_field = text_field
        if utility_mode not in {"uniform", "weighted"}:
            raise ValueError(f"utility_mode must be uniform/weighted, got {utility_mode}")
        if utility_weight_default <= 0:
            raise ValueError("utility_weight_default must be positive")
        self.utility_mode = utility_mode
        self.utility_weight_default = float(utility_weight_default)
        self.utility_weights = self._load_utility_weights(utility_weights_path)
        if self.utility_mode == "weighted" and not self.utility_weights:
            raise ValueError("utility_mode='weighted' requires a non-empty utility weight file")
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.specaugment = specaugment
        self.spec_n_freq = spec_n_freq
        self.spec_n_time = spec_n_time
        self.spec_freq_mask = spec_freq_mask
        self.spec_time_frac = spec_time_frac

        # Mel spectrogram extractor
        self.mel_spectrogram = default(
            mel_spec_module,
            MelSpec(
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                n_mel_channels=n_mel_channels,
                target_sample_rate=target_sample_rate,
                mel_spec_type=mel_spec_type,
            ),
        )

        # Load manifest
        self.samples = self._load_manifest(manifest_path)
        print(f"DysarthricReconstructionDataset: Loaded {len(self.samples)} valid samples")

    def _load_utility_weights(self, path: str | None) -> dict[str, dict]:
        if path is None:
            return {}

        weights: dict[str, dict] = {}
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_id = str(row.get("id", row.get("sap_id", ""))).strip()
                if not sample_id:
                    raise ValueError(f"{path}:{line_no}: missing id/sap_id")
                weight = float(row.get("weight", row.get("utility_weight", float("nan"))))
                if not math.isfinite(weight) or weight <= 0:
                    raise ValueError(f"{path}:{line_no}: invalid weight {weight!r}")
                if sample_id in weights:
                    raise ValueError(f"{path}:{line_no}: duplicate id {sample_id!r}")
                weights[sample_id] = {
                    "weight": weight,
                    "benefit": float(row.get("benefit", 0.0)),
                    "source_wer": float(row.get("source_wer", float("nan"))),
                    "target_wer": float(row.get("target_wer", float("nan"))),
                }

        print(f"Loaded utility weights for {len(weights)} samples from {path}")
        return weights

    def _resolve_path(self, path_str: str, base_dir: Path = None) -> Path:
        """Resolve a path, making it absolute if needed."""
        path = Path(path_str)
        if path.is_absolute():
            return path
        if base_dir is not None:
            return base_dir / path
        return path

    def _load_manifest(self, manifest_path: str) -> list:
        """Load and filter samples from JSONL manifest."""
        samples = []
        skipped = {"missing_file": 0, "duration": 0, "error": 0}

        with open(manifest_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    skipped["error"] += 1
                    continue

                # Get paths
                # Stage 2 output path (healthy reconstruction) - may be relative
                healthy_path_str = entry.get("output_path", "")
                healthy_path = self._resolve_path(healthy_path_str, self.stage2_output_dir)

                # Dysarthric audio path - try multiple fields
                dysarthric_path = None
                if "sap_audio_path" in entry:
                    dysarthric_path = self._resolve_path(entry["sap_audio_path"], self.sap_audio_dir)
                elif "ref_audio_path" in entry:
                    # ref_audio_path is usually absolute
                    dysarthric_path = self._resolve_path(entry["ref_audio_path"])

                if dysarthric_path is None or not dysarthric_path.exists():
                    skipped["missing_file"] += 1
                    continue

                if not healthy_path.exists():
                    skipped["missing_file"] += 1
                    continue

                # Get duration - try sap_duration first, then duration
                duration = entry.get("sap_duration", entry.get("duration", None))
                if duration is None:
                    # Estimate from file if not in manifest
                    try:
                        info = torchaudio.info(str(healthy_path))
                        duration = info.num_frames / info.sample_rate
                    except:
                        skipped["error"] += 1
                        continue

                if not (self.min_duration <= duration <= self.max_duration):
                    skipped["duration"] += 1
                    continue

                # Get text and optional sample-level utility weight.
                text = entry.get(self.text_field, entry.get("text", ""))
                sap_id = str(entry.get("sap_id", entry.get("id", Path(healthy_path).stem)))
                utility_row = self.utility_weights.get(sap_id)
                if self.utility_mode == "weighted" and utility_row is None:
                    raise KeyError(
                        f"No utility weight for valid training sample {sap_id!r}. "
                        "Regenerate the weight file from the same manifest/filtering setup."
                    )
                utility_row = utility_row or {}
                utility_weight = (
                    float(utility_row.get("weight", self.utility_weight_default))
                    if self.utility_mode == "weighted"
                    else 1.0
                )

                samples.append({
                    "sap_id": sap_id,
                    "speaker": entry.get("sap_speaker", entry.get("speaker", "unknown")),
                    "etiology": entry.get("sap_etiology", entry.get("etiology", "unknown")),
                    "dysarthric_path": str(dysarthric_path),
                    "healthy_path": str(healthy_path),
                    "duration": duration,
                    "text": text,
                    "utility_weight": utility_weight,
                    "utility_benefit": float(utility_row.get("benefit", 0.0)),
                    "utility_source_wer": float(utility_row.get("source_wer", float("nan"))),
                    "utility_target_wer": float(utility_row.get("target_wer", float("nan"))),
                })

        print(f"  Skipped: {skipped}")
        return samples

    def get_frame_len(self, index: int) -> float:
        """Get total frame length (dysarthric + healthy) for dynamic batching."""
        sample = self.samples[index]
        # Approximate: both have similar duration, so ~2x single duration
        return sample["duration"] * 2 * self.target_sample_rate / self.hop_length

    def __len__(self) -> int:
        return len(self.samples)

    def _load_audio(self, path: str) -> torch.Tensor:
        """Load and preprocess audio to target sample rate."""
        audio, sr = torchaudio.load(path)

        # Mono
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)

        # Resample
        if sr != self.target_sample_rate:
            audio = torchaudio.transforms.Resample(sr, self.target_sample_rate)(audio)

        return audio

    def _load_audio_16k(self, path: str) -> torch.Tensor:
        """Load dysarthric audio at 16 kHz (1-D) for the Whisper content encoder."""
        audio, sr = torchaudio.load(path)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if sr != WHISPER_SR:
            audio = torchaudio.transforms.Resample(sr, WHISPER_SR)(audio)
        return audio.squeeze(0)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]

        # Load both audios
        dysarthric_audio = self._load_audio(sample["dysarthric_path"])
        healthy_audio = self._load_audio(sample["healthy_path"])

        # Convert to mel spectrograms (NO padding - keep original lengths)
        dysarthric_mel = self.mel_spectrogram(dysarthric_audio).squeeze(0)  # (n_mel, T_dys)
        if self.specaugment:
            dysarthric_mel = spec_augment(
                dysarthric_mel, self.spec_n_freq, self.spec_n_time,
                self.spec_freq_mask, self.spec_time_frac,
            )
        healthy_mel = self.mel_spectrogram(healthy_audio).squeeze(0)  # (n_mel, T_healthy)

        return {
            "dysarthric_mel": dysarthric_mel,
            "healthy_mel": healthy_mel,
            "dysarthric_wave_16k": self._load_audio_16k(sample["dysarthric_path"]),
            "dysarthric_len": dysarthric_mel.shape[-1],
            "healthy_len": healthy_mel.shape[-1],
            "text": sample["text"] if self.use_text else "",
            "sap_id": sample["sap_id"],
            "speaker": sample["speaker"],
            "etiology": sample["etiology"],
            "utility_weight": sample["utility_weight"],
            "utility_benefit": sample["utility_benefit"],
            "utility_source_wer": sample["utility_source_wer"],
            "utility_target_wer": sample["utility_target_wer"],
        }


def dysarthric_collate_fn(batch: list) -> dict:
    """
    Collate function for dysarthric reconstruction.

    Concatenates [dysarthric_mel || healthy_mel] per sample,
    then pads to max length in batch.

    Returns:
        mel: (B, n_mel, T_max) - concatenated and padded mel
        mel_lengths: (B,) - total length per sample
        dysarthric_lengths: (B,) - dysarthric portion length (boundary for masking)
        healthy_lengths: (B,) - healthy portion length
        text: list of strings
    """
    # Concatenate dysarthric and healthy per sample
    full_mels = []
    for b in batch:
        # (n_mel, T_dys + T_healthy)
        full_mel = torch.cat([b["dysarthric_mel"], b["healthy_mel"]], dim=1)
        full_mels.append(full_mel)

    # Get lengths
    dysarthric_lengths = torch.LongTensor([b["dysarthric_len"] for b in batch])
    healthy_lengths = torch.LongTensor([b["healthy_len"] for b in batch])
    full_lengths = dysarthric_lengths + healthy_lengths

    # Pad to max length in batch
    # Note: batch padding with 0 is fine - these positions are masked out by attention
    max_len = full_lengths.max().item()
    padded_mels = []
    for mel in full_mels:
        if mel.shape[-1] < max_len:
            mel = F.pad(mel, (0, max_len - mel.shape[-1]), value=0)
        padded_mels.append(mel)

    mel_batch = torch.stack(padded_mels, dim=0)  # (B, n_mel, T_max)

    # Collect text
    texts = [b["text"] for b in batch]

    # Metadata (optional, for debugging/analysis)
    metadata = {
        "sap_ids": [b["sap_id"] for b in batch],
        "speakers": [b["speaker"] for b in batch],
        "etiologies": [b["etiology"] for b in batch],
    }

    out = {
        "mel": mel_batch,
        "mel_lengths": full_lengths,
        "dysarthric_lengths": dysarthric_lengths,
        "healthy_lengths": healthy_lengths,
        "text": texts,
        "metadata": metadata,
        "sample_weights": torch.tensor(
            [float(b.get("utility_weight", 1.0)) for b in batch], dtype=torch.float32
        ),
        "utility_benefits": torch.tensor(
            [float(b.get("utility_benefit", 0.0)) for b in batch], dtype=torch.float32
        ),
    }

    # Content features for f(X), computed here so DataLoader workers parallelize it.
    if content_enabled():
        waves = [b["dysarthric_wave_16k"] for b in batch]
        input_features, content_lengths = whisper_features_from_waves(waves)
        out["input_features"] = input_features
        out["content_lengths"] = content_lengths

    return out


# ============================================================================
# Dynamic Batch Sampler (reused from original F5-TTS)
# ============================================================================

class DynamicBatchSampler(Sampler):
    """
    Dynamic batch sampler that groups samples by length for efficient padding.

    Ensures total frames per batch don't exceed threshold.
    """

    def __init__(
        self,
        sampler: Sampler,
        frames_threshold: int,
        max_samples: int = 0,
        random_seed: Optional[int] = None,
        drop_residual: bool = False,
    ):
        self.sampler = sampler
        self.frames_threshold = frames_threshold
        self.max_samples = max_samples
        self.random_seed = random_seed
        self.epoch = 0

        # Pre-compute batches
        indices = []
        data_source = self.sampler.data_source

        for idx in tqdm(sampler, desc="Building dynamic batches..."):
            indices.append((idx, data_source.get_frame_len(idx)))

        # Sort by length for efficient batching
        indices.sort(key=lambda x: x[1])

        # Create batches
        batches = []
        batch = []
        batch_frames = 0

        for idx, frame_len in indices:
            if (batch_frames + frame_len <= self.frames_threshold and
                (max_samples == 0 or len(batch) < max_samples)):
                batch.append(idx)
                batch_frames += frame_len
            else:
                if len(batch) > 0:
                    batches.append(batch)
                if frame_len <= self.frames_threshold:
                    batch = [idx]
                    batch_frames = frame_len
                else:
                    batch = []
                    batch_frames = 0

        if not drop_residual and len(batch) > 0:
            batches.append(batch)

        self.batches = batches
        self.drop_last = True

        print(f"  Created {len(batches)} batches")

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        if self.random_seed is not None:
            g = torch.Generator()
            g.manual_seed(self.random_seed + self.epoch)
            indices = torch.randperm(len(self.batches), generator=g).tolist()
            batches = [self.batches[i] for i in indices]
        else:
            batches = self.batches
        return iter(batches)

    def __len__(self):
        return len(self.batches)


# ============================================================================
# Dataset loading utility
# ============================================================================

def load_dysarthric_dataset(
    manifest_path: str,
    sap_audio_dir: str,
    stage2_output_dir: str = None,
    mel_spec_kwargs: dict = None,
    use_text: bool = True,
    text_field: str = "text",
    utility_weights_path: str = None,
    utility_mode: str = "uniform",
    utility_weight_default: float = 1.0,
    min_duration: float = 0.3,
    max_duration: float = 15.0,
    limit: int = None,
    specaugment: bool = False,
    spec_n_freq: int = 2,
    spec_n_time: int = 2,
    spec_freq_mask: int = 15,
    spec_time_frac: float = 0.08,
) -> DysarthricReconstructionDataset:
    """
    Load dysarthric reconstruction dataset from stage2_passed.jsonl.

    Args:
        manifest_path: Path to stage2_passed.jsonl
        sap_audio_dir: Base directory for SAP audio files
        stage2_output_dir: Base directory for Stage 2 outputs (if paths are relative)
        mel_spec_kwargs: Mel spectrogram configuration
        use_text: Whether to include text conditioning
        text_field: Which text field to use from manifest
        min_duration: Minimum utterance duration
        max_duration: Maximum utterance duration
        limit: Limit to first N samples (for testing)

    Returns:
        DysarthricReconstructionDataset instance
    """
    mel_spec_kwargs = mel_spec_kwargs or {}

    dataset = DysarthricReconstructionDataset(
        manifest_path=manifest_path,
        sap_audio_dir=sap_audio_dir,
        stage2_output_dir=stage2_output_dir,
        use_text=use_text,
        text_field=text_field,
        utility_weights_path=utility_weights_path,
        utility_mode=utility_mode,
        utility_weight_default=utility_weight_default,
        min_duration=min_duration,
        max_duration=max_duration,
        specaugment=specaugment,
        spec_n_freq=spec_n_freq,
        spec_n_time=spec_n_time,
        spec_freq_mask=spec_freq_mask,
        spec_time_frac=spec_time_frac,
        **mel_spec_kwargs,
    )

    # Limit samples for testing
    if limit is not None and limit > 0:
        dataset.samples = dataset.samples[:limit]
        print(f"Limited dataset to {len(dataset.samples)} samples")

    return dataset
