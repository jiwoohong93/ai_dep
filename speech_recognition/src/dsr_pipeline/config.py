"""Portable JSON configuration. All local paths resolve beside the config."""
from __future__ import annotations

import json
import math
from pathlib import Path

POLICY_VERSION = "icassp_single_u0_deployment_2026_10_29"
DEFAULTS = {
    "schema_version": 1,
    "policy_version": POLICY_VERSION,
    "mode": "selective",
    "decision_arithmetic": "legacy_float",
    "audit_asr": "openai/whisper-large-v3",
    "vocoder": "charactr/vocos-mel-24khz",
    "cfg_type": "both", "cfg_strength": 3.5,
    "steps": 32, "sway": -1.0, "seed": 0,
    "pre_threshold": 1/6, "post_threshold": 0.125,
    "min_reconstruction_seconds": 0.3, "max_reconstruction_seconds": 15.0,
    "max_total_frames": 4096, "device": "cuda:0",
    "front_dtype": "float32", "audit_dtype": "float16",
    "candidate_storage": "PCM_16",
}
LOCAL_FIELDS = ("checkpoint", "training_config", "duration_predictor", "vocab_path", "front_asr")
HF_FIELDS = ("audit_asr", "vocoder")


def load_config(path):
    path = Path(path).expanduser().resolve()
    supplied = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(supplied, dict):
        raise ValueError("Configuration must be a JSON object")
    config = {**DEFAULTS, **supplied}
    for key in LOCAL_FIELDS:
        if config.get(key):
            value = Path(config[key]).expanduser()
            config[key] = str((path.parent / value).resolve() if not value.is_absolute() else value.resolve())
    for key in HF_FIELDS:
        value = str(config[key])
        candidate = Path(value).expanduser()
        if candidate.is_absolute() or value.startswith((".", "~")) or (path.parent / candidate).exists():
            config[key] = str((path.parent / candidate).resolve() if not candidate.is_absolute() else candidate.resolve())
    return config


resolve_config_file = load_config


def _positive_integer(config, key):
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} must be a positive integer")


def local_whisper_features(folder, role="Whisper"):
    """Read a local extractor dictionary from a combined or standalone HF export."""
    names = ("processor_config.json", "preprocessor_config.json", "processer_config.json")
    for name in names:
        path = folder / name
        if not path.is_file():
            continue
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"{role}: cannot read {path}: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError(f"{role}: expected a JSON object in {path}")
        if name != "preprocessor_config.json":
            # A processor can store only its class and delegate to the standalone file.
            if "feature_extractor" not in config:
                continue
            config = config["feature_extractor"]
        if not isinstance(config, dict) or not config or "feature_extractor" in config:
            raise ValueError(f"{role}: expected Whisper feature extractor settings in {path}")
        extractor_type = config.get("feature_extractor_type")
        if extractor_type is not None and extractor_type != "WhisperFeatureExtractor":
            raise ValueError(f"{role}: expected WhisperFeatureExtractor in {path}, found {extractor_type}")
        if extractor_type is None and not {"feature_size", "sampling_rate", "hop_length"} & config.keys():
            raise ValueError(f"{role}: no Whisper feature extractor settings in {path}")
        return config
    raise FileNotFoundError(
        f"{role}: missing feature extractor settings in {folder}. "
        "Expected feature_extractor in processor_config.json (or processer_config.json) "
        "or a standalone preprocessor_config.json."
    )


def _check_hf_folder(path, role):
    folder = Path(path)
    if not folder.is_dir():
        raise FileNotFoundError(f"{role}: model directory not found: {folder}")
    for name in ("config.json", "tokenizer_config.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{role}: missing {folder / name}")
    local_whisper_features(folder, role)
    if not ((folder / "tokenizer.json").is_file() or
            ((folder / "vocab.json").is_file() and (folder / "merges.txt").is_file())):
        raise FileNotFoundError(f"{role}: missing Whisper tokenizer vocabulary/merges")
    weights = list(folder.glob("model*.safetensors")) or list(folder.glob("pytorch_model*.bin"))
    if not weights:
        raise FileNotFoundError(f"{role}: weights absent in {folder}; metadata alone is insufficient")
    for index in [*folder.glob("*.safetensors.index.json"), *folder.glob("pytorch_model*.bin.index.json")]:
        mapping = json.loads(index.read_text()).get("weight_map", {})
        if not mapping:
            raise ValueError(f"Empty weight index: {index}")
        for name in set(mapping.values()):
            relative = Path(name)
            # Hugging Face snapshot files can symlink into a sibling blobs/
            # directory. Validate the index path, not the symlink destination.
            if relative.is_absolute() or ".." in relative.parts or not (folder / relative).is_file():
                raise FileNotFoundError(f"Missing or invalid model shard: {name}")


def check_config(config):
    """Validate settings/local asset structure and return the generator config.

    No tensors are loaded and no network call is made. Remote model identifiers
    are accepted but their availability is not established by this function.
    """
    if config.get("schema_version", 1) != 1:
        raise ValueError("Unsupported configuration schema_version")
    if config.get("policy_version") != POLICY_VERSION:
        raise ValueError("Incompatible deployment policy_version")
    mode = config.get("mode", "selective")
    if mode not in {"source", "selective", "always"}:
        raise ValueError(f"Unknown mode: {mode}")
    if config.get("decision_arithmetic", "legacy_float") not in {"legacy_float", "exact_counts"}:
        raise ValueError("decision_arithmetic must be legacy_float or exact_counts")
    if config.get("audit_dtype") not in {"float16", "float32"}:
        raise ValueError("audit_dtype must be float16 or float32")
    audit = str(config.get("audit_asr", ""))
    if not audit:
        raise ValueError("audit_asr is required")
    if Path(audit).is_absolute() or audit.startswith((".", "~")):
        _check_hf_folder(audit, "audit_asr")
    if mode == "source":
        return {}
    if config.get("cfg_type") != "both":
        raise ValueError("The recovered native-text loader uses cfg_type=both")
    if config.get("front_dtype") != "float32":
        raise ValueError("The recovered front ASR and duration path use front_dtype=float32")
    if config.get("candidate_storage") != "PCM_16":
        raise ValueError("The recovered policy audits a PCM_16 WAV round trip")
    for key in ("cfg_strength", "sway", "pre_threshold", "post_threshold",
                "min_reconstruction_seconds", "max_reconstruction_seconds"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if any(config[k] < 0 for k in ("cfg_strength", "pre_threshold", "post_threshold", "min_reconstruction_seconds")):
        raise ValueError("Guidance, thresholds and minimum duration must be nonnegative")
    if config["min_reconstruction_seconds"] > config["max_reconstruction_seconds"]:
        raise ValueError("Minimum duration exceeds maximum duration")
    for key in ("steps", "max_total_frames"):
        _positive_integer(config, key)
    if isinstance(config.get("seed"), bool) or not isinstance(config.get("seed"), int):
        raise ValueError("seed must be an integer")
    for key in ("checkpoint", "training_config", "duration_predictor", "vocab_path"):
        if not config.get(key) or not Path(config[key]).is_file():
            raise FileNotFoundError(f"{key}: {config.get(key, '<not configured>')}")
    _check_hf_folder(config.get("front_asr", ""), "front_asr")
    front = json.loads((Path(config["front_asr"]) / "config.json").read_text())
    for key, expected in {"d_model": 768, "encoder_layers": 12, "decoder_layers": 12, "num_mel_bins": 80}.items():
        if front.get(key) != expected:
            raise ValueError(f"Expected adapted Whisper-small {key}={expected}; found {front.get(key)}")
    cfg = json.loads(Path(config["training_config"]).read_text(encoding="utf-8"))
    if cfg.get("use_text") is not True or cfg.get("use_content") is not False:
        raise ValueError("Expected native-text U0: use_text=true, use_content=false")
    if cfg.get("exp_name") != "F5TTS_v1_Base":
        raise ValueError("Expected F5TTS_v1_Base generator configuration")
    vocab = str(config.get("vocoder", ""))
    if not vocab:
        raise ValueError("vocoder is required")
    if Path(vocab).is_absolute() or vocab.startswith((".", "~")):
        for name in ("config.yaml", "pytorch_model.bin"):
            if not (Path(vocab) / name).is_file():
                raise FileNotFoundError(f"Vocos: missing {Path(vocab) / name}")
    return cfg
