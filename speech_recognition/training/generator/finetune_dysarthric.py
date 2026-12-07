#!/usr/bin/env python3
"""Train the text-guided reconstruction teacher or the uniform U0 continuation."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

# F5-TTS imports - use the package's public API
from f5_tts.model import DiT
from f5_tts.model.utils import get_tokenizer

from f5_tts.dysarthric_reconstruction.cfm import CFM
from f5_tts.dysarthric_reconstruction.content import ContentAdapter, ContentEncoder, set_content_whisper
from dataset import load_dysarthric_dataset
from trainer import Trainer


# ============================================================================
# Default Settings
# ============================================================================

TARGET_SAMPLE_RATE = 24000
N_MEL_CHANNELS = 100
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_FFT = 1024
MEL_SPEC_TYPE = "vocos"  # or "bigvgan"


# ============================================================================
# Argument Parser
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune F5-TTS for Dysarthric Speech Reconstruction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to stage2_passed.jsonl manifest file",
    )
    parser.add_argument(
        "--sap_audio_dir",
        type=str,
        required=True,
        help="Base directory for SAP audio files",
    )
    parser.add_argument(
        "--stage2_output_dir",
        type=str,
        default=None,
        help="Base directory for Stage 2 outputs (if output_path in manifest is relative)",
    )
    parser.add_argument(
        "--text_field",
        type=str,
        default="text",
        help="Which text field to use from manifest",
    )
    parser.add_argument(
        "--use_text",
        action="store_true",
        default=True,
        help="Use text conditioning (default: True)",
    )
    parser.add_argument(
        "--no_text",
        dest="use_text",
        action="store_false",
        help="Disable text conditioning (acoustic-only)",
    )
    # Soft-content conditioning: f(X) replaces text (the recommended path)
    parser.add_argument(
        "--use_content",
        action="store_true",
        default=True,
        help="Condition on f(X) content features instead of text (default: True)",
    )
    parser.add_argument(
        "--no_content",
        dest="use_content",
        action="store_false",
        help="Disable content conditioning (fall back to --use_text / acoustic-only)",
    )
    parser.add_argument(
        "--content_encoder",
        type=str,
        default=None,
        help="Path to fine-tuned Whisper content encoder (from train_content_encoder.py)",
    )
    parser.add_argument(
        "--whisper_name",
        type=str,
        default="openai/whisper-small",
        help="Base Whisper id for the feature extractor (must match content encoder mels)",
    )
    parser.add_argument(
        "--content_projector",
        type=str,
        default="linear",
        choices=["linear", "mlp", "conv"],
        help="Whisper-to-F5 adapter: direct linear, MLP, or MLP plus fresh ConvNeXt",
    )
    parser.add_argument(
        "--content_bottleneck_dim",
        type=int,
        default=512,
        help="Hidden width for --content_projector mlp/conv (ignored for linear)",
    )
    parser.add_argument(
        "--content_conv_layers",
        type=int,
        default=0,
        help="Fresh ConvNeXt layers; only used with --content_projector conv",
    )
    parser.add_argument(
        "--unfreeze_content",
        action="store_true",
        help="Fine-tune the Whisper encoder jointly (default: frozen)",
    )
    parser.add_argument(
        "--min_duration",
        type=float,
        default=0.3,
        help="Minimum utterance duration in seconds",
    )
    parser.add_argument(
        "--max_duration",
        type=float,
        default=15.0,
        help="Maximum utterance duration in seconds",
    )

    # Model
    parser.add_argument(
        "--exp_name",
        type=str,
        default="F5TTS_v1_Base",
        choices=["F5TTS_v1_Base"],
        help="Base model architecture",
    )
    parser.add_argument(
        "--pretrain",
        type=str,
        default=None,
        help="Local F5TTS_v1_Base safetensors checkpoint",
    )
    # Phase-2 fine-tuning: init from a previous reconstruction checkpoint (weights only)
    parser.add_argument(
        "--init_from",
        type=str,
        default=None,
        help="Reconstruction checkpoint to initialize weights from (overrides --pretrain; fresh schedule)",
    )
    parser.add_argument(
        "--init_use_raw",
        action="store_true",
        help="Init from raw (online) weights instead of EMA",
    )
    # SpecAugment on the dysarthric cond prefix (train only)
    parser.add_argument("--specaugment", action="store_true",
                        help="Mask random freq/time bands of the dysarthric cond mel (pushes realization onto f(X))")
    parser.add_argument("--spec_freq_mask", type=int, default=15, help="Max freq-mask width (of 100 mel bins)")
    parser.add_argument("--spec_time_frac", type=float, default=0.08, help="Max time-mask width as a fraction of prefix length")
    parser.add_argument("--spec_n_freq", type=int, default=2, help="Number of freq masks")
    parser.add_argument("--spec_n_time", type=int, default=2, help="Number of time masks")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="pinyin",
        choices=["pinyin"],
        help="Tokenizer type",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Path to custom tokenizer vocab file",
    )

    # Training
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./ckpts/dysarthric_reconstruction",
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Run name for logging and checkpoint subdirectory",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size_per_gpu",
        type=int,
        default=1600,
        help="Batch size per GPU (in frames if batch_size_type=frame)",
    )
    parser.add_argument(
        "--batch_size_type",
        type=str,
        default="frame",
        choices=["frame", "sample"],
        help="Batch size type",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=32,
        help="Maximum samples per batch (for frame batching)",
    )
    parser.add_argument(
        "--grad_accumulation_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Max gradient norm for clipping",
    )
    parser.add_argument(
        "--num_warmup_updates",
        type=int,
        default=1000,
        help="Number of warmup updates",
    )
    parser.add_argument(
        "--save_per_updates",
        type=int,
        default=1000,
        help="Save checkpoint every N updates",
    )
    parser.add_argument(
        "--last_per_updates",
        type=int,
        default=1000,
        help="Save 'last' checkpoint every N updates",
    )
    parser.add_argument(
        "--keep_last_n_checkpoints",
        type=int,
        default=3,
        help="Keep last N checkpoints (-1 for all, 0 for none)",
    )

    # Logging
    parser.add_argument(
        "--logger",
        type=str,
        default="wandb",
        choices=["wandb", "tensorboard", "none"],
        help="Logging backend",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="dysarthric-reconstruction",
        help="Wandb project name",
    )
    parser.add_argument(
        "--log_samples",
        action="store_true",
        help="Log reconstruction samples at checkpoints",
    )
    parser.add_argument(
        "--sample_cfg_type",
        type=str,
        default="both",
        choices=["audio", "content", "both"],
        help="CFG branch used only for checkpoint sample logging",
    )
    parser.add_argument(
        "--sample_cfg_strength",
        type=float,
        default=2.0,
        help="CFG strength used only for checkpoint sample logging",
    )
    parser.add_argument(
        "--sample_sway_sampling_coef",
        type=float,
        default=-1.0,
        help="Sway coefficient used only for checkpoint sample logging",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=0,
        help="Sampling seed used only for checkpoint sample logging",
    )

    # Optimization
    parser.add_argument(
        "--bnb_optimizer",
        action="store_true",
        help="Use 8-bit AdamW from bitsandbytes",
    )
    parser.add_argument(
        "--audio_drop_prob",
        type=float,
        default=0.3,
        help="Audio conditioning dropout probability for CFG",
    )
    parser.add_argument(
        "--cond_drop_prob",
        type=float,
        default=0.2,
        help="Joint conditioning dropout probability for CFG",
    )
    parser.add_argument(
        "--text_drop_prob",
        type=float,
        default=0.1,
        help="Independent text/content dropout probability; needed for content-CFG audio-only branch",
    )
    parser.add_argument(
        "--utility_mode",
        type=str,
        default="uniform",
        choices=["uniform", "weighted"],
        help="Uniform control or sample-level utility-weighted flow matching",
    )
    parser.add_argument(
        "--utility_weights",
        type=str,
        default=None,
        help="JSONL produced by finalize_utility_weights.py",
    )
    parser.add_argument(
        "--utility_weight_default",
        type=float,
        default=1.0,
        help="Fallback weight in uniform mode",
    )
    parser.add_argument(
        "--content_weight_alpha",
        type=float,
        default=0.0,
        help="Content-weighted MSE alpha (0 = uniform MSE)",
    )
    parser.add_argument(
        "--auxiliary_loss",
        type=str,
        default=None,
        choices=[None, "mrstft"],
        help="Auxiliary loss type",
    )
    parser.add_argument(
        "--auxiliary_loss_weight",
        type=float,
        default=0.1,
        help="Auxiliary loss weight",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=666,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit dataset to N samples (for quick testing)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: limit=10, epochs=2, save_per_updates=5",
    )

    return parser.parse_args()


# ============================================================================
# Model Configuration
# ============================================================================

def main():
    args = parse_args()

    if args.utility_mode == "weighted" and not args.utility_weights:
        raise ValueError("--utility_mode weighted requires --utility_weights")
    if args.utility_mode == "weighted" and args.auxiliary_loss is not None:
        raise ValueError(
            "Utility weighting currently applies to the flow loss only; "
            "disable --auxiliary_loss for a controlled experiment."
        )

    # All ranks construct identical parameters before checkpoint loading.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Debug mode overrides
    if args.debug:
        print("=" * 50)
        print("DEBUG MODE ENABLED")
        print("=" * 50)
        args.limit = args.limit or 10
        args.epochs = 2
        args.save_per_updates = 5
        args.last_per_updates = 5
        args.num_warmup_updates = 2
        args.batch_size_type = "sample"
        args.batch_size_per_gpu = 2
        args.log_samples = True

    # Setup paths
    output_dir = Path(args.output_dir)
    if args.run_name:
        output_dir = output_dir / args.run_name
    elif args.debug:
        output_dir = output_dir / "debug_run"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get model config
    model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)

    # Setup tokenizer
    default_vocab = Path(__file__).resolve().parents[2] / "src/dsr_pipeline/data/f5_vocab.txt"
    vocab_path = args.tokenizer_path or default_vocab
    vocab_char_map, vocab_size = get_tokenizer(str(vocab_path), "custom")

    print(f"\nVocab size: {vocab_size}")
    print(f"Vocoder: {MEL_SPEC_TYPE}")
    print(f"Use text: {args.use_text}")
    print(f"CFG dropout: audio={args.audio_drop_prob}, text/content={args.text_drop_prob}, cond={args.cond_drop_prob}")
    print(f"Content weight alpha: {args.content_weight_alpha}")
    print(f"Utility mode: {args.utility_mode}; weights={args.utility_weights}")
    print(f"Auxiliary loss: {args.auxiliary_loss} (weight={args.auxiliary_loss_weight})")

    # Mel spec config
    mel_spec_kwargs = dict(
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mel_channels=N_MEL_CHANNELS,
        target_sample_rate=TARGET_SAMPLE_RATE,
        mel_spec_type=MEL_SPEC_TYPE,
    )

    # Build model
    print(f"\nBuilding model: {args.exp_name}")
    transformer = DiT(
        **model_cfg,
        text_num_embeds=vocab_size,
        mel_dim=N_MEL_CHANNELS,
    )

    # Build soft-content modules: f(X) encoder + the text_embed-replacement adapter.
    content_encoder = None
    content_adapter = None
    if args.use_content:
        assert args.content_encoder is not None, "--use_content requires --content_encoder"
        set_content_whisper(args.whisper_name)  # enable feature extraction in the collate fn
        content_encoder = ContentEncoder(args.content_encoder, freeze=not args.unfreeze_content)
        content_adapter = ContentAdapter(
            content_dim=content_encoder.hidden_size,
            text_dim=model_cfg.get("text_dim", N_MEL_CHANNELS),
            bottleneck_dim=args.content_bottleneck_dim,
            conv_layers=args.content_conv_layers,
            projector_type=args.content_projector,
        )
        print(
            f"Content encoder: {args.content_encoder} "
            f"(frozen={not args.unfreeze_content}, d_model={content_encoder.hidden_size}); "
            f"projector={args.content_projector}, hidden={args.content_bottleneck_dim}, "
            f"conv_layers={args.content_conv_layers}"
        )

    model = CFM(
        transformer=transformer,
        mel_spec_kwargs=mel_spec_kwargs,
        vocab_char_map=vocab_char_map,
        reconstruction_mode=True,
        use_text=args.use_text,
        use_content=args.use_content,
        content_encoder=content_encoder,
        content_adapter=content_adapter,
        audio_drop_prob=args.audio_drop_prob,
        cond_drop_prob=args.cond_drop_prob,
        text_drop_prob=args.text_drop_prob,
        content_weight_alpha=args.content_weight_alpha,
        auxiliary_loss=args.auxiliary_loss,
        auxiliary_loss_weight=args.auxiliary_loss_weight,
    )

    # The public F5 safetensors and the trained teacher both store EMA tensors.
    # Accommodate already unwrapped F5 exports and verify every learned parameter.
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        if args.init_use_raw:
            state = checkpoint["model_state_dict"]
        else:
            state = checkpoint["ema_model_state_dict"]
    elif args.pretrain:
        from safetensors.torch import load_file
        state = load_file(args.pretrain)
    else:
        raise ValueError("Supply --pretrain for the teacher or --init_from for U0.")

    if any(key.startswith("ema_model.") for key in state):
        state = {key.removeprefix("ema_model."): value for key, value in state.items()
                 if key.startswith("ema_model.")}
    mel_buffers = {"mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"}
    for key in mel_buffers:
        state.pop(key, None)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) - mel_buffers or unexpected:
        raise RuntimeError(f"Checkpoint incompatible: missing={sorted(set(missing) - mel_buffers)}, unexpected={unexpected}")
    del state
    if args.init_from:
        del checkpoint

    # Load dataset
    print(f"\nLoading dataset from: {args.manifest}")
    train_dataset = load_dysarthric_dataset(
        manifest_path=args.manifest,
        sap_audio_dir=args.sap_audio_dir,
        stage2_output_dir=args.stage2_output_dir,
        mel_spec_kwargs=mel_spec_kwargs,
        use_text=args.use_text,
        text_field=args.text_field,
        utility_weights_path=args.utility_weights,
        utility_mode=args.utility_mode,
        utility_weight_default=args.utility_weight_default,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        limit=args.limit,
        specaugment=args.specaugment,
        spec_n_freq=args.spec_n_freq,
        spec_n_time=args.spec_n_time,
        spec_freq_mask=args.spec_freq_mask,
        spec_time_frac=args.spec_time_frac,
    )

    print(f"Dataset size: {len(train_dataset)} samples")

    # Record the exact run configuration once. Training launchers use fresh output
    # directories, so this also makes accidental resume/config mixing obvious.
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    if rank == 0:
        with (output_dir / "training_config.json").open("w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2, ensure_ascii=False)

    # Use rank-specific runtime RNGs after all parameter initialization/loading.
    runtime_seed = args.seed + rank
    random.seed(runtime_seed)
    np.random.seed(runtime_seed)
    torch.manual_seed(runtime_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(runtime_seed)

    # Setup trainer
    logger = args.logger if args.logger != "none" else None
    run_name = args.run_name or f"{args.exp_name}_dysarthric"

    trainer = Trainer(
        model=model,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        num_warmup_updates=args.num_warmup_updates,
        save_per_updates=args.save_per_updates,
        keep_last_n_checkpoints=args.keep_last_n_checkpoints,
        checkpoint_path=str(output_dir),
        batch_size_per_gpu=args.batch_size_per_gpu,
        batch_size_type=args.batch_size_type,
        max_samples=args.max_samples,
        grad_accumulation_steps=args.grad_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        logger=logger,
        wandb_project=args.wandb_project,
        wandb_run_name=run_name,
        log_samples=args.log_samples,
        sample_cfg_type=args.sample_cfg_type,
        sample_cfg_strength=args.sample_cfg_strength,
        sample_sway_sampling_coef=args.sample_sway_sampling_coef,
        sample_seed=args.sample_seed,
        last_per_updates=args.last_per_updates,
        bnb_optimizer=args.bnb_optimizer,
        mel_spec_type=MEL_SPEC_TYPE,
    )

    # Train
    print("\nStarting training...")
    trainer.train(
        train_dataset,
        resumable_with_seed=args.seed,
    )

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
