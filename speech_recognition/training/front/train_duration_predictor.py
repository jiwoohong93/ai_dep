#!/usr/bin/env python3
"""Predict the log duration of each paired stage-2 target from frozen front-ASR encoder features."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from f5_tts.dysarthric_reconstruction.content import ContentEncoder, DurationPredictor, set_content_whisper
from training.generator.dataset import dysarthric_collate_fn, load_dysarthric_dataset

TARGET_SAMPLE_RATE = 24000
N_MEL_CHANNELS = 100
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_FFT = 1024


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--sap_audio_dir", required=True)
    p.add_argument("--stage2_output_dir", default=None)
    p.add_argument("--content_encoder", required=True)
    p.add_argument("--whisper_name", default="openai/whisper-small")
    p.add_argument("--output", default="./ckpts/duration_predictor.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_duration", type=float, default=15.0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    set_content_whisper(args.whisper_name)  # enable feats in the collate fn

    mel_spec_kwargs = dict(
        n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
        n_mel_channels=N_MEL_CHANNELS, target_sample_rate=TARGET_SAMPLE_RATE, mel_spec_type="vocos",
    )
    dataset = load_dysarthric_dataset(
        manifest_path=args.manifest, sap_audio_dir=args.sap_audio_dir,
        stage2_output_dir=args.stage2_output_dir, mel_spec_kwargs=mel_spec_kwargs,
        use_text=False, max_duration=args.max_duration,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=dysarthric_collate_fn, pin_memory=True,
    )

    encoder = ContentEncoder(args.content_encoder, freeze=True).to(device).eval()
    predictor = DurationPredictor(encoder.hidden_size, hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        predictor.train()
        running = 0.0
        for batch in loader:
            input_features = batch["input_features"].to(device)
            content_lengths = batch["content_lengths"].to(device)
            target = batch["healthy_lengths"].float().to(device).clamp(min=1.0).log()

            feats = encoder(input_features, content_lengths)
            pred = predictor(feats, content_lengths)
            loss = F.smooth_l1_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()

        n = max(1, len(loader))
        # frame-domain MAE for an interpretable number (one batch, last seen)
        with torch.no_grad():
            mae = (pred.exp().round() - target.exp().round()).abs().mean().item()
        print(f"epoch {epoch + 1}/{args.epochs}  huber(log)={running / n:.4f}  last-batch MAE={mae:.1f} frames")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": predictor.state_dict(), "content_dim": encoder.hidden_size, "hidden": args.hidden},
        args.output,
    )
    print(f"Saved duration predictor to {args.output}")


if __name__ == "__main__":
    main()
