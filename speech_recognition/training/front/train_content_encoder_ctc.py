#!/usr/bin/env python3
"""Adapt Whisper with decoder cross-entropy and character CTC. Select by decoder dev WER."""

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torchaudio
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset

from f5_tts.dysarthric_reconstruction.content import WHISPER_SR, whisper_features_from_waves

CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 = CTC blank
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def char_encode(text):
    return [CHAR2IDX[c] for c in _norm(text) if c in CHAR2IDX]


def ctc_greedy(logits, length):
    ids = logits[:length].argmax(-1).tolist()
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(IDX2CHAR.get(i, ""))
        prev = i
    return "".join(out)


def load_wav_16k(path, max_samples):
    w, sr = torchaudio.load(path)
    if w.shape[0] > 1:
        w = w.mean(0, keepdim=True)
    if sr != WHISPER_SR:
        w = torchaudio.functional.resample(w, sr, WHISPER_SR)
    return w.squeeze(0)[:max_samples]


class CtcDataset(Dataset):
    def __init__(self, items, audio_dir, audio_field, text_field, whisper_name, processor, max_dur):
        self.items = items
        self.audio_dir = Path(audio_dir) if audio_dir else None
        self.audio_field = audio_field
        self.text_field = text_field
        self.whisper_name = whisper_name
        self.processor = processor
        self.max_samples = int(max_dur * WHISPER_SR)

    def _path(self, rel):
        p = Path(rel)
        return str(self.audio_dir / p) if (self.audio_dir and not p.is_absolute()) else str(p)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e = self.items[i]
        w = load_wav_16k(self._path(e[self.audio_field]), self.max_samples)
        feat, clen = whisper_features_from_waves([w], name=self.whisper_name)
        text = e[self.text_field]
        bpe = self.processor.tokenizer(text).input_ids
        return feat[0], int(clen[0]), bpe, torch.tensor(char_encode(text), dtype=torch.long), text


@dataclass
class Collator:
    processor: object

    def __call__(self, batch):
        feats = torch.stack([b[0] for b in batch])
        clens = torch.tensor([b[1] for b in batch], dtype=torch.long)
        labels = self.processor.tokenizer.pad([{"input_ids": b[2]} for b in batch], return_tensors="pt")
        label_ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (label_ids[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            label_ids = label_ids[:, 1:]
        char_targets = torch.cat([b[3] for b in batch])
        char_lens = torch.tensor([len(b[3]) for b in batch], dtype=torch.long)
        texts = [b[4] for b in batch]
        return feats, clens, label_ids, char_targets, char_lens, texts


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--audio_dir", default=None)
    p.add_argument("--audio_field", default="sap_audio_path")
    p.add_argument("--text_field", default="text")
    p.add_argument("--base", default="openai/whisper-small")
    p.add_argument("--language", default="english")
    p.add_argument("--output_dir", default="./ckpts/content_encoder_ctc")
    p.add_argument("--ctc_weight", type=float, default=0.3, help="w in (1-w)*CE + w*CTC")
    p.add_argument("--freeze_decoder", action="store_true", help="freeze decoder+proj_out (CE still reaches encoder)")
    p.add_argument("--dev_manifest", default=None)
    p.add_argument("--dev_frac", type=float, default=0.05)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16, help="per-process batch size")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--max_duration", type=float, default=30.0)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def load_items(path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


@torch.no_grad()
def evaluate(model, ctc_head, loader, processor, device):
    import jiwer
    model.eval()
    refs, hyps_dec, hyps_ctc = [], [], []
    for feats, clens, _, _, _, texts in loader:
        feats, clens = feats.to(device), clens.to(device)
        ids = model.generate(feats)
        dec_texts = processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
        enc = model.model.encoder(feats).last_hidden_state
        logits = ctc_head(enc)
        for b in range(feats.shape[0]):
            r = _norm(texts[b])
            if not r:
                continue
            refs.append(r)
            hyps_dec.append(_norm(dec_texts[b]))
            hyps_ctc.append(ctc_greedy(logits[b], clens[b].item()))
    return jiwer.wer(refs, hyps_dec), jiwer.cer(refs, hyps_ctc)


def main():
    args = parse_args()
    from transformers import (
        WhisperForConditionalGeneration,
        WhisperProcessor,
        get_linear_schedule_with_warmup,
    )

    accelerator = Accelerator()
    device = accelerator.device

    processor = WhisperProcessor.from_pretrained(args.base, language=args.language, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    model.generation_config.language = args.language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    for attr in ("forced_decoder_ids", "suppress_tokens", "begin_suppress_tokens"):
        if hasattr(model.config, attr):
            setattr(model.config, attr, None)

    # Freeze BEFORE prepare: DDP registers only requires_grad params at construction.
    if args.freeze_decoder:
        model.model.decoder.requires_grad_(False)
        model.proj_out.requires_grad_(False)
        accelerator.print("Decoder + proj_out frozen (CE still backprops to encoder through them)")

    d_model = model.config.d_model
    ctc_head = nn.Linear(d_model, len(CHARS) + 1)

    train_items = load_items(args.manifest)
    if args.dev_manifest:
        dev_items = load_items(args.dev_manifest)
    elif args.dev_frac > 0:
        rng = random.Random(args.split_seed)  # same seed on every rank -> identical split
        rng.shuffle(train_items)
        n_dev = max(1, int(len(train_items) * args.dev_frac))
        dev_items, train_items = train_items[:n_dev], train_items[n_dev:]
    else:
        dev_items = []
    accelerator.print(f"Train: {len(train_items)}  Dev: {len(dev_items)}  Ranks: {accelerator.num_processes}")

    mk = lambda it: CtcDataset(it, args.audio_dir, args.audio_field, args.text_field, args.base, processor, args.max_duration)
    train_loader = DataLoader(mk(train_items), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=Collator(processor), pin_memory=True)
    # Dev loader is deliberately NOT prepared: rank 0 evaluates the full dev set
    # (exact WER/CER, no distributed padding/duplication artifacts).
    dev_loader = DataLoader(mk(dev_items), batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=Collator(processor)) if dev_items else None

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": trainable, "lr": args.lr},
        {"params": ctc_head.parameters(), "lr": args.lr * 10},  # fresh head learns faster
    ])
    # DDP-wrap BOTH grad-carrying modules (else ctc_head grads never all-reduce),
    # shard the train loader, auto-place batches on this rank's device.
    model, ctc_head, opt, train_loader = accelerator.prepare(model, ctc_head, opt, train_loader)
    total_steps = args.epochs * max(1, len(train_loader))  # per-rank optimizer steps (sharded loader)
    sched = get_linear_schedule_with_warmup(opt, args.warmup_steps, total_steps)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    w = args.ctc_weight

    best_wer = float("inf")
    for epoch in range(args.epochs):
        model.train()
        ce_sum = ctc_sum = 0.0
        for feats, clens, labels, char_t, char_l, _ in train_loader:
            out = model(input_features=feats, labels=labels)
            ce = out.loss
            log_probs = ctc_head(out.encoder_last_hidden_state).log_softmax(-1).permute(1, 0, 2)
            ctc_loss = ctc(log_probs, char_t, clens, char_l)
            loss = (1 - w) * ce + w * ctc_loss
            opt.zero_grad()
            accelerator.backward(loss)
            opt.step()
            sched.step()
            ce_sum += ce.item()
            ctc_sum += ctc_loss.item()
        n = max(1, len(train_loader))
        msg = f"epoch {epoch + 1}/{args.epochs}  CE={ce_sum / n:.3f}  CTC={ctc_sum / n:.3f}"

        accelerator.wait_for_everyone()
        if dev_loader is not None and accelerator.is_main_process:
            dec_wer, ctc_cer = evaluate(accelerator.unwrap_model(model), accelerator.unwrap_model(ctc_head),
                                        dev_loader, processor, device)
            msg += f"  dec dev WER={dec_wer * 100:.1f}%  enc-CTC dev CER={ctc_cer * 100:.1f}%"
            if dec_wer < best_wer:
                best_wer = dec_wer
                accelerator.unwrap_model(model).save_pretrained(args.output_dir)
                processor.save_pretrained(args.output_dir)
                msg += "  [saved best]"
        accelerator.print(msg)
        accelerator.wait_for_everyone()  # hold ranks 1..N out of the next epoch's allreduce until eval/save finish

    accelerator.wait_for_everyone()
    if dev_loader is None:
        if accelerator.is_main_process:
            accelerator.unwrap_model(model).save_pretrained(args.output_dir)
            processor.save_pretrained(args.output_dir)
    else:
        accelerator.print(f"Best decoder dev WER: {best_wer * 100:.1f}%")
    accelerator.print(f"Saved the adapted Whisper model and processor to {args.output_dir}")


if __name__ == "__main__":
    main()
