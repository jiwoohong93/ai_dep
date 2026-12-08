"""
Content conditioning for dysarthric reconstruction.

This module supplies the p(c | X) factor that the [dysarthric || healthy] flow
matching objective never trained on its own: a dysarthria-adapted, disfluency-
removing content encoder f(X), plus the machinery to feed its *soft* output into
F5-TTS in place of discrete text.

Three pieces:
  - ContentEncoder   : frozen fine-tuned Whisper encoder. Maps dysarthric audio
                       -> continuous content features c. Lossy in the right
                       direction (keeps lexical identity, drops disfluency /
                       dysarthric realization) because it was supervised toward
                       cleaned text in train_content_encoder.py.
  - ContentAdapter   : drop-in replacement for DiT.text_embed. Takes Whisper
                       states instead of token ids and emits the same
                       (B, seq_len, text_dim) tensor F5 expects, through an
                       information bottleneck. Trained with F5.
  - DurationPredictor: predicts the healthy mel length |Y| from c, so inference
                       no longer inherits the (slow, pause-heavy, disfluent)
                       dysarthric length |X|.

Plus whisper_features_from_waves(), used inside the collate fn.

Whisper geometry: 16 kHz audio -> 80-mel log spec at 100 fps -> conv stride 2 ->
50 fps encoder frames. A 30 s window is always 3000 mel frames -> 1500 states;
we trim to the valid length per sample.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from f5_tts.model.modules import ConvNeXtV2Block, precompute_freqs_cis

WHISPER_SR = 16_000
WHISPER_HOP = 320  # samples per 50 fps encoder frame (160-sample mel hop x conv stride 2)
WHISPER_MAX_FRAMES = 1500  # 30 s

# --- collate-side feature extraction -----------------------------------------
# A module-level toggle keeps dysarthric_collate_fn's signature unchanged while
# letting finetune turn content features on. The text-only path leaves it off.

_WHISPER_NAME: Optional[str] = None
_FEATURE_EXTRACTORS: dict = {}


def set_content_whisper(name: str) -> None:
    """Enable content-feature extraction in the collate fn and pick the Whisper
    front-end. `name` must be the *base* id the encoder was fine-tuned from
    (e.g. 'openai/whisper-small'), so the mel-bin count matches."""
    global _WHISPER_NAME
    _WHISPER_NAME = name


def content_enabled() -> bool:
    return _WHISPER_NAME is not None


def get_feature_extractor(name: Optional[str] = None):
    name = name or _WHISPER_NAME
    if name not in _FEATURE_EXTRACTORS:
        from transformers import WhisperFeatureExtractor

        _FEATURE_EXTRACTORS[name] = WhisperFeatureExtractor.from_pretrained(name)
    return _FEATURE_EXTRACTORS[name]


def content_frames(num_samples: int) -> int:
    """Valid 50 fps encoder frames for an audio clip of `num_samples` at 16 kHz."""
    return max(1, min(WHISPER_MAX_FRAMES, round(num_samples / WHISPER_HOP)))


def whisper_features_from_waves(waves_16k: list[torch.Tensor], name: Optional[str] = None):
    """waves_16k: list of 1-D tensors at 16 kHz. Returns padded log-mel
    input_features (B, n_mel, 3000) and valid encoder-frame lengths (B,)."""
    fe = get_feature_extractor(name)
    arrs = [(w.squeeze(0) if w.ndim > 1 else w).detach().cpu().float().numpy() for w in waves_16k]
    input_features = fe(arrs, sampling_rate=WHISPER_SR, return_tensors="pt").input_features
    lengths = torch.tensor([content_frames(len(a)) for a in arrs], dtype=torch.long)
    return input_features, lengths


# --- f(X): frozen Whisper encoder --------------------------------------------


class ContentEncoder(nn.Module):
    """Fine-tuned Whisper encoder, frozen. dysarthric audio -> content states c.

    Returns (B, T, d_model) with padding frames zeroed; downstream modules derive
    their mask from the zeroed frames, so no length tensor needs to thread through
    the DiT call signature.
    """

    def __init__(self, whisper_path: str, freeze: bool = True):
        super().__init__()
        from transformers import WhisperModel

        self.encoder = WhisperModel.from_pretrained(whisper_path).encoder
        self.hidden_size = self.encoder.config.d_model
        self.freeze = freeze
        if freeze:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()  # keep dropout off regardless of parent mode
        return self

    def forward(self, input_features: torch.Tensor, content_lengths: torch.Tensor) -> torch.Tensor:
        input_features = input_features.to(next(self.encoder.parameters()).dtype)
        if self.freeze:
            with torch.no_grad():
                feats = self.encoder(input_features).last_hidden_state  # (B, 1500, d)
        else:
            feats = self.encoder(input_features).last_hidden_state

        T = int(content_lengths.max().item())
        feats = feats[:, :T].clone()
        pos = torch.arange(T, device=feats.device).unsqueeze(0)
        valid = pos < content_lengths.to(feats.device).unsqueeze(1)  # (B, T)
        feats = feats * valid.unsqueeze(-1).to(feats.dtype)
        return feats


# --- soft-content adapter: replaces DiT.text_embed ---------------------------


class ContentAdapter(nn.Module):
    """Map Whisper encoder states into the F5 text-conditioning width.

    This is a latent-to-latent adapter. It does not reuse F5's token ConvNeXt.

    projector_type:
      - "linear": LayerNorm -> Linear(content_dim, text_dim)
      - "mlp":    LayerNorm -> Linear(content_dim, hidden_dim) -> GELU -> Linear(hidden_dim, text_dim)
      - "conv":   the MLP projector followed by freshly initialized ConvNeXt blocks

    The CFG-unconditional branch returns exactly zero, matching F5's dropped-text
    behavior when text padding is masked. A learned dense null vector would create
    a different condition over the whole generated suffix and contaminate CFG.
    """

    def __init__(
        self,
        content_dim: int,
        text_dim: int,
        bottleneck_dim: int = 512,
        conv_layers: int = 0,
        max_pos: int = 4096,
        projector_type: str = "linear",
    ):
        super().__init__()
        if projector_type not in {"linear", "mlp", "conv"}:
            raise ValueError(f"Unknown projector_type: {projector_type}")
        if projector_type == "conv" and conv_layers <= 0:
            raise ValueError("projector_type='conv' requires conv_layers > 0")

        self.text_dim = text_dim
        self.projector_type = projector_type
        self.in_norm = nn.LayerNorm(content_dim)

        if projector_type == "linear":
            self.in_proj = nn.Linear(content_dim, text_dim)
        else:
            self.in_proj = nn.Sequential(
                nn.Linear(content_dim, bottleneck_dim),
                nn.GELU(),
                nn.Linear(bottleneck_dim, text_dim),
            )

        self.extra_modeling = projector_type == "conv"
        if self.extra_modeling:
            self.register_buffer(
                "freqs_cis", precompute_freqs_cis(text_dim, max_pos), persistent=False
            )
            self.conv_blocks = nn.Sequential(
                *[ConvNeXtV2Block(text_dim, text_dim * 2) for _ in range(conv_layers)]
            )

    def forward(self, content: torch.Tensor, seq_len, drop_text: bool = False) -> torch.Tensor:
        b = content.shape[0]
        if torch.is_tensor(seq_len):
            seq_len = seq_len.to(device=content.device, dtype=torch.long)
            max_seq_len = int(seq_len.max().item())
        else:
            max_seq_len = int(seq_len)

        # In F5 with text_mask_padding=True, dropped text is zero after masking.
        if drop_text:
            return content.new_zeros((b, max_seq_len, self.text_dim))

        valid = content.abs().sum(dim=-1) > 0  # (B, T_c)
        x = self.in_proj(self.in_norm(content))
        x = x.masked_fill(~valid.unsqueeze(-1), 0.0)

        # Front-load the content sequence, then pad/trim to the mel sequence length.
        T_c = x.shape[1]
        if T_c > max_seq_len:
            x = x[:, :max_seq_len]
            valid = valid[:, :max_seq_len]
        elif T_c < max_seq_len:
            x = F.pad(x, (0, 0, 0, max_seq_len - T_c))
            valid = F.pad(valid, (0, max_seq_len - T_c), value=False)

        if self.extra_modeling:
            x = x + self.freqs_cis[:max_seq_len].to(dtype=x.dtype, device=x.device)
            pad = ~valid.unsqueeze(-1)
            x = x.masked_fill(pad, 0.0)
            for block in self.conv_blocks:
                x = block(x)
                x = x.masked_fill(pad, 0.0)

        if torch.is_tensor(seq_len):
            pos = torch.arange(max_seq_len, device=x.device).unsqueeze(0)
            x = x.masked_fill(~(pos < seq_len.unsqueeze(1)).unsqueeze(-1), 0.0)

        return x


# --- duration predictor: |Y| from content -----------------------------------


class DurationPredictor(nn.Module):
    """Predicts healthy mel length |Y| (F5 frames, 93.75 fps) from content states.

    Regresses log-length so the loss is scale-invariant. Trained standalone on the
    frozen encoder in train_duration_predictor.py; consumed at inference to set the
    masked-region length instead of copying the dysarthric length.
    """

    def __init__(self, content_dim: int, hidden: int = 256):
        super().__init__()
        self.content_dim = content_dim
        self.net = nn.Sequential(
            nn.Linear(2 * content_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feats: torch.Tensor, content_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = (feats.abs().sum(-1) > 0).to(feats.dtype)  # (B, T)
        n = mask.sum(1, keepdim=True).clamp(min=1.0)
        mean = (feats * mask.unsqueeze(-1)).sum(1) / n
        var = (((feats - mean.unsqueeze(1)) ** 2) * mask.unsqueeze(-1)).sum(1) / n
        pooled = torch.cat([mean, (var + 1e-6).sqrt()], dim=-1)
        return self.net(pooled).squeeze(-1)  # predicted log |Y|

    @torch.no_grad()
    def predict_frames(self, feats: torch.Tensor, content_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self(feats, content_lengths).exp().round().long().clamp(min=1)