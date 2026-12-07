"""
Conditional Flow Matching for Dysarthric Speech Reconstruction

Key differences from original F5-TTS CFM:
1. Deterministic masking: dysarthric portion always unmasked, healthy always masked
2. Optional text conditioning (can work purely acoustically)
3. Inference generates healthy speech given dysarthric input
"""

from __future__ import annotations

from random import random
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint

from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import (
    default,
    exists,
    get_epss_timesteps,
    lens_to_mask,
    list_str_to_idx,
    list_str_to_tensor,
    mask_from_frac_lengths,
)


class MultiResolutionSTFTLoss(nn.Module):
    """
    Multi-resolution STFT loss operating on mel spectrograms.

    Computes spectral convergence + log magnitude loss at multiple resolutions.
    Operates on mel-domain (B, T, D) inputs by treating mel bins as channels
    and applying STFT along the time axis per mel bin — but more practically,
    we compute L1 + log-L1 on mel patches at multiple temporal granularities.
    """

    def __init__(
        self,
        n_ffts: list[int] = [512, 1024, 2048],
        hop_lengths: list[int] = [128, 256, 512],
        win_lengths: list[int] = [512, 1024, 2048],
    ):
        super().__init__()
        self.n_ffts = n_ffts
        self.hop_lengths = hop_lengths
        self.win_lengths = win_lengths

    def _stft_loss(self, pred, target, n_fft, hop_length, win_length):
        """Compute spectral convergence + log magnitude loss for one resolution."""
        # pred, target: (B, T, D) mel spectrograms
        # Reshape to (B*D, T) to apply STFT along time axis per mel bin
        B, T, D = pred.shape
        pred_flat = pred.permute(0, 2, 1).reshape(B * D, T)
        target_flat = target.permute(0, 2, 1).reshape(B * D, T)

        # Pad if sequence too short for this FFT size
        if T < n_fft:
            pred_flat = F.pad(pred_flat, (0, n_fft - T))
            target_flat = F.pad(target_flat, (0, n_fft - T))

        window = torch.hann_window(win_length, device=pred.device, dtype=pred.dtype)

        pred_stft = torch.stft(
            pred_flat, n_fft, hop_length, win_length, window=window, return_complex=True
        ).abs()
        target_stft = torch.stft(
            target_flat, n_fft, hop_length, win_length, window=window, return_complex=True
        ).abs()

        # Spectral convergence
        sc_loss = torch.norm(target_stft - pred_stft, p="fro") / (torch.norm(target_stft, p="fro") + 1e-8)

        # Log magnitude loss
        log_loss = F.l1_loss(
            torch.log(pred_stft + 1e-8),
            torch.log(target_stft + 1e-8),
        )

        return sc_loss + log_loss

    def forward(self, pred, target):
        """
        Args:
            pred: (B, T, D) predicted mel
            target: (B, T, D) target mel
        Returns:
            Scalar loss averaged over resolutions
        """
        loss = 0.0
        for n_fft, hop, win in zip(self.n_ffts, self.hop_lengths, self.win_lengths):
            loss += self._stft_loss(pred, target, n_fft, hop, win)
        return loss / len(self.n_ffts)


class CFM(nn.Module):
    """
    Conditional Flow Matching model for dysarthric speech reconstruction.

    Training: Given [dysarthric_mel || healthy_mel], learn to generate healthy
              portion conditioned on dysarthric portion.

    Inference: Given dysarthric_mel, generate reconstructed healthy speech.
    """

    def __init__(
        self,
        transformer: nn.Module,
        sigma: float = 0.0,
        odeint_kwargs: dict = dict(method="euler"),
        audio_drop_prob: float = 0.0,
        cond_drop_prob: float = 0.0,
        text_drop_prob: float = 0.0,  # independent text/content dropout; enables audio-only branch
        num_channels: Optional[int] = None,
        mel_spec_module: Optional[nn.Module] = None,
        mel_spec_kwargs: dict = dict(),
        frac_lengths_mask: tuple = (0.7, 1.0),  # Not used in reconstruction mode
        vocab_char_map: Optional[dict] = None,
        # Reconstruction-specific
        reconstruction_mode: bool = True,  # Use deterministic masking
        use_text: bool = True,  # Whether to use (discrete) text conditioning
        # Soft-content conditioning (replaces text; see content.py)
        use_content: bool = False,  # condition on f(X) features instead of text
        content_encoder: Optional[nn.Module] = None,  # frozen Whisper encoder
        content_adapter: Optional[nn.Module] = None,  # replaces transformer.text_embed
        # Auxiliary loss options
        content_weight_alpha: float = 0.0,  # Weight for spectral-change weighting (0 = uniform)
        auxiliary_loss: Optional[str] = None,  # "mrstft" or None
        auxiliary_loss_weight: float = 0.1,  # Weight for auxiliary loss
    ):
        super().__init__()

        self.reconstruction_mode = reconstruction_mode
        self.use_text = use_text
        self.use_content = use_content
        self.frac_lengths_mask = frac_lengths_mask

        # Auxiliary loss config
        self.content_weight_alpha = content_weight_alpha
        self.auxiliary_loss_type = auxiliary_loss
        self.auxiliary_loss_weight = auxiliary_loss_weight

        if auxiliary_loss == "mrstft":
            self.mrstft = MultiResolutionSTFTLoss(
                n_ffts=[512, 1024, 2048],
                hop_lengths=[128, 256, 512],
                win_lengths=[512, 1024, 2048],
            )

        # Mel spectrogram
        self.mel_spec = default(mel_spec_module, MelSpec(**mel_spec_kwargs))
        num_channels = default(num_channels, self.mel_spec.n_mel_channels)
        self.num_channels = num_channels

        # Classifier-free guidance dropout (same as F5-TTS)
        self.audio_drop_prob = audio_drop_prob
        self.cond_drop_prob = cond_drop_prob
        self.text_drop_prob = text_drop_prob

        # Transformer backbone
        self.transformer = transformer
        self.dim = transformer.dim

        # Flow matching
        self.sigma = sigma
        self.odeint_kwargs = odeint_kwargs

        # Tokenization
        self.vocab_char_map = vocab_char_map

        # Soft content: encoder runs in forward/sample; adapter takes the place of
        # the DiT's text embedding so Whisper states flow through the text branch.
        self.content_encoder = content_encoder
        if use_content:
            assert content_adapter is not None, "use_content=True requires a content_adapter"
            self.transformer.text_embed = content_adapter

    @property
    def device(self):
        return next(self.parameters()).device

    def _build_reconstruction_mask(
        self,
        batch_size: int,
        seq_len: int,
        dysarthric_lengths: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Build deterministic mask for reconstruction training.

        Mask = True for positions to predict (healthy portion)
        Mask = False for conditioning positions (dysarthric portion)

        Args:
            batch_size: Batch size
            seq_len: Total sequence length
            dysarthric_lengths: (B,) tensor of dysarthric portion lengths
            device: Target device

        Returns:
            mask: (B, seq_len) boolean tensor
        """
        mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

        for i in range(batch_size):
            dys_len = min(dysarthric_lengths[i].item(), seq_len - 1)
            mask[i, dys_len:] = True  # Mask healthy portion

        return mask

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,  # Dysarthric mel: (B, T, D) or (B, T_audio)
        text: list[str] | torch.Tensor,
        duration: int | torch.Tensor,
        *,
        lens: Optional[torch.Tensor] = None,
        steps: int = 32,
        cfg_strength: float = 0.0,
        cfg_type: str = "audio",  # audio: F5-style; content: amplify f(X); both: full-vs-null
        sway_sampling_coef: Optional[float] = None,
        seed: Optional[int] = None,
        max_duration: int = 4096,
        vocoder: Optional[Callable] = None,
        use_epss: bool = True,
        # Soft content
        input_features: Optional[torch.Tensor] = None,  # Whisper log-mel (B, n_mel, 3000)
        content_lengths: Optional[torch.Tensor] = None,  # valid 50fps frames (B,)
        # Reconstruction-specific
        return_trajectory: bool = False,
    ):
        """
        Generate healthy speech reconstruction from dysarthric input.

        Args:
            cond: Dysarthric mel spectrogram (B, T_dys, D) or raw audio (B, T_audio)
            text: Target text (list of strings or tensor)
            duration: Target duration (int or per-sample tensor)
            lens: Conditioning lengths (dysarthric portion lengths)
            steps: Number of ODE integration steps
            cfg_strength: Classifier-free guidance strength
            vocoder: Optional vocoder to convert mel to waveform
            return_trajectory: Whether to return full ODE trajectory

        Returns:
            out: Generated mel (B, T_out, D) or waveform if vocoder provided
            trajectory: ODE trajectory if return_trajectory=True
        """
        self.eval()

        # Handle raw audio input
        if cond.ndim == 2:
            cond = self.mel_spec(cond)
            cond = cond.permute(0, 2, 1)
            assert cond.shape[-1] == self.num_channels

        cond = cond.to(next(self.parameters()).dtype)
        batch, cond_seq_len, device = *cond.shape[:2], cond.device

        # Conditioning lengths (dysarthric portion)
        if not exists(lens):
            lens = torch.full((batch,), cond_seq_len, device=device, dtype=torch.long)

        # Handle text / content
        if self.use_content:
            assert input_features is not None, "use_content=True requires input_features"
            text = self.content_encoder(input_features.to(device), content_lengths.to(device))
        elif isinstance(text, list):
            # Check if we should skip text processing
            if not self.use_text or all(t == "" for t in text):
                # Create dummy long tensor for embedding layer
                text = torch.zeros((batch, 1), dtype=torch.long, device=device)
            elif exists(self.vocab_char_map):
                text = list_str_to_idx(text, self.vocab_char_map).to(device)
            else:
                text = list_str_to_tensor(text).to(device)
            assert text.shape[0] == batch
        elif text is None:
            text = torch.zeros((batch, 1), dtype=torch.long, device=device)

        # Duration handling
        if isinstance(duration, int):
            duration = torch.full((batch,), duration, device=device, dtype=torch.long)

        # Ensure minimum duration
        if self.use_text and not self.use_content:
            min_duration = torch.maximum((text != -1).sum(dim=-1), lens) + 1
        else:
            min_duration = lens + 1
        duration = torch.maximum(min_duration, duration)
        duration = duration.clamp(max=max_duration)
        max_dur = duration.amax().item()

        # Pad conditioning to target duration
        # Output: [cond || generated]
        # Use minimum value from conditioning for padding BEYOND the sequence
        mel_silence_value = cond.min().item()
        cond_padded = F.pad(cond, (0, 0, 0, max_dur - cond_seq_len), value=mel_silence_value)

        # Build conditioning mask
        cond_mask = lens_to_mask(lens)
        cond_mask = F.pad(cond_mask, (0, max_dur - cond_mask.shape[-1]), value=False)
        cond_mask = cond_mask.unsqueeze(-1)  # (B, T, 1)

        # Step conditioning: dysarthric visible, zeros for generation region
        # (zeros match training where masked regions have zero conditioning)
        step_cond = torch.where(cond_mask, cond_padded, torch.zeros_like(cond_padded))

        # Attention mask for batch
        if batch > 1:
            attn_mask = lens_to_mask(duration)
        else:
            attn_mask = None

        # ODE function
        # Stock F5 CFG is effectively audio guidance: full(audio+text) vs
        # audio-dropped(text-only).  For dysarthric reconstruction this can
        # over-amplify the dysarthric mel prefix.  `cfg_type=content` instead
        # uses full(audio+content) vs audio-only, so guidance amplifies f(X).
        has_text_cond = self.use_text or self.use_content
        full_drop_text = not has_text_cond
        cfg_type = cfg_type.lower()
        if cfg_type not in {"audio", "content", "both"}:
            raise ValueError(f"cfg_type must be one of audio/content/both, got {cfg_type}")

        def _pred(t, x, *, drop_audio_cond: bool, drop_text: bool, cache: bool = False):
            return self.transformer(
                x=x,
                cond=step_cond,
                text=text,
                time=t,
                mask=attn_mask,
                drop_audio_cond=drop_audio_cond,
                drop_text=drop_text,
                cache=cache,
            )

        def fn(t, x):
            if cfg_strength < 1e-5:
                return _pred(
                    t, x,
                    drop_audio_cond=False,
                    drop_text=full_drop_text,
                    cache=True,
                )

            pred = _pred(t, x, drop_audio_cond=False, drop_text=full_drop_text, cache=False)

            if cfg_type == "audio":
                # F5-style: amplify the acoustic/mel condition relative to content-only.
                base = _pred(t, x, drop_audio_cond=True, drop_text=full_drop_text, cache=False)
            elif cfg_type == "content":
                # New: amplify the content branch relative to mel-only.
                # Requires training with text_drop_prob > 0 so the model has seen mel-only.
                base = _pred(t, x, drop_audio_cond=False, drop_text=True, cache=False)
            else:  # cfg_type == "both"
                # Full conditioning vs no conditioning.
                base = _pred(t, x, drop_audio_cond=True, drop_text=True, cache=False)

            return pred + (pred - base) * cfg_strength

        # Initialize noise
        y0 = []
        for dur in duration:
            if exists(seed):
                torch.manual_seed(seed)
            y0.append(torch.randn(dur, self.num_channels, device=device, dtype=step_cond.dtype))
        y0 = pad_sequence(y0, padding_value=0, batch_first=True)

        # Time steps
        if use_epss:
            t = get_epss_timesteps(steps, device=device, dtype=step_cond.dtype)
        else:
            t = torch.linspace(0, 1, steps + 1, device=device, dtype=step_cond.dtype)

        if sway_sampling_coef is not None:
            t = t + sway_sampling_coef * (torch.cos(torch.pi / 2 * t) - 1 + t)

        # ODE integration
        trajectory = odeint(fn, y0, t, **self.odeint_kwargs)
        self.transformer.clear_cache()

        # Final output
        sampled = trajectory[-1]

        # Keep conditioning, replace generated portion
        out = torch.where(cond_mask, cond_padded, sampled)

        # Optionally decode to waveform
        if exists(vocoder):
            out = out.permute(0, 2, 1)
            out = vocoder(out)

        if return_trajectory:
            return out, trajectory
        return out, None  # Always return tuple for consistency

    def forward(
        self,
        inp: torch.Tensor,  # Full mel: [dysarthric || healthy], (B, T, D)
        text: list[str] | torch.Tensor,
        *,
        lens: Optional[torch.Tensor] = None,  # Total sequence lengths
        dysarthric_lengths: Optional[torch.Tensor] = None,  # Boundary for masking
        noise_scheduler: Optional[str] = None,
        input_features: Optional[torch.Tensor] = None,  # Whisper log-mel (B, n_mel, 3000)
        content_lengths: Optional[torch.Tensor] = None,  # valid 50fps frames (B,)
        sample_weights: Optional[torch.Tensor] = None,  # optional utility weights (B,)
        rollout_objective=None,
        rollout_payload: Optional[dict] = None,
        rollout_weight: float = 0.0,
    ):
        """
        Forward pass for training.

        Args:
            inp: Concatenated mel [dysarthric || healthy], shape (B, T, D) or (B, T_audio)
            text: Target text
            lens: Total sequence lengths
            dysarthric_lengths: Length of dysarthric portion per sample (masking boundary)
            noise_scheduler: Optional noise scheduler (not used currently)

        Returns:
            loss: Scalar loss
            cond: Conditioning signal (for debugging)
            pred: Model prediction (for debugging)
        """
        # Handle raw audio
        if inp.ndim == 2:
            inp = self.mel_spec(inp)
            inp = inp.permute(0, 2, 1)
            assert inp.shape[-1] == self.num_channels

        batch, seq_len, dtype, device = *inp.shape[:2], inp.dtype, inp.device

        # Handle text / content - the transformer needs either token ids or
        # (when use_content) the continuous content tensor the adapter consumes.
        if self.use_content:
            assert input_features is not None, "use_content=True requires input_features"
            text = self.content_encoder(input_features.to(device), content_lengths.to(device))
        elif isinstance(text, list):
            if not self.use_text or all(t == "" for t in text):
                # Create dummy text tensor (will be dropped anyway)
                text = torch.zeros((batch, 1), dtype=torch.long, device=device)
            elif exists(self.vocab_char_map):
                text = list_str_to_idx(text, self.vocab_char_map).to(device)
            else:
                text = list_str_to_tensor(text).to(device)
        elif text is None:
            text = torch.zeros((batch, 1), dtype=torch.long, device=device)
        # else: text is already a tensor, use as-is

        assert text.shape[0] == batch, f"Text batch size mismatch: {text.shape[0]} vs {batch}"

        # Sequence mask
        if not exists(lens):
            lens = torch.full((batch,), seq_len, device=device)
        attn_mask = lens_to_mask(lens, length=seq_len)

        # Build masking for flow matching target
        if self.reconstruction_mode and exists(dysarthric_lengths):
            # Deterministic: mask healthy portion (after dysarthric)
            rand_span_mask = self._build_reconstruction_mask(
                batch, seq_len, dysarthric_lengths, device
            )
        else:
            # Fallback to random masking (original F5-TTS behavior)
            frac_lengths = torch.zeros((batch,), device=device).float().uniform_(*self.frac_lengths_mask)
            rand_span_mask = mask_from_frac_lengths(lens, frac_lengths)

            # Handle potential shape mismatch (matching reference implementation)
            if rand_span_mask.shape[1] != seq_len:
                if rand_span_mask.shape[1] < seq_len:
                    rand_span_mask = F.pad(rand_span_mask, (0, seq_len - rand_span_mask.shape[1]), value=False)
                else:
                    rand_span_mask = rand_span_mask[:, :seq_len]

        # Apply attention mask
        if exists(attn_mask):
            rand_span_mask = rand_span_mask & attn_mask

        # Flow matching setup
        x1 = inp  # Target (full mel)
        x0 = torch.randn_like(x1)  # Noise

        # Time step
        time = torch.rand((batch,), dtype=dtype, device=device)

        # Interpolate: φ_t = (1-t)*x0 + t*x1
        t = time.unsqueeze(-1).unsqueeze(-1)
        phi = (1 - t) * x0 + t * x1
        flow = x1 - x0  # Target flow

        # Conditioning: visible where not masked
        cond = torch.where(rand_span_mask[..., None], torch.zeros_like(x1), x1)

        # CFG dropout.  Original F5 mainly trains full, text-only, and null
        # branches.  Add independent text/content dropout so inference can use
        # content-CFG: full(audio+content) vs audio-only.
        has_text_cond = self.use_text or self.use_content
        drop_audio_cond = random() < self.audio_drop_prob
        drop_text = (random() < self.text_drop_prob) if has_text_cond else True

        if random() < self.cond_drop_prob:
            drop_audio_cond = True
            drop_text = True

        # Transformer forward
        pred = self.transformer(
            x=phi,
            cond=cond,
            text=text,
            time=time,
            drop_audio_cond=drop_audio_cond,
            drop_text=drop_text,
            mask=attn_mask,
        )

        # Loss: only on masked (predicted) region
        loss = F.mse_loss(pred, flow, reduction="none")  # (B, T, D)

        if self.content_weight_alpha > 0 and exists(dysarthric_lengths):
            # default = uniform weights
            content_weight = torch.ones(
                (batch, seq_len), device=device, dtype=loss.dtype
            )

            for i in range(batch):
                start = int(dysarthric_lengths[i].item())
                end = int(lens[i].item()) if exists(lens) else seq_len

                # skip degenerate cases
                if end - start <= 1:
                    continue

                # healthy target only; detach so weights are treated as constants
                healthy = x1[i, start:end].detach()  # (T_h, D)

                # temporal difference INSIDE healthy region only
                diff = torch.diff(healthy, dim=0)            # (T_h-1, D)
                sc = diff.norm(dim=-1)                       # (T_h-1,)

                # pad at the front so first healthy frame is not inflated by dys->healthy boundary
                sc = F.pad(sc, (1, 0), value=0.0)           # (T_h,)

                # optional smoothing to reduce spiky weights
                sc = F.avg_pool1d(
                    sc[None, None, :], kernel_size=3, stride=1, padding=1
                ).squeeze(0).squeeze(0)

                # normalize within this healthy segment
                sc = sc / (sc.mean() + 1e-8)

                # turn into weights, then renormalize to mean 1
                # smaller alpha is much safer here
                w = 1.0 + self.content_weight_alpha * (sc - 1.0)

                # clip to avoid domination by a few frames
                w = w.clamp(0.5, 1.5)

                # exact mean-1 normalization on healthy region
                w = w / (w.mean() + 1e-8)

                content_weight[i, start:end] = w

            loss = loss * content_weight.unsqueeze(-1)

        # Healthy region only. The denominator deliberately remains the original
        # number of supervised elements. The utility file is normalized to mean
        # weight one over target frames, so this preserves the expected loss scale
        # while allowing a singleton dynamic batch to receive a nontrivial weight.
        # Normalizing by the weights *inside each batch* would cancel utility
        # weighting whenever a dynamic batch contains only one sample.
        unweighted_flow_loss = loss[rand_span_mask].mean()
        if sample_weights is None:
            flow_loss = unweighted_flow_loss
            weight_mean = loss.new_tensor(1.0)
            weight_min = loss.new_tensor(1.0)
            weight_max = loss.new_tensor(1.0)
            frame_weight_mean = loss.new_tensor(1.0)
        else:
            sample_weights = sample_weights.to(device=device, dtype=loss.dtype).flatten()
            if sample_weights.numel() != batch:
                raise ValueError(
                    f"sample_weights must have shape ({batch},), got {tuple(sample_weights.shape)}"
                )
            if not torch.isfinite(sample_weights).all() or (sample_weights <= 0).any():
                raise ValueError("sample_weights must be finite and strictly positive")

            mask = rand_span_mask.unsqueeze(-1).to(loss.dtype)
            weighted_mask = mask * sample_weights[:, None, None]
            denominator = mask.sum() * loss.shape[-1]
            flow_loss = (loss * weighted_mask).sum() / denominator.clamp_min(1e-8)
            frame_weight_mean = weighted_mask.sum() / mask.sum().clamp_min(1e-8)
            weight_mean = sample_weights.mean()
            weight_min = sample_weights.min()
            weight_max = sample_weights.max()

        # Auxiliary loss: multi-resolution STFT on one-step estimate
        aux_loss = torch.tensor(0.0, device=device)
        if self.auxiliary_loss_type == "mrstft" and self.training:
            # One-step denoising estimate: x1_hat = phi + (1-t) * pred
            with torch.no_grad():
                # Detach to avoid backprop through the estimate construction
                # (we only want gradients through pred, not through phi)
                t_broadcast = t  # already (B, 1, 1)
            x1_hat = phi + (1 - t_broadcast) * pred

            # Only compute on healthy (masked) region per sample
            # For efficiency, extract the longest contiguous healthy region
            # and batch-compute the STFT loss
            max_healthy_len = (rand_span_mask.sum(dim=1)).max().item()

            if max_healthy_len > 64:  # skip if too short for meaningful STFT
                healthy_preds = []
                healthy_targets = []
                for i in range(batch):
                    dys_len = dysarthric_lengths[i].item() if exists(dysarthric_lengths) else 0
                    end_len = min(lens[i].item(), seq_len)
                    h_pred = x1_hat[i, dys_len:end_len, :]
                    h_target = x1[i, dys_len:end_len, :]
                    healthy_preds.append(h_pred)
                    healthy_targets.append(h_target)

                # Pad to same length for batched STFT
                healthy_preds = pad_sequence(healthy_preds, batch_first=True)
                healthy_targets = pad_sequence(healthy_targets, batch_first=True)

                aux_loss = self.mrstft(healthy_preds, healthy_targets)

        total_loss = flow_loss + self.auxiliary_loss_weight * aux_loss

        loss_dict = {
            "flow_loss": flow_loss.detach(),
            "unweighted_flow_loss": unweighted_flow_loss.detach(),
            "aux_loss": aux_loss.detach(),
            "utility_weight_mean": weight_mean.detach(),
            "utility_weight_min": weight_min.detach(),
            "utility_weight_max": weight_max.detach(),
            "utility_frame_weight_mean": frame_weight_mean.detach(),
        }

        if rollout_objective is not None and rollout_weight > 0:
            content_loss, content_stats = rollout_objective(self, rollout_payload)
            total_loss = total_loss + rollout_weight * content_loss
            loss_dict.update(content_stats)
        else:
            loss_dict["output_ctc_loss"] = total_loss.detach().new_zeros(())
            loss_dict["rollout_samples"] = total_loss.detach().new_zeros(())

        return total_loss, cond, pred, loss_dict
