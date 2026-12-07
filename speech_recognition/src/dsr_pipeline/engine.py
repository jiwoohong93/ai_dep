"""Speech reconstruction and recognition with the single-U0 selection policy."""
from __future__ import annotations

import io
import json
import tempfile
from contextlib import contextmanager
import time
from pathlib import Path

from .config import POLICY_VERSION, check_config, local_whisper_features
from .policy import normalize, selection, word_error


@contextmanager
def _tokenizer_source(name, version):
    """Adapt list-format special tokens to v4 while preserving checkpoint token IDs."""
    folder = Path(name).expanduser()
    if version.split('.', 1)[0] != '4' or not folder.is_dir():
        yield name, {}
        return
    configs = {}
    for filename in ('special_tokens_map.json', 'tokenizer_config.json'):
        path = folder / filename
        if path.is_file():
            configs[filename] = json.loads(path.read_text(encoding='utf-8'))
    if not any(isinstance(cfg.get('extra_special_tokens'), list) for cfg in configs.values()):
        yield name, {}
        return

    tokens = {}
    named = {}
    for cfg in configs.values():
        extra = cfg.get('extra_special_tokens', [])
        entries = list(cfg.get('additional_special_tokens') or [])
        if isinstance(extra, dict):
            named.update(extra)
        else:
            entries.extend(extra or [])
        for item in entries:
            if isinstance(item, str):
                tokens.setdefault(item, item)
            else:
                from tokenizers import AddedToken
                flags = {k: item[k] for k in ('single_word', 'lstrip', 'rstrip', 'normalized', 'special') if k in item}
                flags.setdefault('special', True)
                tokens[item['content']] = AddedToken(item['content'], **flags)
    options = {'extra_special_tokens': named, 'additional_special_tokens': list(tokens.values())}

    # An old special_tokens_map may overwrite even an explicitly empty dict
    # passed to from_pretrained. Hide its two converted keys during loading.
    legacy = configs.get('special_tokens_map.json', {})
    if not isinstance(legacy.get('extra_special_tokens'), list):
        yield name, options
        return
    with tempfile.TemporaryDirectory(prefix='dsr_whisper_tokenizer_') as tmp:
        view = Path(tmp)
        for asset in folder.iterdir():
            if asset.name != 'special_tokens_map.json':
                (view / asset.name).symlink_to(asset.resolve(), target_is_directory=asset.is_dir())
        retained = {k: v for k, v in legacy.items() if k not in ('extra_special_tokens', 'additional_special_tokens')}
        (view / 'special_tokens_map.json').write_text(json.dumps(retained), encoding='utf-8')
        yield str(view), options


def load_processor(name, multilingual=True):
    # Use saved component loaders, not ProcessorMixin chat-template discovery.
    import transformers
    from transformers import WhisperFeatureExtractor, WhisperProcessor, WhisperTokenizer
    p = Path(name).expanduser()
    if (p.is_absolute() or str(name).startswith(('.', '~'))) and not p.is_dir():
        raise FileNotFoundError(p)
    kw = {'local_files_only': True} if p.is_dir() else {}
    tokenizer_class = WhisperTokenizer
    tokenizer_files = {}
    if p.is_dir():
        features = WhisperFeatureExtractor.from_dict(local_whisper_features(p))
        vocab, merges = p / 'vocab.json', p / 'merges.txt'
        unified = p / 'tokenizer.json'
        if vocab.is_file() and merges.is_file():
            # Older Whisper loaders open these two files directly. Supply both
            # paths even if a saved tokenizer_config contains a null path.
            if 'vocab_file' in getattr(WhisperTokenizer, 'vocab_files_names', {}):
                tokenizer_files = dict(vocab_file=str(vocab), merges_file=str(merges))
        elif unified.is_file():
            # Transformers 4 has a distinct fast class; newer releases also
            # expose the tokenizers-backed implementation under WhisperTokenizer.
            tokenizer_class = getattr(transformers, 'WhisperTokenizerFast', WhisperTokenizer)
            tokenizer_files = dict(tokenizer_file=str(unified))
        else:
            raise FileNotFoundError(
                f'Whisper tokenizer vocabulary not found in {p}: '
                'expected tokenizer.json or both vocab.json and merges.txt')
    else:
        features = WhisperFeatureExtractor.from_pretrained(name, **kw)
    with _tokenizer_source(name, getattr(transformers, '__version__', '')) as (source, special_options):
        tokenizer = tokenizer_class.from_pretrained(
            source, language='english' if multilingual else None,
            task='transcribe' if multilingual else None, **kw, **tokenizer_files, **special_options)
    processor_class = WhisperProcessor
    if (getattr(WhisperProcessor, 'tokenizer_class', None) == 'WhisperTokenizer'
            and tokenizer_class is not WhisperTokenizer
            and tokenizer_class is getattr(transformers, 'WhisperTokenizerFast', None)):
        # In Transformers 4.51.3 the processor declares only the slow class,
        # although batch_decode simply delegates to the supplied tokenizer.
        class FastWhisperProcessor(WhisperProcessor):
            tokenizer_class = ('WhisperTokenizer', 'WhisperTokenizerFast')

        processor_class = FastWhisperProcessor
    return processor_class(feature_extractor=features, tokenizer=tokenizer)


class WhisperReader:
    def __init__(self, name, device, dtype):
        import torch
        from transformers import WhisperForConditionalGeneration
        self.model = WhisperForConditionalGeneration.from_pretrained(
            name, torch_dtype=dtype,
            **({'local_files_only': True} if Path(name).is_dir() else {}),
        ).to(device).eval().requires_grad_(False)
        # Current checkpoints advertise this in generation_config. Older
        # checkpoints may keep it on model.config or only expose vocabulary size.
        self.is_multilingual = getattr(self.model.generation_config, 'is_multilingual', None)
        if self.is_multilingual is None:
            self.is_multilingual = getattr(self.model.config, 'is_multilingual', None)
        if self.is_multilingual is None:
            self.is_multilingual = self.model.config.vocab_size != 51864
        self.processor = load_processor(name, multilingual=self.is_multilingual)
        self.device = device
        self.dtype = next(self.model.model.encoder.conv1.parameters()).dtype
        # Match the paper's front/audit loaders rather than the later CTC scorer.
        self.model.generation_config.language = 'english' if self.is_multilingual else None
        self.model.generation_config.task = 'transcribe' if self.is_multilingual else None
        self.model.generation_config.forced_decoder_ids = None
        self.model.generation_config.suppress_tokens = []

    def features(self, waveform16, long_form=False):
        kw = dict(sampling_rate=16000, return_tensors='pt', do_normalize=False)
        if long_form:
            kw.update(truncation=False, padding='longest', return_attention_mask=True)
        return self.processor.feature_extractor(waveform16.cpu().numpy(), **kw)

    def transcribe(self, waveform16):
        import torch
        long_form = waveform16.numel() > 30 * 16000
        features = self.features(waveform16, long_form)
        kwargs = dict(input_features=features.input_features.to(device=self.device, dtype=self.dtype),
                      do_sample=False)
        if self.is_multilingual:
            kwargs.update(language='en', task='transcribe')
        if long_form:
            # Whole-recording long-form decoding; never truncate at 30 s.
            kwargs.update(return_timestamps=True, attention_mask=features.attention_mask.to(self.device))
        with torch.inference_mode():
            ids = self.model.generate(**kwargs)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def load_renderer(config, device):
    import torch
    from f5_tts.model import DiT
    from f5_tts.model.utils import get_tokenizer
    from f5_tts.dysarthric_reconstruction.cfm import CFM
    cfg = check_config(config)
    tokenizer = cfg.get('tokenizer', 'pinyin')
    if config.get('vocab_path'):
        vocabulary, count = get_tokenizer(config['vocab_path'], 'custom')
    elif tokenizer == 'custom':
        vocabulary, count = get_tokenizer(cfg['tokenizer_path'], 'custom')
    else:
        vocabulary, count = get_tokenizer('Emilia_ZH_EN', tokenizer)
    model = CFM(
        transformer=DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512,
                        conv_layers=4, text_num_embeds=count, mel_dim=100),
        mel_spec_kwargs=dict(n_fft=1024, hop_length=256, win_length=1024,
                             n_mel_channels=100, target_sample_rate=24000, mel_spec_type='vocos'),
        vocab_char_map=vocabulary, reconstruction_mode=True, use_text=True, use_content=False,
    )
    obj = torch.load(config['checkpoint'], map_location='cpu', weights_only=True)
    if 'ema_model_state_dict' not in obj:
        raise ValueError('Expected the original U0 EMA checkpoint; no silent raw-weight substitution')
    state = {k.removeprefix('ema_model.'): v for k, v in obj['ema_model_state_dict'].items()
             if k.startswith('ema_model.')}
    if 'transformer.text_embed.text_embed.weight' not in state or any(k.startswith('content_encoder.') for k in state):
        raise ValueError('Checkpoint is not native-text U0')
    allowed = {'mel_spec.mel_stft.mel_scale.fb', 'mel_spec.mel_stft.spectrogram.window'}
    missing, unexpected = model.load_state_dict({k: v for k, v in state.items() if k not in allowed}, strict=False)
    if set(missing) - allowed or unexpected:
        raise RuntimeError(f'Checkpoint mismatch: missing={missing}; unexpected={unexpected}')
    del obj, state
    return model.to(device).float().eval().requires_grad_(False)


def load_vocoder(name, device):
    import torch
    from vocos import Vocos
    if Path(name).is_dir():
        model = Vocos.from_hparams(str(Path(name) / 'config.yaml'))
        model.load_state_dict(torch.load(Path(name) / 'pytorch_model.bin', map_location='cpu', weights_only=True))
    else:
        model = Vocos.from_pretrained(name)
    return model.to(device).float().eval().requires_grad_(False)


def pcm16_roundtrip(waveform):
    """Reproduce saved-WAV auditing without requiring a temporary file."""
    import soundfile as sf
    import torch
    buf = io.BytesIO()
    sf.write(buf, waveform.detach().cpu().float().numpy().reshape(-1), 24000, format='WAV', subtype='PCM_16')
    contents = buf.getvalue()
    buf.seek(0)
    audio, _ = sf.read(buf, dtype='float32')
    return torch.from_numpy(audio.copy()), contents


class SelectiveReconstructor:
    def __init__(self, config):
        import torch
        self.config = dict(config)
        check_config(self.config)
        self.mode = config.get('mode', 'selective')
        if self.mode not in {'source', 'selective', 'always'}:
            raise ValueError(f'Unknown pipeline mode: {self.mode}')
        if config.get('front_dtype', 'float32') != 'float32':
            raise ValueError('The recovered front ASR uses float32')
        if config.get('audit_dtype', 'float16') not in {'float16', 'float32'}:
            raise ValueError('audit_dtype must be float16 or float32')
        device = torch.device(config.get('device', 'cuda:0'))
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA was requested but is unavailable')
            torch.cuda.set_device(device)
        self.device = device
        audit_dtype = torch.float16 if device.type == 'cuda' and config.get('audit_dtype', 'float16') == 'float16' else torch.float32
        self.audit = WhisperReader(config['audit_asr'], device, audit_dtype)
        self.last_record = None
        if self.mode == 'source':
            return
        self.front = WhisperReader(config['front_asr'], device, torch.float32)
        self.generator = load_renderer(config, device)
        self.vocoder = load_vocoder(config['vocoder'], device)
        from f5_tts.dysarthric_reconstruction.content import DurationPredictor
        obj = torch.load(config['duration_predictor'], map_location='cpu', weights_only=True)
        self.duration = DurationPredictor(obj['content_dim'], hidden=obj.get('hidden', 256))
        self.duration.load_state_dict(obj['state_dict'])
        self.duration.to(device).float().eval().requires_grad_(False)

    def _render(self, wave24, wave16, text):
        import torch
        with torch.inference_mode():
            features = self.front.features(wave16).input_features.to(device=self.device, dtype=self.front.dtype)
            length = max(1, min(1500, round(wave16.numel() / 320)))
            states = self.front.model.model.encoder(features).last_hidden_state[:, :length]
            lengths = torch.tensor([length], device=self.device)
            target_frames = int(self.duration.predict_frames(states.float(), lengths)[0])
            source = self.generator.mel_spec(wave24.to(self.device).unsqueeze(0)).permute(0, 2, 1)
            source_frames = source.shape[1]
            total_frames = max(source_frames + target_frames, len(text) + 1, source_frames + 1)
            if total_frames > self.config['max_total_frames']:
                return None, dict(reason='source_only_frame_limit', source_frames=source_frames, predicted_frames=target_frames)
            generated, _ = self.generator.sample(
                cond=source, text=[text], duration=total_frames,
                lens=torch.tensor([source_frames], device=self.device),
                steps=self.config['steps'], cfg_type=self.config['cfg_type'],
                cfg_strength=self.config['cfg_strength'], sway_sampling_coef=self.config['sway'],
                seed=self.config['seed'], max_duration=self.config['max_total_frames'], use_epss=True,
            )
            suffix = generated[:, source_frames:].float().permute(0, 2, 1)
            wave = self.vocoder.decode(suffix).reshape(-1).cpu()
        return wave, dict(source_frames=source_frames, predicted_frames=target_frames, generated_frames=suffix.shape[-1])

    def predict_with_details(self, wav_path):
        import torch
        import torchaudio
        import soundfile as sf
        started = time.perf_counter()
        values, sr = sf.read(str(wav_path), dtype='float32', always_2d=True)
        wave = torch.from_numpy(values.mean(axis=1).copy())
        if not wave.numel() or not torch.isfinite(wave).all():
            raise ValueError(f'Empty or nonfinite recording: {wav_path}')
        wave16 = torchaudio.functional.resample(wave, sr, 16000) if sr != 16000 else wave
        seconds = wave.numel() / sr
        source_text = self.audit.transcribe(wave16)
        mode = self.config.get('mode', 'selective')
        record = dict(source_path=str(Path(wav_path).resolve()), seconds=seconds,
                      mode=mode,
                      decision_arithmetic=self.config.get('decision_arithmetic', 'legacy_float'),
                      source_audit_text=source_text, front_text=None, candidate_audit_text=None,
                      d_source=None, d_candidate=None, gain=None, generated=False, selected='source')
        chosen, candidate_bytes = source_text, None
        if mode == 'source':
            record['reason'] = 'source_baseline'
        elif not self.config['min_reconstruction_seconds'] <= seconds <= self.config['max_reconstruction_seconds']:
            record['reason'] = 'source_only_outside_paper_duration'
        else:
            front_text = self.front.transcribe(wave16)
            record['front_text'] = front_text
            generate, _, dx, _ = selection(front_text, source_text,
                pre=self.config['pre_threshold'], post=self.config['post_threshold'],
                arithmetic=self.config.get('decision_arithmetic', 'legacy_float'))
            record['d_source'] = dx
            if mode == 'always' and normalize(front_text):
                generate = True
            if not generate:
                record['reason'] = 'source_only_empty_front' if dx is None else 'prefilter_skip'
            else:
                wave24 = torchaudio.functional.resample(wave, sr, 24000) if sr != 24000 else wave
                reconstructed, timing = self._render(wave24, wave16, front_text)
                record.update(timing)
                if reconstructed is not None:
                    if not reconstructed.numel() or not torch.isfinite(reconstructed).all():
                        raise RuntimeError('F5 produced empty/nonfinite audio')
                    audit_wave, candidate_bytes = pcm16_roundtrip(reconstructed)
                    candidate_text = self.audit.transcribe(torchaudio.functional.resample(audit_wave, 24000, 16000))
                    _, accept, dx, dy = selection(front_text, source_text, candidate_text,
                        pre=self.config['pre_threshold'], post=self.config['post_threshold'],
                        arithmetic=self.config.get('decision_arithmetic', 'legacy_float'))
                    if mode == 'always':
                        accept = True
                    record.update(generated=True, candidate_audit_text=candidate_text, d_candidate=dy,
                                  gain=dx-dy, selected='reconstruction' if accept else 'source',
                                  reason=('unconditional_reconstruction' if mode == 'always' else
                                          'margin_accept' if accept else 'margin_reject'))
                    if accept:
                        chosen = candidate_text
        record.update(raw_hypos=chosen, elapsed_seconds=time.perf_counter()-started)
        self.last_record = record
        return chosen, record, candidate_bytes if record['selected'] == 'reconstruction' else None

    def predict(self, wav_path: str) -> str:
        return self.predict_with_details(wav_path)[0]
