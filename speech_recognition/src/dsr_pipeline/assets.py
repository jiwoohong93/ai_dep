"""Configure existing weights and inspect their availability without training."""
from __future__ import annotations

import argparse
import hashlib
from importlib.resources import files
import json
from pathlib import Path

from .config import DEFAULTS, check_config, load_config

ORIGINAL_U0_SHA256 = "a44a39bdb35d3aff871447ae7a397ad32e1d45cc05bc00c67129b503cec448fd"
VOCAB_SHA256 = "2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c"
U0_RELATIVE = "ckpts/utility_specialist_rebuilt_v2/utility-uniform-s666/model_last.pt"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _write_new_json(path, value):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Config generation deliberately refuses to overwrite an existing run config.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def configure_main(argv=None):
    parser = argparse.ArgumentParser(description="Write a portable config pointing only to model assets.")
    parser.add_argument("--from-f5-repo", type=Path, help="Original checkout used only to locate its trained assets")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--front-asr", type=Path)
    parser.add_argument("--duration-predictor", type=Path)
    parser.add_argument("--training-config", type=Path)
    parser.add_argument("--vocab", type=Path)
    parser.add_argument("--audit-asr", default=DEFAULTS["audit_asr"])
    parser.add_argument("--vocoder", default=DEFAULTS["vocoder"])
    parser.add_argument("--mode", choices=("selective", "source", "always"), default="selective")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = dict(DEFAULTS, mode=args.mode, device=args.device)
    paths = {}
    if args.from_f5_repo:
        repo = args.from_f5_repo.expanduser().resolve()
        dr = repo / "src/f5_tts/dysarthric_reconstruction"
        paths.update(checkpoint=dr / U0_RELATIVE, front_asr=dr / "ckpts/content_encoder_ctc",
                     duration_predictor=dr / "ckpts/duration_predictor_ctc.pt")
        config["training_config"] = str(paths["checkpoint"].parent / "training_config.json")
        original_vocab = repo / "data/Emilia_ZH_EN_pinyin/vocab.txt"
        if original_vocab.is_file():
            paths["vocab_path"] = original_vocab
    for name in ("checkpoint", "front_asr", "duration_predictor", "training_config"):
        value = getattr(args, name)
        if value is not None:
            paths[name] = value
    if args.vocab:
        paths["vocab_path"] = args.vocab
    data = files("dsr_pipeline") / "data"
    config.setdefault("training_config", str(data / "generator_config.json"))
    paths.setdefault("vocab_path", Path(str(data / "f5_vocab.txt")))
    if args.checkpoint and not args.training_config:
        adjacent = args.checkpoint.expanduser().resolve().parent / "training_config.json"
        config["training_config"] = str(adjacent if adjacent.is_file() else data / "generator_config.json")
    config.update({name: str(path.expanduser().resolve()) for name, path in paths.items()})
    for name in ("audit_asr", "vocoder"):
        value = getattr(args, name)
        p = Path(value).expanduser()
        config[name] = str(p.resolve()) if p.exists() or p.is_absolute() or value.startswith((".", "~")) else value
    if args.mode != "source":
        missing = [name for name in ("checkpoint", "front_asr", "duration_predictor") if name not in config]
        if missing:
            parser.error("Supply --from-f5-repo or explicit paths for " + ", ".join(missing))
    path = _write_new_json(args.output, config)
    print(f"Created {path}")
    print("The config does not load or copy weights. Next: dsr check-assets --config " + str(path))
    return 0


def asset_status(config):
    local = [] if config.get("mode") == "source" else [
        "checkpoint", "training_config", "front_asr", "duration_predictor", "vocab_path"]
    public = ["audit_asr"] + ([] if config.get("mode") == "source" else ["vocoder"])
    result = []
    for name in local + public:
        value = config.get(name)
        if not value:
            result.append({"role": name, "status": "not_configured"})
        elif name in public and not Path(value).is_absolute() and not value.startswith((".", "~")):
            result.append({"role": name, "location": value, "status": "hub_id_not_resolved"})
        else:
            path = Path(value)
            item = {"role": name, "location": value, "status": "present" if path.exists() else "missing"}
            if path.is_file():
                item["bytes"] = path.stat().st_size
            if name == "vocab_path" and path.is_file():
                item.update(sha256=sha256(path), entries=len(path.read_text(encoding="utf-8").splitlines()))
                item["matches_bundled_checkpoint_vocab"] = item["sha256"] == VOCAB_SHA256
            result.append(item)
    return result


def check_main(argv=None):
    parser = argparse.ArgumentParser(description="Check assets; optionally load actual models or hash original U0.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--load", action="store_true", help="Load all models for the selected mode, without synthesizing")
    parser.add_argument("--device", help="Device override for --load")
    parser.add_argument("--verify-original-u0", action="store_true", help="Hash full original training checkpoint against the recorded hash; compact exports differ")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    report = {"mode": config["mode"], "assets": asset_status(config), "models_loaded": False,
              "speech_inference_tested": False}
    try:
        check_config(config)
        report["local_structure_valid"] = True
        if args.verify_original_u0:
            digest = sha256(config["checkpoint"])
            report["checkpoint_sha256"] = digest
            if digest != ORIGINAL_U0_SHA256:
                raise ValueError("Checkpoint differs from the recorded full U0 training file. An EMA-only export has a different file hash; this check is for the full original only.")
            report["matches_recorded_original_u0"] = True
        if args.load:
            from .engine import SelectiveReconstructor
            system = SelectiveReconstructor(config)
            report["models_loaded"] = True
            report["device"] = str(system.device)
        report["note"] = ("Model loading succeeded; synthesis, recognition accuracy and speed remain untested."
                          if args.load else "Local structure checked only. Hub IDs, tensor compatibility and speech inference remain unverified.")
    except (FileNotFoundError, ValueError, RuntimeError, ImportError, KeyError) as error:
        report["error"] = str(error)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def export_ema_main(argv=None):
    parser = argparse.ArgumentParser(description="Export original U0 EMA tensors without optimizer/raw model state.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    obj = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = {name: tensor for name, tensor in obj.get("ema_model_state_dict", {}).items()
             if name.startswith("ema_model.")}
    if "ema_model.transformer.text_embed.text_embed.weight" not in state:
        raise ValueError("Native-text EMA embedding missing; this is not the required U0 checkpoint")
    if any(name.startswith("ema_model.content_encoder.") for name in state):
        raise ValueError("Content-encoder checkpoint is not native-text U0")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental overwrite of an existing asset.
    with args.output.open("xb") as stream:
        torch.save({"ema_model_state_dict": state}, stream)
    print(f"Exported {args.output.resolve()} ({args.output.stat().st_size} bytes)")
    print("Tensor values preserved; the compact file hash differs from the full training checkpoint.")
    return 0
