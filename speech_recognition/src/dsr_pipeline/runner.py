"""Manifest inference with independent GPU workers and resumable decision logs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def manifest_rows(path, root=None):
    """Read audio identity only; reference/clinical columns never reach inference."""
    path = Path(path).resolve()
    root = Path(root).resolve() if root is not None else path.parent
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    else:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    result, seen = [], set()
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {number} must be an object")
        raw_id = row.get("id", row.get("sap_id", ""))
        ident = "" if raw_id is None else str(raw_id).strip()
        audio = row.get("audio_filepath") or row.get("sap_audio_path") or row.get("audio_path")
        if not ident or not audio or ident in seen:
            raise ValueError(f"Missing id/path or duplicate id in manifest row {number}: {ident!r}")
        source = Path(audio).expanduser()
        if not source.is_absolute():
            source = root / source
        source = source.resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        stat = source.stat()
        result.append(dict(id=ident, audio_path=str(source), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
        seen.add(ident)
    if not result:
        raise ValueError("Empty manifest")
    return result


def read_records(path):
    """Reject interrupted/corrupt logs instead of silently dropping utterances."""
    path = Path(path)
    if not path.exists():
        return []
    value = path.read_text(encoding="utf-8")
    if value and not value.endswith("\n"):
        raise ValueError(f"Incomplete final line in {path}; restore a complete log before resuming")
    result = []
    for number, line in enumerate(value.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Corrupt decision log {path}, line {number}: {error.msg}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Decision log {path}, line {number} is not an object")
        result.append(row)
    return result


def gpu_targets(value, environment=None):
    """Resolve logical GPU indices through an inherited CUDA visibility mask."""
    if value.strip().lower() == "cpu":
        return [None]
    indices = [part.strip() for part in value.split(",")]
    if not indices or not all(part.isdigit() for part in indices) or len(set(indices)) != len(indices):
        raise ValueError("--gpus must be 'cpu' or distinct logical indices, e.g. 0,1,2,3")
    indices = [int(part) for part in indices]
    if len(set(indices)) != len(indices):
        raise ValueError("--gpus contains duplicate logical indices")
    environment = os.environ if environment is None else environment
    inherited = environment.get("CUDA_VISIBLE_DEVICES")
    if inherited is None:
        return [str(index) for index in indices]
    visible = [part.strip() for part in inherited.split(",") if part.strip()]
    if not visible or visible == ["-1"] or any(index >= len(visible) for index in indices):
        raise ValueError(f"Requested GPU outside inherited CUDA_VISIBLE_DEVICES={inherited!r}; --gpus uses logical indices")
    return [visible[index] for index in indices]


def asset_identity(config):
    """Track local assets by file metadata; hash small config/tokenizer files."""
    result = {}
    keys = ("checkpoint", "training_config", "duration_predictor", "vocab_path", "front_asr", "audit_asr", "vocoder")
    for key in keys:
        value = config.get(key)
        if not value:
            continue
        path = Path(value).expanduser()
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(item for item in path.rglob("*") if item.is_file())
        else:
            result[key] = {"model_id": value}
            continue
        entries = []
        for file in files:
            stat = file.stat()
            row = dict(path=str(file.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            if stat.st_size <= 2 * 1024**2:
                row["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
            entries.append(row)
        result[key] = entries
    return result


def code_identity():
    root = Path(__file__).resolve().parent.parent
    result = {}
    for package in (root / "dsr_pipeline", root / "f5_tts"):
        for path in sorted(package.rglob("*.py")):
            result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def selected_audio_path(output, row, reconstructed):
    suffix = ".wav" if reconstructed else (Path(row["audio_path"]).suffix or ".audio")
    return Path(output) / "selected_audio" / (hashlib.sha256(row["id"].encode()).hexdigest() + suffix)


def worker(args):
    from .config import load_config
    from .engine import SelectiveReconstructor

    root = Path(args.output).resolve()
    config = load_config(root / "run_config.json")
    panel = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    assigned = [row for index, row in enumerate(panel) if index % args.shards == args.shard]
    saved = root / f"decisions.shard{args.shard}.jsonl"
    previous = read_records(saved) if args.resume else []
    expected = {row["id"]: row for row in assigned}
    found = set()
    for item in previous:
        ident = item["id"]
        if ident in found or ident not in expected or item["input_stat"] != expected[ident]:
            raise ValueError(f"Incompatible resumed result: {ident}")
        if args.save_audio and not Path(item.get("selected_path", "")).is_file():
            raise FileNotFoundError(f"Missing selected audio for resumed id {ident}")
        found.add(ident)
    todo = [row for row in assigned if row["id"] not in found]
    if not todo:
        return
    started = time.perf_counter()
    system = SelectiveReconstructor(config)
    print(f"Worker {args.shard}: models loaded in {time.perf_counter()-started:.1f}s; {len(todo)} recordings remaining", flush=True)
    with saved.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for row in todo:
            text, detail, candidate_bytes = system.predict_with_details(row["audio_path"])
            detail.update(id=row["id"], input_stat=row)
            if detail.get("raw_hypos") != text:
                raise ValueError(f"Engine transcript/record disagree for {row['id']}")
            if args.save_audio:
                reconstructed = detail["selected"] == "reconstruction"
                if reconstructed != (candidate_bytes is not None):
                    raise ValueError("Engine returned inconsistent selected audio")
                target = selected_audio_path(root, row, reconstructed)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".tmp")
                if reconstructed:
                    temporary.write_bytes(candidate_bytes)
                else:
                    shutil.copyfile(row["audio_path"], temporary)
                temporary.replace(target)
                detail["selected_path"] = str(target)
            stream.write(json.dumps(detail, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(f"[{args.shard}] {row['id']}: {detail['reason']} ({detail['elapsed_seconds']:.2f}s)", flush=True)


def collect_outputs(output, inputs, shards, wall_seconds):
    output = Path(output)
    expected = {row["id"]: row for row in inputs}
    records = {}
    for shard in range(shards):
        for row in read_records(output / f"decisions.shard{shard}.jsonl"):
            ident = row["id"]
            if ident in records:
                raise ValueError(f"Duplicate result: {ident}")
            if ident not in expected or row.get("input_stat") != expected[ident]:
                raise ValueError(f"Unexpected or mismatched input in result: {ident}")
            records[ident] = row
    if set(records) != set(expected):
        raise ValueError("Incomplete predictions; no recording may be skipped")
    for filename, key in (("predictions.csv", "raw_hypos"), ("source_predictions.csv", "source_audit_text")):
        destination = output / filename
        temporary = destination.with_name(filename + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "raw_hypos"])
            for row in inputs:
                writer.writerow([row["id"], records[row["id"]][key]])
        temporary.replace(destination)
    if all(row.get("selected_path") for row in records.values()):
        destination = output / "selected_manifest.csv"
        temporary = destination.with_name(destination.name + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "audio_filepath"])
            for row in inputs:
                writer.writerow([row["id"], records[row["id"]]["selected_path"]])
        temporary.replace(destination)
    counts = {}
    for row in records.values():
        counts[row["reason"]] = counts.get(row["reason"], 0) + 1
    summary = dict(population=len(inputs), generated=sum(bool(row["generated"]) for row in records.values()),
                   accepted=sum(row["selected"] == "reconstruction" for row in records.values()),
                   reasons=counts, invocation_wall_seconds=wall_seconds,
                   note="No labels used during inference. This summary does not measure recognition accuracy.")
    write_json(output / "summary.json", summary)
    return summary


def add_run_arguments(parser):
    parser.add_argument("--config", help="JSON configuration (required for the parent inference command)")
    parser.add_argument("--manifest", help="CSV or JSONL with id and audio_filepath/audio_path")
    parser.add_argument("--audio-root", "--audio_root", dest="audio_root", help="Relative audio paths resolve here; default: manifest directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", default="0", help="Logical GPU indices inside the current CUDA_VISIBLE_DEVICES mask, or cpu")
    parser.add_argument("--mode", choices=("selective", "source", "always"), help="Override configured reconstruction policy")
    parser.add_argument("--decision-arithmetic", choices=("legacy_float", "exact_counts"), help="Override configured threshold arithmetic")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-audio", "--save_audio", dest="save_audio", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--shards", type=int, default=1, help=argparse.SUPPRESS)
    return parser


def run(args):
    if args.worker:
        worker(args)
        return
    from .config import check_config, load_config

    if not args.config or not args.manifest:
        raise ValueError("--config and --manifest are required")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    config = load_config(args.config)
    if args.mode is not None:
        config["mode"] = args.mode
    if args.decision_arithmetic is not None:
        config["decision_arithmetic"] = args.decision_arithmetic
    targets = gpu_targets(args.gpus)
    config["device"] = "cpu" if targets == [None] else "cuda:0"
    check_config(config)
    inputs = manifest_rows(args.manifest, args.audio_root)
    if args.limit:
        inputs = inputs[:args.limit]
    output = Path(args.output).resolve()
    identity = dict(schema_version=1, config=config, inputs=inputs, gpu_targets=targets,
                    save_audio=args.save_audio, assets=asset_identity(config), code=code_identity())
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"{output} is nonempty; use --resume with matching settings or a new output directory")
        old = json.loads((output / "job.json").read_text(encoding="utf-8"))
        if old["fingerprint"] != fingerprint:
            raise ValueError("Resume settings, source code, assets, or input metadata differ; use a new output directory")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "job.json", dict(fingerprint=fingerprint, **identity))
        write_json(output / "run_config.json", config)
        write_json(output / "inputs.json", inputs)
    jobs = []
    started = time.perf_counter()
    try:
        for shard, target in enumerate(targets):
            command = [sys.executable, "-m", "dsr_pipeline.runner", "--worker", "--output", str(output),
                       "--shard", str(shard), "--shards", str(len(targets))]
            if args.save_audio:
                command.append("--save-audio")
            if args.resume:
                command.append("--resume")
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES="" if target is None else target)
            log = (output / f"worker{shard}.log").open("a" if args.resume else "w", encoding="utf-8")
            try:
                process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            except BaseException:
                log.close()
                raise
            jobs.append((process, log))
        statuses = [process.wait() for process, _ in jobs]
    except BaseException:
        for process, _ in jobs:
            if process.poll() is None:
                process.terminate()
        for process, _ in jobs:
            process.wait()
        raise
    finally:
        for _, log in jobs:
            log.close()
    if any(statuses):
        raise RuntimeError(f"Worker exit codes: {statuses}; inspect worker*.log. Partial predictions were not accepted.")
    summary = collect_outputs(output, inputs, len(targets), time.perf_counter()-started)
    print(json.dumps(summary, indent=2))
    print(f"Predictions: {output / 'predictions.csv'}")
    return summary


def main(argv=None):
    parser = add_run_arguments(argparse.ArgumentParser(description=__doc__))
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
