"""Restore the three fixed checkpoints from GitHub Releases, with SHA-256 checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import urllib.request

from download_data import sha256_file, _write_missing_atomically

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = "original/AI_DEP_minimal/results_torch/FINAL_fairness_N2/models"
MODEL_NAMES = {"model_001.pt", "model_002.pt", "mf_model.pt"}
DOWNLOAD_BASE = "https://github.com/thdwpfl/dee-mc/releases/download/v1.0.0/"


def load_entries(manifest: Path):
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if document["download_base"] != DOWNLOAD_BASE:
        raise ValueError("Unexpected checkpoint release URL")
    entries = document["files"]
    if len(entries) != 3 or {e["asset"] for e in entries} != MODEL_NAMES:
        raise ValueError("Expected exactly the three released checkpoints")
    for entry in entries:
        if entry["path"] != f"{MODEL_DIR}/{entry['asset']}":
            raise ValueError("Unexpected checkpoint destination")
        digest = entry["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid checkpoint SHA-256")
        if not isinstance(entry["bytes"], int) or not 0 < entry["bytes"] <= 100 * 1024**2:
            raise ValueError("Invalid checkpoint size")
    return entries


def destination(root: Path, entry):
    root = root.resolve()
    path = root / entry["path"]
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe checkpoint path: {entry['path']}")
    return path


def matches(path: Path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and sha256_file(path) == entry["sha256"]


def missing_entries(root: Path, entries):
    missing = []
    for entry in entries:
        path = destination(root, entry)
        if not path.exists():
            missing.append(entry)
        elif not matches(path, entry):
            raise ValueError(f"Existing checkpoint differs; it was not overwritten: {entry['path']}")
    return missing


def download(entry, target: Path):
    request = urllib.request.Request(DOWNLOAD_BASE + entry["asset"], headers={"User-Agent": "DEE-MC/1.0"})
    size = 0
    with urllib.request.urlopen(request, timeout=60) as response, target.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            size += len(chunk)
            if size > entry["bytes"]:
                raise ValueError(f"Oversized download: {entry['asset']}")
            output.write(chunk)


def install(root: Path, entries, from_directory: Path | None = None):
    pending = missing_entries(root, entries)
    if not pending:
        return 0
    with tempfile.TemporaryDirectory(prefix="dee_mc_weights_") as temporary:
        verified = []
        for entry in pending:
            source = (from_directory or Path(temporary)) / entry["asset"]
            if from_directory is None:
                print(f"Downloading {entry['asset']} ({entry['bytes']:,} bytes)", flush=True)
                download(entry, source)
            if not matches(source, entry):
                raise ValueError(f"Checkpoint size/SHA-256 mismatch: {entry['asset']}")
            verified.append((entry, source))
        # Validate every incoming file before installing any of them.
        for entry, source in verified:
            path = destination(root, entry)
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_missing_atomically(path, source.read_bytes(), entry["sha256"])
    if missing_entries(root, entries):
        raise ValueError("Checkpoint installation incomplete")
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-directory", type=Path, help="Use an offline folder containing the three release assets")
    args = parser.parse_args()
    try:
        count = install(ROOT, load_entries(ROOT / "weights.json"), args.from_directory)
        print(f"All three checkpoint hashes verified; installed {count} file(s).")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Checkpoint setup failed: {error}\n")


if __name__ == "__main__":
    main()
