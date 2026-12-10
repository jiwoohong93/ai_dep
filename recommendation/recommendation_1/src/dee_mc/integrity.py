"""Read-only verification of the original package, including restored data."""

import hashlib
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_original(root):
    root = Path(root).resolve()
    results = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe source path: {name}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing original file {name}. Run scripts/download_data.py and scripts/download_weights.py first.")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Original file checksum mismatch: {name}")
        results[name] = actual
    return results
