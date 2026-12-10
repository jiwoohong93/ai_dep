"""Verify the retained source, checkpoints, MovieLens files, and fixed split."""

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dee_mc.integrity import verify_original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        hashes = verify_original(ROOT / "original/AI_DEP_minimal")
        copied = hashlib.sha256((ROOT / "src/dee_mc/_glocal.py").read_bytes()).hexdigest()
        if copied != hashes["GLocal_K_torch.py"]:
            raise ValueError("Packaged GLocal-K differs from the preserved source")
        print(f"Verified {len(hashes)} source/data/checkpoint files and identical GLocal-K core.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Setup verification failed: {error}\nRun scripts/download_data.py and scripts/download_weights.py first.\n")


if __name__ == "__main__":
    main()
