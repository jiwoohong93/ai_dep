"""Command dispatcher; help, configuration and scoring need no ML imports."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="dsr", description="Dysarthric reconstruction followed by ASR")
    parser.add_argument("command", nargs="?", choices=("configure", "check-assets", "export-ema", "run", "score", "group-score"))
    if not argv or argv[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    args = parser.parse_args(argv[:1])
    if args.command == "configure":
        from .assets import configure_main as action
    elif args.command == "check-assets":
        from .assets import check_main as action
    elif args.command == "export-ema":
        from .assets import export_ema_main as action
    elif args.command == "run":
        from .runner import main as action
    elif args.command == "group-score":
        from .group_evaluation import main as action
    else:
        from .evaluation import main as action
    try:
        result = action(argv[1:])
        return result if isinstance(result, int) else 0
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
