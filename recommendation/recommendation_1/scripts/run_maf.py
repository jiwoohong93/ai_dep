"""Run the MAF adapter using included checkpoints, without retraining."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from MAF.algorithms.inprocessing.DEEMC import DEEMC
from dee_mc.runner import json_safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--config", default="configs/maf.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/run")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new directory to preserve prior results")
    algorithm = DEEMC(project_root=ROOT, config_path=args.config, device=args.device)
    baseline, fair = algorithm.run()
    report_path = algorithm.write_report(args.output)
    print(json.dumps(json_safe({"algorithm": "DEE-MC", "report": report_path,
                               "native": algorithm.report["native"],
                               "maf_metrics_per_model": len(fair),
                               "native_criteria_met": algorithm.report["native_criteria_met"]}), indent=2))
    if not algorithm.report["native_criteria_met"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
