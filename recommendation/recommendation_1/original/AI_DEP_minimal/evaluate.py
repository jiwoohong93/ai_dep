"""Load two GLocal-K SWA checkpoints + saved MF and evaluate, without training."""
import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from runtime import ROOT, blend, glocal_predict, load_glocal, load_inputs, metrics, mf_predict, read_json, require_finite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--report", type=Path, default=ROOT / "evaluation_latest.json")
    parser.add_argument("--reference", type=Path, help="Optional server-only historical predictions.npz comparison; never copied")
    parser.add_argument("--pairs", type=Path, help="Optional CSV with original user_id,movie_id columns")
    parser.add_argument("--scores", type=Path, help="CSV output for --pairs only; full prediction matrices are never saved")
    args = parser.parse_args()
    if bool(args.pairs) != bool(args.scores):
        parser.error("--pairs and --scores must be supplied together")
    started = perf_counter()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    config = read_json(ROOT / "inference_config.json")
    inputs = load_inputs(config)
    train_r, train_m, test_r, test_m, user_ids, movie_ids, _ = inputs
    tr = torch.from_numpy(train_r).to(device)
    tm = torch.from_numpy(train_m).to(device)
    predictions, checkpoint_checks = [], []
    for relative in config["glocal_checkpoints"]:
        print(f"Loading and inferring {relative}", flush=True)
        model, checks = load_glocal(ROOT / relative, config, len(movie_ids), len(user_ids), device)
        predictions.append(glocal_predict(model, tr, tm))
        checkpoint_checks.append(checks)
        del model
    mf, origin = mf_predict(ROOT / config["mf_checkpoint"], user_ids, movie_ids, config, device)
    prediction = blend(predictions, mf, config["blend_weight"])
    print("Evaluating freshly computed predictions", flush=True)
    result, dee_details = metrics(prediction, inputs, config["dee_threshold"])
    report = {"evaluated_utc": datetime.now(timezone.utc).isoformat(), "metrics": result,
              "success": bool(result["test_rmse"] < 0.82 and result["dee"] < 0.05),
              "criteria": {"test_rmse_strictly_less_than": 0.82, "dee_strictly_less_than": 0.05},
              "checks": {"checkpoint_loads": checkpoint_checks, "all_predictions_finite": True,
                         "mf_loaded_without_training": True, "glocal_training_calls": 0, "mf_training_calls": 0,
                         "saved_split_matches_original_matrix_sha256": True},
              "mf_origin": origin, "split": {"seed": config["split_seed"], "test_fraction": config["test_fraction"],
                                              "train_observed": int(train_m.sum()), "test_observed": int(test_m.sum()),
                                              "users": len(user_ids), "movies": len(movie_ids)},
              "formula": "float32(0.85 * float64(float32((float64(g1)+float64(g2))/2)) + 0.15 * float64(mf))",
              "clipping": [1.0, 5.0], "dee_threshold": config["dee_threshold"], "dee_details": dee_details,
              "environment": {"python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,
                              "platform": platform.platform(), "device": str(device), "threads": args.threads}}
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as reference:
            for key, expected in [("train_mask", train_m), ("test_mask", test_m)]:
                if key in reference and not np.array_equal(reference[key], expected):
                    raise ValueError(f"Historical reference split mismatch: {key}")
            for key in ["train_r", "train_m", "test_r", "test_m", "user_ids", "movie_ids"]:
                if key in reference and not np.array_equal(reference[key], {"train_r": train_r, "train_m": train_m, "test_r": test_r, "test_m": test_m, "user_ids": user_ids, "movie_ids": movie_ids}[key]):
                    raise ValueError(f"Historical reference split mismatch: {key}")
            key = "raw_prediction" if "raw_prediction" in reference else "prediction"
            old = reference[key]
            require_finite(old, "historical reference")
            old_metrics, _ = metrics(old, inputs, config["dee_threshold"])
            delta = prediction.astype(np.float64) - old.astype(np.float64)
            report["historical_reference_comparison"] = {
                "reference_filename": args.reference.name, "reference_key": key, "used_as_inference_input": False,
                "copied_into_package": False, "metrics_recomputed_from_reference": old_metrics,
                "new_minus_historical_rmse": result["test_rmse"] - old_metrics["test_rmse"],
                "new_minus_historical_dee": result["dee"] - old_metrics["dee"],
                "prediction_max_abs_difference": float(np.max(np.abs(delta))),
                "prediction_mean_abs_difference": float(np.mean(np.abs(delta)))}
    if args.pairs:
        users = {int(v): i for i, v in enumerate(user_ids)}
        movies = {int(v): i for i, v in enumerate(movie_ids)}
        from GLocal_K_torch import clip_predictions
        clipped = clip_predictions(prediction)
        with args.pairs.open(newline="") as src, args.scores.open("w", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=["user_id", "movie_id", "prediction"])
            writer.writeheader()
            for row in csv.DictReader(src):
                u, m = int(row["user_id"]), int(row["movie_id"])
                writer.writerow({"user_id": u, "movie_id": m, "prediction": float(clipped[movies[m], users[u]])})
    report["elapsed_seconds"] = perf_counter() - started
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"test_rmse": result["test_rmse"], "dee": result["dee"], "success": report["success"], "report": str(args.report)}, indent=2), flush=True)
    if not report["success"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
