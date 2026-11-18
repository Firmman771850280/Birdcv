"""B-part HOG hard-negative mining ablation on the official validation split.

This add-on deliberately leaves the existing project notebook, the YOLO models,
shared evaluation and original HOG code unchanged. The two HOG variants share
all hyperparameters except the number of mining images (0 versus 250).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path


def write_csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


# Child processes read each validation image once and run both HOG versions.
_WORKER_MODELS = None


def init_worker(runtime, base_model, mined_model):
    global _WORKER_MODELS
    import sys
    sys.path.insert(0, runtime)
    import cv2
    import torch
    from birdcv.hog import HOGDetector
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _WORKER_MODELS = [HOGDetector.load(base_model)]
    if mined_model is not None:
        _WORKER_MODELS.append(HOGDetector.load(mined_model))


def predict_one(image_path):
    import time
    from birdcv.data import read_rgb
    image = read_rgb(Path(image_path))
    results = []
    for model in _WORKER_MODELS:
        start = time.perf_counter()
        result = model(image)
        seconds = time.perf_counter() - start
        results.append((result, seconds))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--mode", choices=["cached", "refit"], default="refit",
                        help="cached: compare against the team's existing mined HOG checkpoint; "
                             "refit: fit both variants now in the same environment")
    parser.add_argument("--seed", type=int, default=9517)
    parser.add_argument("--hard-images", type=int, default=250)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel CPU processes for HOG validation inference")
    parser.add_argument("--reuse-recorded-mined-validation", action="store_true",
                        help="Fast mode: use the project's previously verified mined HOG validation summary; "
                             "only run fresh no-mining inference")
    parser.add_argument("--reuse-baseline", action="store_true",
                        help="Reuse an existing no-mining HOG model from this output folder")
    parser.add_argument("--smoke-images", type=int, default=None,
                        help="For debugging only. Results on a subset MUST NOT be included in the report.")
    args = parser.parse_args()

    root = args.root.resolve()
    work = root / ".birdcv_runtime"
    if not (work / "birdcv" / "hog.py").is_file():
        parser.error("Missing .birdcv_runtime/birdcv/hog.py; run the main notebook first.")
    sys.path.insert(0, str(work))
    import cv2
    import numpy as np
    import sklearn
    import torch
    from birdcv.data import read_split
    from birdcv.evaluate import predict
    from birdcv.hog import HOGDetector, fit
    from birdcv.metrics import average_precision, calibrate, operating_points, summarize

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    from assets import find_dataset
    data = find_dataset(root, work)
    if not (data / "images" / "val").is_dir():
        parser.error(f"Official dataset was not found at {data}")
    train = read_split(data, "train")
    val = read_split(data, "val")
    if len(train) != 1369 or len(val) != 291:
        parser.error("Expected all 1369 official training and 291 validation images.")
    if args.smoke_images is not None:
        if not (1 <= args.smoke_images <= len(val)):
            parser.error("--smoke-images must be between 1 and 291")
        val = val[:args.smoke_images]
        print("SMOKE RUN: partial validation subset. Do NOT report these metrics.", flush=True)

    output = (args.output or work / "hog_ablation").resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {data}", flush=True)
    print(f"Training set: {len(train)} images; validation: {len(val)} images", flush=True)
    print(f"Mode: {args.mode}; seed={args.seed}; threads={args.threads}", flush=True)

    baseline_path = output / "hog_without_mining.npz"
    if args.reuse_baseline:
        if not baseline_path.is_file():
            parser.error(f"No earlier baseline model found at {baseline_path}")
        baseline = HOGDetector.load(baseline_path)
        baseline_info = {"positive_windows": 8663, "negative_windows": 8214, "hard_negatives": 0}
        baseline_seconds = None
        print("Reusing the earlier no-mining baseline model", flush=True)
    else:
        start = time.perf_counter()
        baseline, baseline_info = fit(train, args.seed, hard_images=0)
        baseline_seconds = time.perf_counter() - start
        if baseline_info["hard_negatives"] != 0:
            raise RuntimeError("Baseline unexpectedly contains mined negatives")
        np.savez(baseline_path, weights=baseline.weights, bias=baseline.bias)
        print(f"No-mining HOG fitted in {baseline_seconds:.1f} s", flush=True)

    if args.mode == "refit":
        start = time.perf_counter()
        mined, mined_info = fit(train, args.seed, hard_images=args.hard_images)
        mined_seconds = time.perf_counter() - start
        mined_path = output / "hog_with_mining_refit.npz"
        np.savez(mined_path, weights=mined.weights, bias=mined.bias)
        print(f"Mined HOG refitted in {mined_seconds:.1f} s", flush=True)
        model_source = "fresh refit in the same environment"
    else:
        artifacts = Path(os.environ.get("BIRDCV_ARTIFACT_DIR", str(work / "artifacts_v2")))
        checkpoint = artifacts / "models" / "model.npz"
        record = artifacts / "training" / "hog.json"
        if not checkpoint.is_file() or not record.is_file():
            parser.error("Cached mined HOG checkpoint and training.json missing; use --mode refit")
        mined_info = json.loads(record.read_text(encoding="utf-8"))
        if (mined_info.get("seed") != args.seed or
                mined_info.get("mining_images") != args.hard_images or
                mined_info.get("hard_negatives", 0) <= 0):
            parser.error("The original HOG checkpoint does not match the experiment settings")
        mined = HOGDetector.load(checkpoint)
        mined_path = checkpoint
        mined_seconds = mined_info.get("seconds")
        model_source = "original team's recorded checkpoint; training environment may differ"
        print("Using original mined HOG model; NOT treating original training time as a new benchmark.", flush=True)

    methods = {"HOG without hard-negative mining": baseline,
               "HOG with hard-negative mining": mined}
    if args.reuse_recorded_mined_validation:
        if args.mode != "cached" or args.smoke_images is not None:
            parser.error("Recorded mined validation can only be reused in cached mode on all 291 images")
        print("Reading original mined validation metrics; only the no-mining model will be inferred anew.", flush=True)
        methods = {"HOG without hard-negative mining": baseline}
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.workers == 1:
        detections, times = predict(methods, val, "clean", args.seed, args.threads)
    else:
        names = list(methods)
        detections = {name: [] for name in names}
        times = {name: [] for name in names}
        print(f"Running HOG validation in {args.workers} parallel CPU processes", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers,
               initializer=init_worker, initargs=(str(work), str(baseline_path),
                                                     None if args.reuse_recorded_mined_validation else str(mined_path))) as pool:
            for index, result in enumerate(pool.map(predict_one, [str(s.path) for s in val], chunksize=1), 1):
                for name, (prediction, seconds) in zip(names, result, strict=True):
                    detections[name].append(prediction)
                    times[name].append(seconds)
                if index % 30 == 0 or index == len(val):
                    print(f"Parallel validation: {index}/{len(val)}", flush=True)
        times = {name: np.asarray(measurements) for name, measurements in times.items()}
    truth = [sample.boxes for sample in val]
    result_rows, image_rows = [], []
    for name, predictions in detections.items():
        ap50, _, _ = average_precision(predictions, truth, 0.50)
        ap75, _, _ = average_precision(predictions, truth, 0.75)
        threshold = calibrate(predictions, truth)
        rows = operating_points(predictions, val, threshold)
        values = summarize(rows)
        result_rows.append({
            "method": name, "split": "val", "evaluated_images": len(val),
            "ap50": ap50, "ap75": ap75, "validation_threshold": threshold,
            "precision": values["precision"], "recall": values["recall"], "f1": values["f1"],
            "tp": values["tp"], "fp": values["fp"], "fn": values["fn"],
            "count_mae": values["count_mae"],
            "small_recall": values["small_recall"],
            "empty_false_alarm_rate": values["empty_false_alarm_rate"],
            "inference_seconds": float(times[name].sum()),
            "mean_ms_per_image": float(times[name].mean() * 1000),
        })
        image_rows.extend({"method": name, **row} for row in rows)
    if args.reuse_recorded_mined_validation:
        validation_path = artifacts / "validation" / "hog_validation.csv"
        if not validation_path.is_file():
            parser.error("Original validation.csv is missing")
        with validation_path.open(encoding="utf-8-sig", newline="") as stream:
            original = [row for row in csv.DictReader(stream)
                        if row.get("method") == "HOG + SVM" and row.get("condition") == "validation"]
        if len(original) != 1 or int(original[0]["images"]) != 291:
            parser.error("Expected exactly one complete original mined HOG validation record")
        saved = original[0]
        result_rows.append({
            "method": "HOG with hard-negative mining", "split": "val", "evaluated_images": 291,
            "ap50": float(saved["map50"]), "ap75": float(saved["ap75"]),
            "validation_threshold": float(saved["validation_threshold"]),
            "precision": float(saved["precision"]), "recall": float(saved["recall"]),
            "f1": float(saved["f1"]), "tp": int(saved["tp"]), "fp": int(saved["fp"]),
            "fn": int(saved["fn"]), "count_mae": float(saved["count_mae"]),
            "small_recall": float(saved["small_recall"]),
            "empty_false_alarm_rate": float(saved["empty_false_alarm_rate"]),
            "inference_seconds": None, "mean_ms_per_image": None,
        })
    write_csv(output / "hog_ablation_validation.csv", result_rows)
    write_csv(output / "hog_ablation_per_image.csv", image_rows)
    without, with_mining = result_rows
    deltas = {k: with_mining[k] - without[k] for k in
              ["ap50", "ap75", "precision", "recall", "f1", "count_mae", "small_recall", "empty_false_alarm_rate"]}
    metadata = {
        "scope": "Official validation split only; NO test-set tuning or testing in this add-on",
        "report_ready": args.smoke_images is None,
        "note": ("This is a partial smoke test, not a reportable result."
                 if args.smoke_images is not None else
                 "A single-seed HOG ablation; do not infer causality beyond these configurations."),
        "mode": args.mode, "mined_checkpoint_source": model_source,
        "mined_validation_source": ("original verified evaluation/validation.csv"
                                    if args.reuse_recorded_mined_validation else "fresh validation inference"),
        "seed": args.seed, "mining_images": args.hard_images,
        "baseline_train_seconds_this_run": baseline_seconds,
        "mined_train_seconds": mined_seconds,
        "mined_training_time_comparable": args.mode == "refit",
        "initial_positive_windows": baseline_info.get("positive_windows"),
        "initial_negative_windows": baseline_info.get("negative_windows"),
        "mined_training_record": mined_info,
        "software": {"python": sys.version.split()[0], "platform": platform.platform(),
                     "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                     "opencv": cv2.__version__, "torch": torch.__version__},
        "metrics": result_rows,
        "delta_with_minus_without": deltas,
        "interpretation": "Positive delta AP50 means mining helps on this validation set; negative means it hurts.",
    }
    (output / "hog_ablation_summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\nVALIDATION comparison (no test data used):", flush=True)
    for row in result_rows:
        print(f"{row['method']}: AP50={row['ap50']:.6f}, recall={row['recall']:.6f}, F1={row['f1']:.6f}", flush=True)
    print(f"delta AP50 with-minus-without = {deltas['ap50']:+.6f}", flush=True)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
