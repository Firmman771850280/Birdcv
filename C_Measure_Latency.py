"""Measure standalone C inference latency on a fixed validation sample."""

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from C_YOLO_Tiling_Ablation import (
    FULL, TILED, file_hash, predict_frames, prepare_modules, prepare_weights,
    save_csv, sync, tile_candidates, validation_fingerprint,
)


def pipeline(model, image, method, device, merge):
    full = predict_frames(model, [image], device)[0]
    if method == FULL:
        return full
    boxes, scores = tile_candidates(model, image, device)
    return merge(np.concatenate([full[0], boxes]),
                 np.concatenate([full[1], scores]),
                 iou=float(method.rsplit(" ", 1)[-1]), limit=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--images", type=int, default=40)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "C_results"
    output.mkdir(parents=True, exist_ok=True)
    runtime = prepare_modules(root)
    os.environ["YOLO_CONFIG_DIR"] = str(runtime / "c_config")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from birdcv.data import read_rgb, read_split
    from birdcv.deep import load_yolo, merge

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    from assets import find_dataset
    data = find_dataset(root, runtime)
    validation = read_split(data, "val")
    indexes = np.random.default_rng(9517).choice(len(validation), args.images, replace=False)
    samples = [validation[int(index)] for index in indexes]
    frames = [read_rgb(sample.path) for sample in samples]
    weights = prepare_weights(root, runtime)
    model = load_yolo(weights)
    predict_frames(model, [frames[0]], args.device)
    tile_candidates(model, frames[0], args.device)
    for method in [FULL, *TILED.values()]:
        pipeline(model, frames[0], method, args.device, merge)
    sync(args.device)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)

    methods = [FULL, *TILED.values()]
    order_rng = np.random.default_rng(9517)
    records = []
    for index, (sample, image) in enumerate(zip(samples, frames, strict=True), 1):
        for order, method_index in enumerate(order_rng.permutation(len(methods)), 1):
            method = methods[int(method_index)]
            sync(args.device)
            start = time.perf_counter()
            pipeline(model, image, method, args.device, merge)
            sync(args.device)
            elapsed = time.perf_counter() - start
            records.append({"sample_order": index, "image": sample.path.name,
                            "execution_order": order, "method": method,
                            "inference_ms": elapsed * 1000})
        if index % 10 == 0 or index == len(samples):
            print(f"Standalone latency: {index}/{len(samples)} validation images", flush=True)

    rows = []
    for method in methods:
        times = np.asarray([record["inference_ms"] for record in records if record["method"] == method])
        rows.append({"method": method, "n_images": len(times),
                     "mean_ms": float(times.mean()),
                     "p95_ms": float(np.quantile(times, 0.95)),
                     "std_ms": float(times.std(ddof=0))})
    save_csv(output / "latency.csv", rows)
    save_csv(output / "latency_per_image.csv", records)
    metadata = {
        "split": "val", "available_images": len(validation), "sample_images": len(samples),
        "sampling_seed": 9517, "order_seed": 9517,
        "sample_ids": [sample.path.name for sample in samples],
        "sample_indexes_in_sorted_validation": [int(index) for index in indexes],
        "validation_fingerprint": validation_fingerprint(data, validation),
        "sample_fingerprint": validation_fingerprint(data, samples),
        "weight_sha256": file_hash(weights),
        "source_sha256": {
            "C_Measure_Latency.py": file_hash(Path(__file__).resolve()),
            "C_YOLO_Tiling_Ablation.py": file_hash(Path(__file__).with_name("C_YOLO_Tiling_Ablation.py")),
            "deep.py": file_hash(runtime / "birdcv/deep.py"),
        },
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchvision", "ultralytics", "numpy", "opencv-python")},
        "hardware": {"platform": platform.system(), "processor": platform.processor(),
                     "device": args.device, "threads": args.threads,
                     "actual_torch_threads": torch.get_num_threads(),
                     "gpu": torch.cuda.get_device_name(0) if str(args.device) != "cpu" else None},
        "protocol": f"{len(samples)} validation images sampled without replacement at seed 9517. Image decoding is completed before timing. Full inference, tile inference and each complete method are warmed up. Every method runs its own complete network calls and fusion; no predictions or measured components are shared across methods. For each image the four methods execute in a seed-shuffled order. CUDA is synchronized around each timed call when used. Timing includes detector preprocessing, network inference, coordinate filtering and fusion, and excludes disk decoding and metric evaluation.",
        "inference": {"imgsz": 512, "rect": False, "score_floor": 0.001,
                      "source_nms_iou": 0.5, "tile_fraction": 0.63,
                      "fusion_nms_iou": list(TILED), "max_det": 300},
        "standard_deviation": "Population standard deviation (ddof=0) of per-image latency.",
        "training": "No training and no test images are used.",
    }
    (output / "latency_experiment.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
