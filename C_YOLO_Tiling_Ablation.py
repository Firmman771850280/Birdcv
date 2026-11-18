"""Compare full-frame YOLO and three tile-fusion settings on validation images."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch


FULL = "YOLO11n full"
TILED = {value: f"YOLO11n tiles NMS {value:.1f}" for value in (0.4, 0.5, 0.6)}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_modules(root):
    """Use the canonical notebook implementations when runtime files are absent."""
    runtime = root / ".birdcv_runtime"
    notebook = json.loads((root / "COMP9517_BirdCV_RunAll.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if source.startswith("%%writefile .birdcv_runtime/birdcv/"):
            header, body = source.split("\n", 1)
            path = root / header.split(maxsplit=1)[1]
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body.rstrip() + "\n", encoding="utf-8")
    initializer = runtime / "birdcv" / "__init__.py"
    if not initializer.exists():
        initializer.write_text("", encoding="utf-8")
    sys.path.insert(0, str(runtime))
    return runtime


def prepare_weights(root, runtime):
    # The integrated cache verifier has already authenticated all fitted model bytes.
    artifacts = Path(os.environ.get("BIRDCV_ARTIFACT_DIR", str(runtime / "artifacts_v2")))
    path = artifacts / "models" / "best.pt"
    manifest = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
    if file_hash(path) != manifest["files"]["models/best.pt"]:
        raise ValueError("Integrated model checksum mismatch")
    return path


def sync(device):
    if str(device) != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def predict_frames(model, frames, device):
    outputs = model.predict(
        source=[np.ascontiguousarray(frame[:, :, ::-1]) for frame in frames],
        imgsz=512, rect=False, device=device, conf=0.001, iou=0.5,
        max_det=300, verbose=False,
    )
    return [(item.boxes.xyxy.cpu().numpy(), item.boxes.conf.cpu().numpy()) for item in outputs]


def tile_candidates(model, image, device):
    height, width = image.shape[:2]
    tile_h = min(height, max(32, round(0.63 * height)))
    tile_w = min(width, max(32, round(0.63 * width)))
    starts_y = sorted({0, height - tile_h})
    starts_x = sorted({0, width - tile_w})
    origins = [(x, y) for y in starts_y for x in starts_x]
    frames = [image[y:y + tile_h, x:x + tile_w] for x, y in origins]
    outputs = predict_frames(model, frames, device)
    boxes, scores = [], []
    for (x, y), (local, confidence) in zip(origins, outputs, strict=True):
        center = (local[:, :2] + local[:, 2:]) / 2
        size = local[:, 2:] - local[:, :2]
        own_x = (center[:, 0] + x >= width / 2) == (x > 0) if len(starts_x) > 1 else True
        own_y = (center[:, 1] + y >= height / 2) == (y > 0) if len(starts_y) > 1 else True
        keep = own_x & own_y & (size[:, 0] <= 0.25 * width) & (size[:, 1] <= 0.25 * height)
        if x > 0:
            keep &= local[:, 0] >= 3
        if y > 0:
            keep &= local[:, 1] >= 3
        if x + tile_w < width:
            keep &= local[:, 2] <= tile_w - 3
        if y + tile_h < height:
            keep &= local[:, 3] <= tile_h - 3
        boxes.append(local[keep] + np.array([x, y, x, y], dtype=np.float32))
        scores.append(confidence[keep])
    return np.concatenate(boxes), np.concatenate(scores)


def validation_fingerprint(data, samples):
    digest = hashlib.sha256()
    for sample in samples:
        for path in (sample.path, data / "labels" / "val" / (sample.path.stem + ".txt")):
            relative = path.relative_to(data).as_posix()
            digest.update((relative + "\0" + file_hash(path) + "\n").encode("utf-8"))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path("C_results"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = prepare_modules(root)
    os.environ["YOLO_CONFIG_DIR"] = str(runtime / "c_config")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from birdcv.data import read_rgb, read_split
    from birdcv.deep import load_yolo, merge
    from birdcv.metrics import average_precision, calibrate, operating_points, summarize

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    from assets import find_dataset
    data = find_dataset(root, runtime)
    samples = read_split(data, "val")
    if args.limit is not None:
        samples = samples[:args.limit]
    weights = prepare_weights(root, runtime)
    model = load_yolo(weights)
    warm = read_rgb(samples[0].path)
    predict_frames(model, [warm], args.device)
    tile_candidates(model, warm, args.device)
    sync(args.device)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)

    methods = [FULL, *TILED.values()]
    predictions = {method: [] for method in methods}
    elapsed = {method: [] for method in methods}
    for index, sample in enumerate(samples, 1):
        image = read_rgb(sample.path)
        sync(args.device)
        start = time.perf_counter()
        full = predict_frames(model, [image], args.device)[0]
        sync(args.device)
        full_seconds = time.perf_counter() - start
        predictions[FULL].append(full)
        elapsed[FULL].append(full_seconds)

        start = time.perf_counter()
        tile_boxes, tile_scores = tile_candidates(model, image, args.device)
        all_boxes = np.concatenate([full[0], tile_boxes])
        all_scores = np.concatenate([full[1], tile_scores])
        sync(args.device)
        tile_seconds = time.perf_counter() - start
        for iou, method in TILED.items():
            start = time.perf_counter()
            fused = merge(all_boxes, all_scores, iou=iou, limit=300)
            merge_seconds = time.perf_counter() - start
            predictions[method].append(fused)
            elapsed[method].append(full_seconds + tile_seconds + merge_seconds)
        if index % 30 == 0 or index == len(samples):
            print(f"Validation: {index}/{len(samples)} images", flush=True)

    truths = [sample.boxes for sample in samples]
    thresholds = {method: calibrate(predictions[method], truths) for method in methods}
    summary, per_image, curves = [], [], []
    for method in methods:
        ap50, precision, recall = average_precision(predictions[method], truths)
        ap75, _, _ = average_precision(predictions[method], truths, 0.75)
        rows = operating_points(predictions[method], samples, thresholds[method])
        durations = np.asarray(elapsed[method])
        summary.append({
            "condition": "validation", "method": method, "map50": ap50, "ap75": ap75,
            "validation_threshold": float(thresholds[method]), **summarize(rows),
            "inference_seconds": float(durations.sum()),
            "mean_ms": float(durations.mean() * 1000),
            "p95_ms": float(np.quantile(durations, 0.95) * 1000),
        })
        per_image.extend({"method": method, **row, "inference_ms": float(duration * 1000)}
                         for row, duration in zip(rows, durations, strict=True))
        curves.extend({"method": method, "precision": float(p), "recall": float(r)}
                      for p, r in zip(precision, recall, strict=True))
    save_csv(output / "validation.csv", summary)
    save_csv(output / "per_image.csv", per_image)
    save_csv(output / "precision_recall.csv", curves)
    with (output / "predictions_validation.jsonl").open("w", encoding="utf-8") as stream:
        for method in methods:
            for sample, (boxes, scores) in zip(samples, predictions[method], strict=True):
                stream.write(json.dumps({"method": method, "image": sample.path.name,
                                         "boxes_xyxy": boxes.tolist(), "scores": scores.tolist()}) + "\n")

    tie_order = {TILED[0.5]: 0, FULL: 1, TILED[0.4]: 2, TILED[0.6]: 3}
    selected = min(summary, key=lambda row: (-row["map50"], tie_order[row["method"]]))
    source_files = [Path(__file__).resolve(), *sorted((runtime / "birdcv").glob("*.py"))]
    metadata = {
        "split": "val", "images": len(samples), "pilot": args.limit is not None,
        "selected_method": selected["method"],
        "selection": "Maximum validation AP50; exact ties prefer the original NMS 0.5 configuration.",
        "weight_file": str(weights),
        "weight_sha256": file_hash(weights),
        "validation_fingerprint": validation_fingerprint(data, samples),
        "source_sha256": {path.name: file_hash(path) for path in source_files},
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchvision", "ultralytics", "numpy", "opencv-python", "Pillow")},
        "hardware": {"platform": platform.system(), "processor": platform.processor(),
                     "device": args.device, "threads": args.threads,
                     "actual_torch_threads": torch.get_num_threads(),
                     "gpu": torch.cuda.get_device_name(0) if str(args.device) != "cpu" else None},
        "inference": {"imgsz": 512, "rect": False, "score_floor": 0.001,
                      "source_nms_iou": 0.5, "max_det": 300,
                      "tile_fraction": 0.63, "tile_origins": "four corners",
                      "quadrant_ownership": True, "max_tile_box_fraction": 0.25,
                      "interior_edge_margin_pixels": 3, "fusion_nms_iou": list(TILED)},
        "preprocessing": "All sources use rect=False at 512 pixels. Full-frame predictions are computed separately once and reused unchanged in all fused methods.",
        "timing": "Measured after warm-up; excludes image decoding and evaluation. Full uses its standalone call. Each fused latency is the shared measured full call plus tile preparation/inference/filtering and its own measured NMS. Network calls are reused across NMS settings, not independently repeated timing trials.",
        "evaluation": "Original score-ordered one-to-one matching, 101-point AP50/AP75; each method calibrates its operating threshold by validation F1. Small birds retain original relative-area definition < (32/512)^2.",
        "training": "No training; frozen group checkpoint. No test images are read.",
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Selected:", selected["method"], flush=True)


if __name__ == "__main__":
    main()
