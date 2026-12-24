"""Training, validation-only selection, and the held-out robustness benchmark."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import shutil
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from birdcv.data import audit, read_rgb, read_split
from birdcv.deep import DeepDetector, merge, train
from birdcv.hog import HOGDetector, scan
from birdcv.hog_training import UNWEIGHTED, UNMINED, MINED, fit_variants
from birdcv.metrics import average_precision, calibrate, operating_points, summarize

METHODS = ('HOG + SVM', 'YOLO11n full', 'YOLO11n tile fusion')
SHORT_YOLO = "YOLO11n 12-epoch reference"
LONG_YOLO = "YOLO11n 30-epoch budget"
BROAD_HOG = "Mined HOG, 500-box limit"
RELAXED_HOG = "Mined HOG, NMS 0.55 and 500-box limit"
PRETRAINED_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
PRETRAINED_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
CONDITIONS = {
    'clean': {},
    'blur_mild': {'kernel': 5, 'sigma': 1.2},
    'blur_strong': {'kernel': 11, 'sigma': 2.5},
    'low_light_mild': {'brightness': 0.70, 'noise_sd': 2.5},
    'low_light_strong': {'brightness': 0.40, 'noise_sd': 5.0},
}


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(data, samples, split):
    """Hash the images and annotations in split order using relative paths."""
    result = hashlib.sha256()
    for sample in samples:
        for path in [sample.path, Path(data) / 'labels' / split / (sample.path.stem + '.txt')]:
            result.update(
                (
                    path.relative_to(data).as_posix()
                    + '\0'
                    + hashlib.sha256(path.read_bytes()).hexdigest()
                    + '\n'
                ).encode()
            )
    return result.hexdigest()


def perturb(image, condition, name, seed=9517):
    """Apply the chosen degradation with consistent noise for a given image."""
    config = CONDITIONS[condition]
    if 'kernel' in config:
        return cv2.GaussianBlur(image, (config['kernel'],) * 2, sigmaX=config['sigma'])
    if 'brightness' in config:
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(f'{seed}/{name}'.encode()).digest()[:8], 'little')
        )
        return np.clip(
            config['brightness'] * image + rng.normal(0, config['noise_sd'], image.shape), 0, 255
        ).astype(np.uint8)
    return image


def read_predictions(path, samples, methods=METHODS):
    """Read complete saved predictions in the same order as the annotations."""
    expected = {s.path.name for s in samples}
    groups = {m: {} for m in methods}
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            m, name = r['method'], r['image']
            if m not in groups or name not in expected or name in groups[m]:
                raise ValueError('Invalid/duplicate cached prediction')
            boxes = np.array(r['boxes_xyxy'], dtype=np.float32).reshape(-1, 4)
            scores = np.array(r['scores'], dtype=np.float32)
            if (
                len(boxes) != len(scores)
                or not np.isfinite(boxes).all()
                or not np.isfinite(scores).all()
            ):
                raise ValueError('Invalid boxes/scores')
            groups[m][name] = (boxes, scores)
    if any(set(group) != expected for group in groups.values()):
        raise ValueError('Incomplete prediction coverage')
    return {m: [group[s.path.name] for s in samples] for m, group in groups.items()}


def metric_rows(predictions, samples, thresholds, condition):
    """Compute ranked AP and fixed-threshold counts for each method."""
    summary = []
    per_image = []
    curves = []
    truth = [s.boxes for s in samples]
    for method, values in predictions.items():
        ap, p, r = average_precision(values, truth)
        ap75, _, _ = average_precision(values, truth, 0.75)
        counts = operating_points(values, samples, thresholds[method])
        summary.append(
            {
                'condition': condition,
                'method': method,
                'map50': ap,
                'ap75': ap75,
                'validation_threshold': (
                    thresholds[method] if np.isfinite(thresholds[method]) else None
                ),
                **summarize(counts),
            }
        )
        per_image.extend({'condition': condition, 'method': method, **row} for row in counts)
        curves.extend(
            {'condition': condition, 'method': method, 'precision': float(x), 'recall': float(y)}
            for x, y in zip(p, r)
        )
    return summary, per_image, curves


def fit_hog(data, run, profile):
    run.mkdir(parents=True, exist_ok=True)
    models, info = fit_variants(
        read_split(data, "train"),
        seed=profile["seed"],
        hard_images=profile["hard_images"],
        mining_rounds=profile["mining_rounds"],
        contrast_floor=profile["contrast_floor"],
        workers=profile["hog_workers"],
    )
    for index, model in enumerate(models.values()):
        model.save(run / f"variant_{index}.npz")
    save_json(run / "training.json", info)


def fit_yolo(data, run, weights, profile, device):
    train(
        SimpleNamespace(
            data=data,
            output=run,
            weights=weights,
            device=device,
            threads=5,
            epochs=profile["epochs"],
            size=profile["size"],
            batch=profile["batch"],
            freeze=None,
            seed=profile["yolo_seed"],
            training_overrides=profile["training_overrides"],
        )
    )


def write_predictions(path, samples, groups):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for name, predictions in groups.items():
            for item, (boxes, scores) in zip(samples, predictions, strict=True):
                record = {
                    "method": name,
                    "image": item.path.name,
                    "boxes_xyxy": boxes.tolist(),
                    "scores": scores.tolist(),
                }
                stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def inference_checkpoint(source, destination, size):
    """Keep the fitted network while removing trainer state and machine-local paths."""
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    network = checkpoint.get("ema") or checkpoint["model"]
    network.pt_path = "best.pt"
    network.args = {"task": "detect", "imgsz": size}
    if hasattr(network, "criterion"):
        network.criterion = None
    if "yaml_file" in network.yaml:
        network.yaml["yaml_file"] = Path(network.yaml["yaml_file"]).name
    torch.save({"model": network, "train_args": network.args}, destination)


def validate(data, hog_run, yolo_run, legacy, profile, device, destination, legacy_audit=None):
    """Select models, fusion NMS and confidence thresholds on the validation split."""
    samples = read_split(data, "val")
    truths = [sample.boxes for sample in samples]
    hog = [HOGDetector.load(hog_run / f"variant_{index}.npz") for index in range(3)]
    hog_configs = {
        UNWEIGHTED: (hog[0], 0.4, 300),
        UNMINED: (hog[1], 0.4, 300),
        MINED: (hog[2], 0.4, 300),
        BROAD_HOG: (hog[2], 0.4, 500),
        RELAXED_HOG: (hog[2], 0.55, 500),
    }
    size = profile["size"]
    new_weights = yolo_run / "fit/weights/best.pt"
    models = {LONG_YOLO: DeepDetector(new_weights, size, device)}
    if legacy:
        models[SHORT_YOLO] = DeepDetector(legacy / "best.pt", size, device)
    # Select the checkpoint by full-image AP50 before comparing fusion thresholds.
    full_predictions = {name: [] for name in models}
    tile_predictions = {name: {iou: [] for iou in profile["fusion_options"]} for name in models}
    groups = {name: [] for name in hog_configs}
    audit_indices = set(
        np.random.default_rng(41249).choice(len(samples), min(36, len(samples)), replace=False)
    )
    proposal_audit = []

    def hog_frame(item):
        i, sample = item
        return scan(
            read_rgb(sample.path),
            hog,
            truth=sample.boxes if i in audit_indices else None,
            postprocessing=list(hog_configs.values()),
        )

    with ThreadPoolExecutor(max_workers=profile["hog_workers"]) as pool:
        for i, (local, audits) in enumerate(pool.map(hog_frame, enumerate(samples))):
            for name, value in zip(hog_configs, local, strict=True):
                groups[name].append(value)
            if audits:
                proposal_audit.append(audits)
            image = read_rgb(samples[i].path)
            for name, model in models.items():
                # Compare fusion thresholds on identical full-image and tile proposals.
                full, boxes, scores = model.fusion_inputs(image)
                full_predictions[name].append(full)
                for iou, predictions in tile_predictions[name].items():
                    predictions.append(merge(boxes, scores, iou=iou))
            if (i + 1) % 60 == 0 or i + 1 == len(samples):
                print(f"Validation: {i + 1}/{len(samples)} images", flush=True)
    full_ap = {
        name: average_precision(predictions, truths)[0]
        for name, predictions in full_predictions.items()
    }
    checkpoint = max(full_ap, key=full_ap.get)
    groups.update(full_predictions)
    tile_names = {iou: f"YOLO11n tile fusion (NMS {iou:.2f})" for iou in profile["fusion_options"]}
    groups.update(
        {tile_names[iou]: predictions for iou, predictions in tile_predictions[checkpoint].items()}
    )
    thresholds = {name: calibrate(predictions, truths) for name, predictions in groups.items()}
    rows, _, _ = metric_rows(groups, samples, thresholds, "validation")
    accuracy = {row["method"]: row["map50"] for row in rows}
    selected_hog = max(hog_configs, key=accuracy.get)
    # If the AP is exactly tied, prefer the established 0.60 setting.
    selected_iou = max(tile_names, key=lambda iou: (accuracy[tile_names[iou]], iou == 0.6))
    selection = dict(
        zip(METHODS, [selected_hog, checkpoint, tile_names[selected_iou]], strict=True)
    )
    save_csv(destination / "validation/validation.csv", rows)
    write_predictions(destination / "validation/predictions_validation.jsonl", samples, groups)
    proposal_rows = []
    if legacy_audit:
        proposal_rows.append(
            {
                "method": "Original HOG implementation",
                "images": legacy_audit["images"],
                **{
                    k: legacy_audit[k]
                    for k in ["gt", "all_anchors", "per_scale_top100", "global_top2200"]
                },
                "post_nms_limit": legacy_audit["post_nms_top300"],
                "template_score_error": "",
            }
        )
    for index, name in enumerate(hog_configs):
        records = [frame[index] for frame in proposal_audit]
        proposal_rows.append(
            {
                "method": name,
                "images": len(records),
                **{
                    key: sum(frame[key] for frame in records)
                    for key in [
                        "gt",
                        "all_anchors",
                        "per_scale_top100",
                        "global_top2200",
                        "post_nms_limit",
                    ]
                },
                "template_score_error": max(frame["template_score_error"] for frame in records),
            }
        )
    save_csv(destination / "validation/proposal_coverage.csv", proposal_rows)
    (destination / "models").mkdir(exist_ok=True)
    model, iou, cap = hog_configs[selected_hog]
    HOGDetector(model.weights, model.bias, model.contrast_floor, iou, cap).save(
        destination / "models/model.npz"
    )
    picked_weights = new_weights if checkpoint == LONG_YOLO else legacy / "best.pt"
    public_weights = destination / "models/best.pt"
    inference_checkpoint(picked_weights, public_weights, size)
    # Confirm that publishing only the fitted network preserves its prediction.
    preview = read_rgb(samples[0].path)
    reference = models[checkpoint].full(preview)
    exported = DeepDetector(public_weights, size, device).full(preview)
    for expected, actual in zip(reference, exported, strict=True):
        np.testing.assert_array_equal(expected, actual)
    hog_info = json.loads((hog_run / "training.json").read_text(encoding="utf-8"))
    yolo_info = json.loads((yolo_run / "training.json").read_text(encoding="utf-8"))
    # Keep identifiers and the measured configuration; omit paths to the training machine.
    yolo_info.pop("weights", None)
    yolo_info.update(initial_weights="yolo11n.pt", initial_weights_sha256=PRETRAINED_SHA256)
    save_json(destination / "training/hog.json", hog_info)
    save_json(destination / "training/yolo_30.json", yolo_info)
    shutil.copy2(yolo_run / "fit/results.csv", destination / "training/yolo_30.csv")
    if legacy:
        shutil.copy2(legacy / "results.csv", destination / "training/yolo_12.csv")
        short_info = json.loads((legacy / "training.json").read_text(encoding="utf-8"))
        short_info.pop("weights", None)
        save_json(destination / "training/yolo_12.json", short_info)
    yolo_seconds = yolo_info["seconds"] if checkpoint == LONG_YOLO else short_info["seconds"]
    training = dict(zip(METHODS, [hog_info["seconds"], yolo_seconds, yolo_seconds], strict=True))
    config = {
        "validation_selection": selection,
        "fusion_nms_iou": selected_iou,
        "thresholds": {
            method: thresholds[name] if np.isfinite(thresholds[name]) else None
            for method, name in selection.items()
        },
        "validation_fingerprint": fingerprint(data, samples, "val"),
        "training_seconds": training,
        "hog_postprocessing": {
            "nms_iou": iou,
            "max_detections": cap,
            "contrast_floor": model.contrast_floor,
        },
    }
    save_json(destination / "validation/selection.json", config)
    print("Selected on validation:", selection, flush=True)
    for row in rows:
        print(f"  {row['method']}: AP50 {row['map50']:.4f}, AP75 {row['ap75']:.4f}", flush=True)
    return config


def benchmark(data, destination, profile, device, selection):
    """Run each selected detector independently under all five locked conditions."""
    samples = read_split(data, "test")
    model = HOGDetector.load(destination / "models/model.npz")
    deep = DeepDetector(
        destination / "models/best.pt", profile["size"], device, selection["fusion_nms_iou"]
    )
    detectors = dict(zip(METHODS, [model, deep.full, deep.tiled], strict=True))
    thresholds = {
        method: value if value is not None else float("inf")
        for method, value in selection["thresholds"].items()
    }
    rng = random.Random(profile["seed"])
    summary, all_images = [], []
    for condition in CONDITIONS:
        warm = perturb(read_rgb(samples[0].path), condition, samples[0].path.name, profile["seed"])
        for detector in detectors.values():
            detector(warm)
            detector(warm)
        predictions = {method: [] for method in METHODS}
        timings = {method: [] for method in METHODS}
        for index, sample in enumerate(samples, 1):
            # Decode and degrade images outside the timer. Synchronize GPU calls for wall time.
            image = perturb(read_rgb(sample.path), condition, sample.path.name, profile["seed"])
            for method in rng.sample(METHODS, len(METHODS)):
                sync = device != "cpu" and method != METHODS[0]
                if sync:
                    torch.cuda.synchronize()
                started = time.perf_counter()
                prediction = detectors[method](image)
                if sync:
                    torch.cuda.synchronize()
                timings[method].append((time.perf_counter() - started) * 1000)
                predictions[method].append(prediction)
            if index % 60 == 0 or index == len(samples):
                print(f"{condition}: {index}/{len(samples)} images", flush=True)
        rows, images, _ = metric_rows(predictions, samples, thresholds, condition)
        for row in rows:
            elapsed = np.asarray(timings[row["method"]])
            row.update(
                train_seconds=selection["training_seconds"][row["method"]],
                mean_ms=float(elapsed.mean()),
                median_ms=float(np.median(elapsed)),
                p95_ms=float(np.quantile(elapsed, 0.95)),
                inference_seconds=float(elapsed.sum() / 1000),
            )
        for index, row in enumerate(images):
            row["inference_ms"] = timings[row["method"]][index % len(samples)]
        summary.extend(rows)
        all_images.extend(images)
        write_predictions(destination / f"test/predictions_{condition}.jsonl", samples, predictions)
        print(
            f"{condition} AP50:",
            {row["method"]: round(row["map50"], 4) for row in rows},
            flush=True,
        )
    save_csv(destination / "test/test_metrics.csv", summary)
    save_csv(destination / "test/test_per_image.csv", all_images)
    installed = {
        package.metadata["Name"].lower(): package.version
        for package in importlib.metadata.distributions()
    }
    versions = {
        name: installed.get(name)
        for name in ["torch", "torchvision", "numpy", "opencv-python", "ultralytics"]
    }
    save_json(
        destination / "test/test_protocol.json",
        {
            **selection,
            "test_fingerprint": fingerprint(data, samples, "test"),
            "dataset_audit": audit(data),
            "conditions": CONDITIONS,
            "platform": platform.system(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "device": device,
            "gpu": torch.cuda.get_device_name() if device != "cpu" else None,
            "versions": versions,
            "torch_threads": torch.get_num_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "timing": "Standalone detector calls, two warm-ups and CUDA synchronization. HOG uses the CPU.",
        },
    )


def reproduce(data, destination, work, profile, device, legacy=None):
    """Fit each detector, freeze its validation settings and evaluate the held-out split."""
    from assets import download

    destination.mkdir(parents=True, exist_ok=False)
    training = destination / "fit"
    yolo_dir, hog_dir = training / "yolo", training / "hog"
    weights = download(PRETRAINED_URL, work / "downloads/yolo11n.pt", PRETRAINED_SHA256)
    fit_yolo(data, yolo_dir, weights, profile, device)
    fit_hog(data, hog_dir, profile)
    choose = validate(data, hog_dir, yolo_dir, legacy, profile, device, destination)
    benchmark(data, destination, profile, device, choose)
