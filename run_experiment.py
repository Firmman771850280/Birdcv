"""Notebook worker entry point."""

import argparse
import json
import os
from pathlib import Path
import shutil
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = json.loads(parser.parse_args().config.read_text(encoding="utf-8"))
    root, work = Path(config["root"]), Path(config["work"])
    os.environ.update(
        YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(work / "ultralytics")
    )

    import cv2
    import numpy as np
    import torch
    from assets import find_dataset
    from birdcv.data import audit
    from experiment import reproduce, save_json
    from presentation import live_examples, replay, training_plot
    from result_bundle import BUNDLE_NAME, export_bundle, obtain, signature, verify

    cv2.setNumThreads(1)
    torch.set_num_threads(5)
    profile = config["profile"]
    experiment_signature = signature(work / "source", profile)
    device = "0" if config["worker_device"] == "0" and torch.cuda.is_available() else "cpu"
    print(f"Live inference device: {'CUDA' if device == '0' else 'CPU'}", flush=True)
    runtime_versions = {"numpy": np.__version__, "opencv": cv2.__version__}
    print(
        f"Worker imports: NumPy {runtime_versions['numpy']}, OpenCV {runtime_versions['opencv']}.",
        flush=True,
    )
    retrain = config["retrain"]
    if retrain:
        data = find_dataset(root, work)
        fresh = work / f"reproduction-{time.time_ns()}"
        # Ultralytics may generate label caches. Keep those writes in this run's workspace.
        prepared = fresh / "data"
        for section in ("images", "labels"):
            shutil.copytree(
                data / section,
                prepared / section,
                ignore=shutil.ignore_patterns("*.cache", "*.npy"),
            )
        manifest = data / "dataset_manifest.csv"
        if manifest.is_file():
            shutil.copy2(manifest, prepared / manifest.name)
        data = prepared
        results = fresh / "results"
        reproduce(data, results, work, profile, device)
        export = export_bundle(results, fresh / BUNDLE_NAME, profile, experiment_signature)
        save_json(fresh / "export_info.json", export)
        print(
            "Saved the complete training/evaluation result ZIP in the reproduction workspace.",
            flush=True,
        )
    else:
        results = obtain(
            root, work, config["artifact_sha256"], experiment_signature, config["artifact_url"]
        )
        data = find_dataset(root, work)

    verify(results, experiment_signature)
    audit_record = audit(data)
    counts = {split: value["images"] for split, value in audit_record["splits"].items()}
    print("Dataset audited.", counts, flush=True)
    display = work / "display" / f"run-{time.time_ns()}"
    display.mkdir(parents=True)
    samples, predictions, thresholds, protocol = replay(results, data, display)
    training_plot(results, display)
    figures = live_examples(
        results, data, display, samples, predictions, thresholds, device, profile, protocol
    )
    save_json(
        work / "last_result.json",
        {
            "status": "complete",
            "artifact_directory": results.relative_to(work).as_posix(),
            "display_directory": display.relative_to(work).as_posix(),
            "figures": figures,
            "retrained": retrain,
            "fusion_nms_iou": protocol["fusion_nms_iou"],
            "live_device": device,
            "runtime_versions": runtime_versions,
            "verified_metric_rows": 15,
        },
    )
    print(
        f"Complete. Verified 15 metric rows and inferred {len(figures)} new examples.", flush=True
    )


if __name__ == "__main__":
    main()
