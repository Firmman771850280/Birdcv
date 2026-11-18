"""Run both trained detectors on a single image and save boxes and overlays."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from .data import read_rgb
from .deep import DeepDetector
from .hog import HOGDetector
from .visualize import outlined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Verified V2 artifact directory, or its models subdirectory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(5)
    artifacts = args.weights.parent if args.weights.name == "models" else args.weights
    metadata = json.loads((artifacts / "experiment.json").read_text())
    thresholds = json.loads((artifacts / "test/test_protocol.json").read_text())["thresholds"]
    from v2_experiments import METHODS
    HOG, FULL, TILED = METHODS
    profile = metadata["profile"]
    from v2_assets import signature, verify
    verify(artifacts, signature(Path(__file__).resolve().parent.parent, profile))
    deep = DeepDetector(artifacts / "models/best.pt", profile["size"], args.device, profile["fusion_nms_iou"])
    hog = HOGDetector.load(artifacts / "models/model.npz")
    image = read_rgb(args.image)
    full, tiled = deep.both(image)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for key, method, (boxes, scores) in (
        ("hog", HOG, hog(image)), ("yolo_full", FULL, full), ("yolo_tiles", TILED, tiled),
    ):
        threshold = thresholds[method]
        keep = scores >= (threshold if threshold is not None else float("inf"))
        boxes, scores = boxes[keep], scores[keep]
        outlined(image, boxes, ["#50ff8c"] * len(scores)).save(args.output / f"{key}.png")
        records.append({"method": method, "count": len(boxes), "threshold": threshold,
                        "boxes_xyxy": boxes.tolist(), "scores": scores.tolist()})
        print(f"{method}: {len(boxes)} bird detections")
    (args.output / "detections.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
