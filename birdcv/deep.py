"""Fine-tune YOLO11n and optionally recover small birds with overlapping tiles."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms

from .data import read_split


def load_yolo(weights):
    if "YOLO_CONFIG_DIR" not in os.environ:
        config_dir = Path("runs/ultralytics").resolve()
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "tensorboard": False})
    return YOLO(str(weights))


# Fit on train and select checkpoints on val; the trainer YAML deliberately omits test.
def train(args):
    torch.set_num_threads(args.threads)
    train_samples = read_split(args.data, "train")
    val_samples = read_split(args.data, "val")
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output / "training_data.yaml"
    config.write_text(
        f"path: {json.dumps(str(args.data.resolve()))}\n"
        "train: images/train\nval: images/val\nnames: {0: bird}\n",
        encoding="utf-8",
    )
    model = load_yolo(args.weights)
    start = time.perf_counter()
    overrides = getattr(args, "training_overrides", {})
    model.train(
        data=str(config.resolve()),
        project=str(args.output.resolve()),
        name="fit",
        exist_ok=True,
        epochs=args.epochs,
        imgsz=args.size,
        batch=args.batch,
        device=args.device,
        workers=0,
        seed=args.seed,
        freeze=args.freeze,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001,
        mosaic=overrides.get("mosaic", 0.5),
        close_mosaic=overrides.get("close_mosaic", 2),
        amp=False,
        patience=overrides.get("patience", 100),
        plots=overrides.get("plots", False),
        verbose=False,
    )
    summary = {
        "seconds": time.perf_counter() - start,
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "epochs": args.epochs,
        "size": args.size,
        "batch": args.batch,
        "freeze": args.freeze,
        "initial_weights": Path(args.weights).name,
        "seed": args.seed,
        "device": args.device,
        "requested_torch_threads": args.threads,
        "torch_threads_after_fit": torch.get_num_threads(),
        "training_overrides": overrides,
    }
    (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")


def merge(boxes, scores, iou=0.50, limit=300):
    """Suppress overlapping candidates after mapping them to the same image."""
    if not len(scores):
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), iou)[:limit].numpy()
    return boxes[keep], scores[keep]


class DeepDetector:
    """Run full-image and overlapping-tile inference with one checkpoint."""

    def __init__(self, weights, size=512, device="cpu", fusion_iou=0.6):
        self.model = load_yolo(weights)
        self.size = size
        self.device = device
        self.fusion_iou = fusion_iou

    def _predict(self, frames):
        # Ultralytics accepts uint8 BGR arrays. Keep a low score floor for AP.
        outputs = self.model.predict(
            source=[np.ascontiguousarray(frame[:, :, ::-1]) for frame in frames],
            imgsz=self.size,
            rect=False,
            device=self.device,
            conf=0.001,
            iou=0.50,
            max_det=300,
            verbose=False,
        )
        return [(p.boxes.xyxy.cpu().numpy(), p.boxes.conf.cpu().numpy()) for p in outputs]

    def full(self, image):
        return self._predict([image])[0]

    def fusion_inputs(self, image):
        """Return full-frame results and candidates to reuse across final NMS settings."""
        h, w = image.shape[:2]
        tile_h, tile_w = min(h, max(32, round(0.63 * h))), min(w, max(32, round(0.63 * w)))
        starts_y, starts_x = sorted({0, h - tile_h}), sorted({0, w - tile_w})
        tiles = [(x, y) for y in starts_y for x in starts_x]
        frames = [image] + [image[y : y + tile_h, x : x + tile_w] for x, y in tiles]
        full = self._predict([image])[0]
        tile_outputs = self._predict(frames[1:])
        boxes, scores = [full[0]], [full[1]]
        for (x, y), (local, confidence) in zip(tiles, tile_outputs, strict=True):
            center = (local[:, :2] + local[:, 2:]) / 2
            size = local[:, 2:] - local[:, :2]
            # Each tile owns its quadrant. Leave objects cut by an interior edge
            # and larger birds to the full frame.
            own_x = (center[:, 0] + x >= w / 2) == (x > 0) if len(starts_x) > 1 else True
            own_y = (center[:, 1] + y >= h / 2) == (y > 0) if len(starts_y) > 1 else True
            keep = own_x & own_y & (size[:, 0] <= 0.25 * w) & (size[:, 1] <= 0.25 * h)
            margin = 3
            if x > 0:
                keep &= local[:, 0] >= margin
            if y > 0:
                keep &= local[:, 1] >= margin
            if x + tile_w < w:
                keep &= local[:, 2] <= tile_w - margin
            if y + tile_h < h:
                keep &= local[:, 3] <= tile_h - margin
            # Translate tile-local xyxy corners by the crop origin to obtain original-image coordinates.
            boxes.append(local[keep] + np.array([x, y, x, y], dtype=np.float32))
            scores.append(confidence[keep])
        # Source YOLO NMS stays 0.50; final tile fusion uses the validation-selected IoU.
        return full, np.concatenate(boxes), np.concatenate(scores)

    def both(self, image):
        full, boxes, scores = self.fusion_inputs(image)
        return full, merge(boxes, scores, iou=self.fusion_iou)

    def tiled(self, image):
        return self.both(image)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--seed", type=int, default=9517)
    args = parser.parse_args()
    if (args.output / "fit").exists():
        parser.error("Choose a fresh output directory for each training run.")
    train(args)


if __name__ == "__main__":
    main()
