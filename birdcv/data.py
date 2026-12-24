"""Read the official Kaggle directory layout and single-class YOLO labels."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Sample:
    path: Path
    width: int
    height: int
    boxes: np.ndarray


def read_rgb(path):
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB"))


def read_split(root, split):
    """Return the official split in filename order with boxes in image pixels."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")
    images = root / "images" / split
    labels = root / "labels" / split
    paths = sorted(
        path for path in images.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths or not labels.is_dir():
        raise ValueError(f"Expected images/{split} and labels/{split} under {root}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"Duplicate image stems under {images}")
    samples = []
    for path in paths:
        with Image.open(path) as image:
            width, height = image.size
        label = labels / f"{path.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing annotation: {label}")
        boxes = []
        for number, line in enumerate(label.read_text().splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5 or fields[0] != "0":
                raise ValueError(f"Expected a single bird box at {label}:{number}")
            x, y, w, h = map(float, fields[1:])
            if not np.isfinite([x, y, w, h]).all() or not (
                0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
            ):
                raise ValueError(f"Invalid box at {label}:{number}")
            # Clip normalized corners before scaling them to the image dimensions.
            box = np.clip([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 0, 1)
            boxes.append(box * [width, height, width, height])
        samples.append(
            Sample(path, width, height, np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
        )
    return samples


def box_iou(a, b):
    """Pairwise IoU of continuous xyxy boxes."""
    start = np.maximum(a[:, None, :2], b[None, :, :2])
    end = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(end - start, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-8)


def audit(root):
    """Validate annotation counts, source groups and byte-identical split overlap."""
    samples = {split: read_split(root, split) for split in ("train", "val", "test")}
    records = {
        (split, sample.path.stem): sample for split, group in samples.items() for sample in group
    }
    split_by_id = {}
    split_by_hash = {}
    for (split, image_id), sample in records.items():
        digest = hashlib.sha256(sample.path.read_bytes()).digest()
        if split_by_id.setdefault(image_id, split) != split:
            raise ValueError(f"Image ID {image_id} appears in multiple splits.")
        if split_by_hash.setdefault(digest, split) != split:
            raise ValueError(f"Image {image_id} is byte-identical to an image in another split.")

    manifest = root / "dataset_manifest.csv"
    source_splits = {}
    if manifest.is_file():
        remaining = set(records)
        with manifest.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                split, image_id = row["split"], row["record_id"]
                key = split, image_id
                if key not in remaining or len(records[key].boxes) != int(row["object_count"]):
                    raise ValueError(f"Manifest disagreement for {split}/{image_id}.")
                remaining.remove(key)
                # Keep all images from the same original source group within a single partition.
                group_id = row["source_group_id"]
                if not group_id or source_splits.setdefault(group_id, split) != split:
                    raise ValueError(f"Invalid or split-crossing source group for {image_id}.")
        if remaining:
            raise ValueError("Manifest does not describe all the supplied images.")
    return {
        "splits": {
            split: {
                "images": len(group),
                "birds": sum(len(s.boxes) for s in group),
                "empty_images": sum(not len(s.boxes) for s in group),
                "max_birds": max(len(s.boxes) for s in group),
            }
            for split, group in samples.items()
        },
        "cross_split_duplicate_image_ids": 0,
        "cross_split_byte_identical_images": 0,
        "source_manifest_checked": manifest.is_file(),
        "source_groups": len(source_splits) if manifest.is_file() else None,
        "cross_split_source_groups": 0 if manifest.is_file() else None,
    }
