"""Single-class, score-ranked detection metrics in original pixel coordinates."""

import numpy as np

from .data import box_iou


def match_frame(boxes, scores, truth, iou=0.50):
    """Greedy one-to-one matching. Each value is a truth index or -1."""
    overlap = box_iou(boxes, truth)
    matched = np.full(len(scores), -1, dtype=int)
    # Duplicate predictions become false positives after the first valid match consumes a truth box.
    available = np.ones(len(truth), dtype=bool)
    for index in np.argsort(-scores, kind="stable"):
        candidates = np.flatnonzero(available & (overlap[index] >= iou))
        if len(candidates):
            best = candidates[np.argmax(overlap[index, candidates])]
            matched[index] = best
            available[best] = False
    return matched


def average_precision(predictions, truths, iou=0.50):
    """Compute 101-point AP over ranked scores. For one class, AP equals mAP."""
    total = sum(map(len, truths))
    if not total:
        return None, np.empty(0), np.empty(0)
    matches = [
        match_frame(boxes, scores, truth, iou) >= 0
        for (boxes, scores), truth in zip(predictions, truths, strict=True)
    ]
    scores = np.concatenate([scores for _, scores in predictions])
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(np.concatenate(matches)[order])
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / total
    # The reverse maximum forms the precision envelope. The final zero covers unattained recall.
    interpolated = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0.0]
    ap = interpolated[np.searchsorted(recall, np.linspace(0, 1, 101))].mean()
    return float(ap), precision, recall


def calibrate(predictions, truths):
    """Choose the highest threshold among validation F1 ties."""
    scores = np.concatenate([scores for _, scores in predictions])
    if not len(scores):
        return float("inf")
    matches = np.concatenate(
        [
            match_frame(boxes, confidence, truth) >= 0
            for (boxes, confidence), truth in zip(predictions, truths, strict=True)
        ]
    )
    order = np.argsort(-scores, kind="stable")
    scores, matches = scores[order], matches[order]
    # Evaluate whole tied-score groups, so every threshold includes all predictions with that score.
    endings = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    f1 = 2 * np.cumsum(matches)[endings] / (endings + 1 + sum(map(len, truths)))
    if np.max(f1) == 0:
        return float("inf")
    return float(scores[endings[np.argmax(f1)]])


def operating_points(predictions, samples, threshold):
    """Count matches and errors per image at the supplied confidence threshold."""
    rows = []
    for (boxes, scores), sample in zip(predictions, samples, strict=True):
        keep = scores >= threshold
        matched = match_frame(boxes[keep], scores[keep], sample.boxes)
        hits = np.zeros(len(sample.boxes), dtype=bool)
        hits[matched[matched >= 0]] = True
        # Use a fraction of image area so the size rule applies across resolutions.
        relative_area = (sample.boxes[:, 2:] - sample.boxes[:, :2]).prod(axis=1) / (
            sample.width * sample.height
        )
        small = relative_area < (32 / 512) ** 2
        rows.append(
            {
                "image": sample.path.name,
                "gt": len(hits),
                "predicted": len(matched),
                "tp": int(hits.sum()),
                "fp": int(len(matched) - hits.sum()),
                "fn": int(len(hits) - hits.sum()),
                "small_gt": int(small.sum()),
                "small_tp": int((hits & small).sum()),
            }
        )
    return rows


def summarize(rows):
    """Pool detection counts while averaging count errors across images."""
    gt = sum(row["gt"] for row in rows)
    predicted = sum(row["predicted"] for row in rows)
    tp = sum(row["tp"] for row in rows)
    small_gt = sum(row["small_gt"] for row in rows)
    empty = [row for row in rows if row["gt"] == 0]
    return {
        "images": len(rows),
        "gt": gt,
        "tp": tp,
        "fp": predicted - tp,
        "fn": gt - tp,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / gt if gt else None,
        "f1": 2 * tp / (predicted + gt) if predicted + gt else None,
        "small_gt": small_gt,
        "small_recall": sum(row["small_tp"] for row in rows) / small_gt if small_gt else None,
        "count_mae": (
            float(np.mean([abs(row["predicted"] - row["gt"]) for row in rows])) if rows else None
        ),
        "empty_images": len(empty),
        "empty_false_alarm_rate": (
            sum(row["fp"] > 0 for row in empty) / len(empty) if empty else None
        ),
    }
