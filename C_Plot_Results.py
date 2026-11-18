"""Plot the C validation ablation and compare full-frame/tiled detections."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


COLORS = ["#33658A", "#E09F3E", "#2A9D8F", "#9B5DE5"]
FULL = "YOLO11n full"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def short_name(method):
    return "Full" if method == FULL else "Tiles " + method.rsplit(" ", 1)[-1]


def save_figure(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_pr(rows, curves, output):
    fig, ax = plt.subplots(figsize=(7.1, 5.1), layout="constrained")
    for row, color in zip(rows, COLORS, strict=True):
        points = [point for point in curves if point["method"] == row["method"]]
        ax.plot([float(p["recall"]) for p in points],
                [float(p["precision"]) for p in points], color=color,
                linewidth=1.7,
                label=f"{short_name(row['method'])}: AP50 {100 * float(row['map50']):.2f}%")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Validation precision-recall at IoU 0.50")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=9)
    save_figure(fig, output / "C_validation_precision_recall.png")


def plot_metrics(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.1), layout="constrained")
    labels = [short_name(row["method"]) for row in rows]
    metrics = [("map50", "AP50"), ("ap75", "AP75"),
               ("f1", "F1"), ("small_recall", "Small-bird recall")]
    for ax, (key, title) in zip(axes.flat, metrics, strict=True):
        values = [100 * float(row[key]) for row in rows]
        bars = ax.bar(labels, values, color=COLORS, width=0.65)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set(title=title, ylabel="Percent", ylim=(0, 108))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("C validation ablation: one YOLO11n checkpoint, 291 images", fontsize=13)
    save_figure(fig, output / "C_validation_metrics.png")


def plot_tradeoffs(rows, output, latency):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    labels = [short_name(row["method"]) for row in rows]
    latency_by_method = {row["method"]: row for row in latency} if latency else {row["method"]: row for row in rows}
    for row, color in zip(rows, COLORS, strict=True):
        x, y = float(latency_by_method[row["method"]]["mean_ms"]), 100 * float(row["map50"])
        axes[0].scatter(x, y, color=color, s=55, label=short_name(row["method"]))
    axes[0].set(xlabel="Mean inference time (ms/image)", ylabel="AP50 (%)",
                title=f"Independent timing ({latency[0]['n_images']} val images)" if latency else "Shared-forward cost (291 val images)")
    axes[0].legend(fontsize=8, loc="best")
    for ax, key, title, ylabel, scale in [
        (axes[1], "count_mae", "Counting error", "Birds per image (MAE)", 1),
        (axes[2], "empty_false_alarm_rate", "False alarms on empty labels", "Empty-labelled images with FP (%)", 100),
    ]:
        values = [scale * float(row[key]) for row in rows]
        bars = ax.bar(labels, values, color=COLORS, width=0.65)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set(title=title, ylabel=ylabel)
        ax.set_ylim(0, max(values) * 1.2 if max(values) else 1)
        ax.tick_params(axis="x", labelrotation=25)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(alpha=0.2)
    fig.suptitle("Validation operating points and measured inference cost", fontsize=13)
    save_figure(fig, output / "C_validation_tradeoffs.png")


def choose_examples(samples, full, tiled):
    selected = []
    remaining = set(range(len(samples)))

    def add(case, accept, rank):
        possible = [i for i in sorted(remaining) if accept(i)]
        if possible:
            index = max(possible, key=rank)
            selected.append((case, index))
            remaining.remove(index)

    add("detection_gain", lambda i: tiled[i]["tp"] > full[i]["tp"],
        lambda i: (tiled[i]["tp"] - full[i]["tp"], -tiled[i]["fp"]))
    add("small_bird_gain", lambda i: tiled[i]["small_tp"] > full[i]["small_tp"],
        lambda i: (tiled[i]["small_tp"] - full[i]["small_tp"], samples[i].width * samples[i].height))
    add("false_positive_reduction", lambda i: full[i]["fp"] > tiled[i]["fp"],
        lambda i: (full[i]["fp"] - tiled[i]["fp"], tiled[i]["tp"] - full[i]["tp"]))
    add("tiled_regression", lambda i: tiled[i]["tp"] < full[i]["tp"] or tiled[i]["fp"] > full[i]["fp"],
        lambda i: (full[i]["tp"] - tiled[i]["tp"], tiled[i]["fp"] - full[i]["fp"]))
    add("empty_annotation", lambda i: full[i]["gt"] == 0 and max(full[i]["fp"], tiled[i]["fp"]) > 0,
        lambda i: (max(full[i]["fp"], tiled[i]["fp"]), tiled[i]["fp"]))
    add("dense_flock_misses", lambda i: full[i]["gt"] >= 21,
        lambda i: (tiled[i]["fn"], full[i]["gt"]))
    return selected


def draw_boxes(ax, boxes, colors):
    for box, color in zip(boxes, colors, strict=True):
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                               fill=False, edgecolor=color, linewidth=1.1))


def plot_examples(root, results, rows, output):
    sys.path.insert(0, str(root / ".birdcv_runtime"))
    from birdcv.data import read_rgb, read_split
    from birdcv.metrics import match_frame, operating_points

    from assets import find_dataset
    dataset = find_dataset(root, root / ".birdcv_runtime")
    samples = read_split(dataset, "val")
    by_method = {row["method"]: {} for row in rows}
    with (results / "predictions_validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            by_method[row["method"]][row["image"]] = (
                np.asarray(row["boxes_xyxy"], dtype=np.float32).reshape(-1, 4),
                np.asarray(row["scores"], dtype=np.float32),
            )
    tile_rows = [row for row in rows if row["method"] != FULL]
    tile = max(tile_rows, key=lambda row: (float(row["map50"]), row["method"].endswith("0.5")))
    methods = [FULL, tile["method"]]
    thresholds = {row["method"]: float(row["validation_threshold"]) for row in rows}
    predictions = {method: [by_method[method][sample.path.name] for sample in samples] for method in methods}
    counts = {method: operating_points(predictions[method], samples, thresholds[method]) for method in methods}
    cases = choose_examples(samples, counts[FULL], counts[tile["method"]])
    example_dir = output / "examples"
    example_dir.mkdir(exist_ok=True)
    records = []
    for case, index in cases:
        sample = samples[index]
        image = read_rgb(sample.path)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), layout="constrained")
        for ax in axes:
            ax.imshow(image)
            ax.set_axis_off()
        draw_boxes(axes[0], sample.boxes, ["#36B5FF"] * len(sample.boxes))
        annotation_title = "Provided annotation: 0 boxes" if case == "empty_annotation" else f"Ground truth: {len(sample.boxes)} birds"
        axes[0].set_title(annotation_title, fontsize=11)
        for ax, method in zip(axes[1:], methods, strict=True):
            boxes, scores = predictions[method][index]
            keep = scores >= thresholds[method]
            boxes, scores = boxes[keep], scores[keep]
            matches = match_frame(boxes, scores, sample.boxes)
            draw_boxes(ax, boxes, ["#17C55B" if hit >= 0 else "#FF8800" for hit in matches])
            count = counts[method][index]
            ax.set_title(f"{short_name(method)}: TP {count['tp']}, FP {count['fp']}, FN {count['fn']}", fontsize=11)
        fig.suptitle(f"{case.replace('_', ' ').capitalize()} | {sample.path.name}", fontsize=13)
        fig.supxlabel("Blue: official labels     Green: matched (IoU >= 0.50)     Orange: unmatched under labels", fontsize=10)
        save_figure(fig, example_dir / f"C_{case}_{sample.path.stem}.png")
        records.append({"case": case, "image": sample.path.name, "tiled_method": tile["method"],
                        **{f"full_{key}": counts[FULL][index][key] for key in ["gt", "tp", "fp", "fn", "small_tp"]},
                        **{f"tiles_{key}": counts[tile["method"]][index][key] for key in ["tp", "fp", "fn", "small_tp"]}})
    with (example_dir / "C_examples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    results = args.results.resolve() if args.results else root / "C_results"
    output = results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    rows = read_csv(results / "validation.csv")
    curves = read_csv(results / "precision_recall.csv")
    latency = read_csv(results / "latency.csv") if (results / "latency.csv").is_file() else None
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    plot_pr(rows, curves, output)
    plot_metrics(rows, output)
    plot_tradeoffs(rows, output, latency)
    plot_examples(root, results, rows, output)
    print(f"C validation figures: {output}")


if __name__ == "__main__":
    main()
