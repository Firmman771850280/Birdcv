"""Verify and render selected cases from the benchmark predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from assets import find_dataset, sha256
from birdcv.data import read_rgb, read_split
from birdcv.metrics import match_frame, operating_points
from experiment import METHODS, fingerprint, perturb, read_predictions, save_csv, save_json
from result_bundle import signature, verify
from subgroup_analysis import COUNTS, analyze

CASE_NAMES = {
    "successful_flock": "Successful flock detection",
    "dense_misses": "Misses in a high-count scene",
    "small_bird_gain": "Small-bird gains",
    "tiling_regression": "A case where tiling loses accuracy",
    "empty_false_alarm": "False alarms on empty annotations",
    "strong_blur_damage": "Strong blur reduces matches",
}


def draw_case(output, case, sample, predictions, thresholds, seed):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch

    condition = case["condition"]
    image = perturb(read_rgb(sample.path), condition, sample.path.name, seed)
    truth = sample.boxes
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.9), layout="constrained")
    for ax in axes.flat:
        ax.imshow(image)
        ax.axis("off")

    def box(ax, coords, color, dashed=False):
        x1, y1, x2, y2 = coords
        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=color,
                linewidth=1.15,
                linestyle="--" if dashed else "-",
            )
        )

    axes[0, 0].set_title(f"Official annotations · {len(truth)} birds", fontsize=11)
    for coords in truth:
        box(axes[0, 0], coords, "#2579d1")
    for ax, method in zip(list(axes.flat)[1:], METHODS, strict=True):
        boxes, scores = predictions[method]
        keep = scores >= thresholds[method]
        boxes, scores = boxes[keep], scores[keep]
        matched = match_frame(boxes, scores, truth)
        hits = {int(index) for index in matched if index >= 0}
        for coords, target in zip(boxes, matched, strict=True):
            box(ax, coords, "#15a56e" if target >= 0 else "#e88b19")
        for index, coords in enumerate(truth):
            if index not in hits:
                box(ax, coords, "#d044a4", True)
        ax.set_title(
            f"{method}\nTP {len(hits)} / FP {len(boxes) - len(hits)} / FN {len(truth) - len(hits)}",
            fontsize=10,
        )
    fig.suptitle(f"{CASE_NAMES[case['case']]} · {sample.path.name}", fontsize=12)
    labels = [
        ("#2579d1", "Annotation"),
        ("#15a56e", "Matched prediction"),
        ("#e88b19", "Unmatched prediction"),
        ("#d044a4", "Missed annotation"),
    ]
    handles = [
        Patch(fill=False, edgecolor=color, label=label, linestyle="--" if i == 3 else "-")
        for i, (color, label) in enumerate(labels)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8)
    filename = f"case_{case['case']}_{sample.path.stem}.png"
    fig.savefig(output / filename, dpi=132)
    plt.close(fig)
    return filename


def run(data, artifact, output):
    """Verify subgroup counts and match the selected cases before drawing their boxes."""
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    profile = manifest["profile"]
    verify(artifact, signature(Path(__file__).resolve().parent, profile))
    folder = artifact / "test"
    protocol = json.loads((folder / "test_protocol.json").read_text(encoding="utf-8"))
    samples = read_split(data, "test")
    if fingerprint(data, samples, "test") != protocol["test_fingerprint"]:
        raise ValueError("The test images and labels differ from the verified result bundle.")

    candidates, protocol, checks = analyze(folder, output)
    thresholds = {
        method: value if value is not None else float("inf")
        for method, value in protocol["thresholds"].items()
    }
    sample_index = {sample.path.name: idx for idx, sample in enumerate(samples)}
    figures = output / "examples"
    figures.mkdir(exist_ok=True)
    case_rows = {}
    for row in candidates:
        case_rows.setdefault(row["case"], []).append(row)
    predictions = {}
    index = []
    for name, rows in case_rows.items():
        case = rows[0]
        condition = case["condition"]
        if condition not in predictions:
            predictions[condition] = read_predictions(
                folder / f"predictions_{condition}.jsonl", samples
            )
        i = sample_index[case["image"]]
        sample = samples[i]
        selected = {method: predictions[condition][method][i] for method in METHODS}
        for row in rows:
            method = row["method"]
            boxes, _ = selected[method]
            if np.any(boxes[:, 2:] < boxes[:, :2]):
                raise ValueError(f"Inverted coordinates in the {name} case.")
            # Check the visible boxes against the exact counts used to select the case.
            counts = operating_points([selected[method]], [sample], thresholds[method])[0]
            if any(counts[key] != row[key] for key in COUNTS):
                raise ValueError(
                    f"Saved counts disagree with the rendered {name} case for {method}."
                )
        filename = draw_case(figures, case, sample, selected, thresholds, profile["seed"])
        index.append(
            {
                "case": name,
                "condition": condition,
                "image": case["image"],
                "figure": filename,
                "selection_rule": case["selection_rule"],
            }
        )
    if index:
        save_csv(output / "case_candidates.csv", candidates)
        save_csv(figures / "case_index.csv", index)
    save_json(
        output / "analysis_protocol.json",
        {
            "status": "complete",
            "source": "Subgroup analysis of verified benchmark predictions.",
            "experiment_signature": manifest["signature"],
            "test_fingerprint": protocol["test_fingerprint"],
            "thresholds": protocol["thresholds"],
            "fusion_nms_iou": protocol["fusion_nms_iou"],
            "input_checksums": {
                name: digest
                for name, digest in manifest["files"].items()
                if name.startswith("test/")
            },
            "script_checksums": {
                name: sha256(Path(__file__).resolve().with_name(name))
                for name in ["subgroup_analysis.py", "subgroup_cases.py"]
            },
            **checks,
            "verified_case_figures": len(index),
            "cases": index,
        },
    )
    print(
        f"Subgroup analysis verified {checks['image_records']:,} image records. "
        f"Generated {checks['bird_count_rows']} count-group rows, {checks['object_size_rows']} size rows "
        f"and {len(index)} case figures."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(find_dataset(args.root, args.work), args.artifact, args.output)
