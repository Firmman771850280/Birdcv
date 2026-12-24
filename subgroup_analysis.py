"""Summarize verified test predictions by annotation count and box size."""

import json
import math
from collections import defaultdict

from experiment import CONDITIONS, METHODS, read_csv, save_csv

BANDS = (("0", 0, 0), ("1-5", 1, 5), ("6-20", 6, 20), ("21+", 21, math.inf))
COUNTS = ("gt", "predicted", "tp", "fp", "fn", "small_gt", "small_tp")


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    """Pool hits and annotations so each labeled bird contributes equally to recall."""
    total = {key: sum(row[key] for row in rows) for key in COUNTS}
    empty = [row for row in rows if row["gt"] == 0]
    return {
        "images": len(rows),
        **total,
        "precision": ratio(total["tp"], total["predicted"]),
        "recall": ratio(total["tp"], total["gt"]),
        "f1": ratio(2 * total["tp"], total["gt"] + total["predicted"]),
        "small_recall": ratio(total["small_tp"], total["small_gt"]),
        "other_gt": total["gt"] - total["small_gt"],
        "other_tp": total["tp"] - total["small_tp"],
        "other_recall": ratio(total["tp"] - total["small_tp"], total["gt"] - total["small_gt"]),
        "count_mae": ratio(sum(abs(r["predicted"] - r["gt"]) for r in rows), len(rows)),
        "empty_images": len(empty),
        "empty_false_alarm_images": sum(r["fp"] > 0 for r in empty),
        "empty_false_alarm_rate": ratio(sum(r["fp"] > 0 for r in empty), len(empty)),
    }


def load_and_check(folder):
    """Fail on incomplete, inconsistent, or mixed experiment records."""
    records = read_csv(folder / "test_per_image.csv")
    summaries = read_csv(folder / "test_metrics.csv")
    protocol = json.loads((folder / "test_protocol.json").read_text(encoding="utf-8"))
    if protocol["conditions"] != CONDITIONS or set(protocol["thresholds"]) != set(METHODS):
        raise ValueError(
            "The prediction counts and the test protocol must use the same methods and conditions."
        )
    grouped, seen, targets = defaultdict(list), set(), {}
    for row in records:
        key = row["condition"], row["method"], row["image"]
        if key in seen or key[0] not in CONDITIONS or key[1] not in METHODS:
            raise ValueError(f"Duplicate/unexpected record: {key}")
        seen.add(key)
        for name in COUNTS:
            row[name] = int(row[name])
            if row[name] < 0:
                raise ValueError(f"Negative {name}: {key}")
        row["inference_ms"] = float(row["inference_ms"])
        if not math.isfinite(row["inference_ms"]) or row["inference_ms"] < 0:
            raise ValueError(f"Invalid time: {key}")
        if row["tp"] + row["fn"] != row["gt"] or row["tp"] + row["fp"] != row["predicted"]:
            raise ValueError(f"TP/FP/FN disagreement: {key}")
        if not (0 <= row["small_tp"] <= min(row["small_gt"], row["tp"])) or not (
            0 <= row["small_gt"] - row["small_tp"] <= row["fn"]
        ):
            raise ValueError(f"Small-object counts disagree: {key}")
        target = row["gt"], row["small_gt"]
        if targets.setdefault(row["image"], target) != target:
            raise ValueError(f"Ground truth changes between methods/conditions: {key}")
        grouped[key[:2]].append(row)
    expected = {(c, m) for c in CONDITIONS for m in METHODS}
    if set(grouped) != expected or len(targets) != 240:
        raise ValueError("Expected 15 method/condition groups covering 240 test images")
    if (
        len(summaries) != len(expected)
        or {(r["condition"], r["method"]) for r in summaries} != expected
    ):
        raise ValueError("Expected one summary row per method and condition.")
    for summary in summaries:
        group = grouped[summary["condition"], summary["method"]]
        if {r["image"] for r in group} != set(targets):
            raise ValueError("Different test membership across methods")
        actual = summarize(group)
        # The shared evaluator uses zero precision when there are no predictions.
        for name in (
            "images",
            "gt",
            "tp",
            "fp",
            "fn",
            "small_gt",
            "precision",
            "recall",
            "f1",
            "small_recall",
            "count_mae",
            "empty_images",
            "empty_false_alarm_rate",
        ):
            value = actual[name]
            if value is None and name == "precision":
                value = 0
            if value is None or not math.isclose(
                float(summary[name]), value, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(f"Test summary mismatch: {summary['method']}/{name}")
        threshold = protocol["thresholds"][summary["method"]]
        recorded = summary["validation_threshold"]
        if threshold is None:
            if recorded:
                raise ValueError("An inactive operating point must have an empty threshold.")
        elif not recorded or not math.isclose(float(recorded), threshold, abs_tol=1e-9):
            raise ValueError("Operating threshold differs from the test protocol.")
    return grouped, protocol


def choose_cases(grouped):
    """Pick illustrative examples by saved counts, without changing any detector."""
    lookup = {(c, m): {r["image"]: r for r in rows} for (c, m), rows in grouped.items()}
    full, tiled = lookup["clean", METHODS[1]], lookup["clean", METHODS[2]]
    candidates, used = [], set()
    frame_f1 = lambda r: ratio(2 * r["tp"], r["gt"] + r["predicted"]) or 0.0
    rules = [
        (
            "successful_flock",
            "clean",
            lambda i: full[i]["gt"] >= 5 and full[i]["tp"] > 0,
            lambda i: frame_f1(full[i]),
            "Highest full-frame F1 among remaining images with at least 5 birds",
        ),
        (
            "dense_misses",
            "clean",
            lambda i: full[i]["gt"] >= 21,
            lambda i: full[i]["fn"],
            "Most full-frame misses among remaining images with at least 21 birds",
        ),
        (
            "small_bird_gain",
            "clean",
            lambda i: tiled[i]["small_tp"] > full[i]["small_tp"],
            lambda i: tiled[i]["small_tp"] - full[i]["small_tp"],
            "Largest gain in matched small birds from tiling",
        ),
        (
            "tiling_regression",
            "clean",
            lambda i: frame_f1(full[i]) > frame_f1(tiled[i]) and full[i]["gt"] > 0,
            lambda i: frame_f1(full[i]) - frame_f1(tiled[i]),
            "Largest full-frame F1 advantage over tiling",
        ),
        (
            "empty_false_alarm",
            "clean",
            lambda i: full[i]["gt"] == 0 and max(full[i]["fp"], tiled[i]["fp"]) > 0,
            lambda i: full[i]["fp"] + tiled[i]["fp"],
            "Most combined YOLO false positives on a remaining image with no bird annotations",
        ),
        (
            "strong_blur_damage",
            "blur_strong",
            lambda i: full[i]["tp"] > lookup["blur_strong", METHODS[1]][i]["tp"],
            lambda i: full[i]["tp"] - lookup["blur_strong", METHODS[1]][i]["tp"],
            "Largest reduction in full-frame TP under strong blur",
        ),
    ]
    for case, condition, accept, score, rule in rules:
        eligible = [name for name in sorted(full) if name not in used and accept(name)]
        if not eligible:
            continue
        chosen = max(eligible, key=score)
        used.add(chosen)
        for method in METHODS:
            row = lookup[condition, method][chosen]
            candidates.append(
                {
                    "case": case,
                    "condition": condition,
                    "image": chosen,
                    "selection_rule": rule,
                    "method": method,
                    **{k: row[k] for k in COUNTS},
                    **{
                        f"clean_{k}": lookup["clean", method][chosen][k]
                        for k in ("tp", "fp", "fn", "small_tp")
                    },
                }
            )
    return candidates


def plots(output, band_rows, size_rows, all_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = ("#72849a", "#168475", "#d77a32")
    names = ("HOG + SVM", "YOLO full", "YOLO tiled")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for index, (method, color, label) in enumerate(zip(METHODS, colors, names)):
        rows = [r for r in band_rows if r["condition"] == "clean" and r["method"] == method]
        axes[0].bar(
            np.arange(3) + (index - 1) * 0.25,
            [r["recall"] for r in rows[1:]],
            width=0.24,
            color=color,
            label=label,
        )
        axes[1].bar(
            np.arange(4) + (index - 1) * 0.25,
            [r["count_mae"] for r in rows],
            width=0.24,
            color=color,
            label=label,
        )
    counts = [
        r['images'] for r in band_rows if r['condition'] == 'clean' and r['method'] == METHODS[0]
    ]
    axes[0].set(
        title="Recall by bird count (clean test)",
        ylabel="Recall",
        ylim=(0, 1),
        xticks=range(3),
        xticklabels=[f"{b[0]}\n(n={n})" for b, n in zip(BANDS[1:], counts[1:])],
    )
    axes[1].set(
        title="Counting error by bird count (clean test)",
        ylabel="MAE (birds / image)",
        xticks=range(4),
        xticklabels=[f"{b[0]}\n(n={n})" for b, n in zip(BANDS, counts)],
    )
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "bird_count_groups.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for index, (method, color, label) in enumerate(zip(METHODS, colors, names)):
        rows = [r for r in size_rows if r['condition'] == 'clean' and r['method'] == method]
        ax.bar(
            np.arange(2) + (index - 1) * 0.25,
            [r['recall'] for r in rows],
            width=0.24,
            color=color,
            label=label,
        )
    size_counts = [
        r['gt'] for r in size_rows if r['condition'] == 'clean' and r['method'] == METHODS[0]
    ]
    ax.set(
        title="Matched-bird recall by annotated box size (clean test)",
        ylabel="Recall",
        ylim=(0, 1),
        xticks=[0, 1],
        xticklabels=[f"Small (<0.390625% area; n={size_counts[0]})", f"Other (n={size_counts[1]})"],
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "object_size_recall.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    for method, color, label in zip(METHODS, colors, names):
        rows = [
            next(r for r in all_rows if r['condition'] == c and r['method'] == method)
            for c in CONDITIONS
        ]
        axes[0].plot(range(5), [r['small_recall'] for r in rows], '-o', color=color, label=label)
        axes[1].plot(
            range(5), [r['empty_false_alarm_rate'] for r in rows], '-o', color=color, label=label
        )
    empty_count = next(r['empty_images'] for r in all_rows if r['condition'] == 'clean')
    titles = ["Small-bird recall", f"False alarms on {empty_count} images without bird annotations"]
    labels = ["Recall", "Fraction with at least one unmatched prediction"]
    for ax, title, label in zip(axes, titles, labels, strict=True):
        ax.set(
            title=title,
            ylabel=label,
            ylim=(0, 1.03),
            xticks=range(5),
            xticklabels=[
                "Clean",
                "Mild\nblur",
                "Strong\nblur",
                "Mild\nlow light",
                "Strong\nlow light",
            ],
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "robustness_by_size.png", dpi=160)
    plt.close(fig)


def analyze(folder, output):
    """Check saved counts, report disjoint bird-count groups and select example images."""
    grouped, protocol = load_and_check(folder)
    all_rows, band_rows, size_rows = [], [], []
    for condition in CONDITIONS:
        for method in METHODS:
            group = grouped[condition, method]
            summary = summarize(group)
            all_rows.append({'condition': condition, 'method': method, **summary})
            bands = [
                {
                    "condition": condition,
                    "method": method,
                    "bird_count_group": band,
                    **summarize([r for r in group if low <= r["gt"] <= high]),
                }
                for band, low, high in BANDS
            ]
            # The totals catch records lost or counted twice at group boundaries.
            if any(sum(row[key] for row in bands) != summary[key] for key in ("images", *COUNTS)):
                raise ValueError("Bird-count groups must partition every record and annotation.")
            band_rows.extend(bands)
            for size in ("small", "other"):
                tp, gt = summary[f"{size}_tp"], summary[f"{size}_gt"]
                size_rows.append(
                    {
                        "condition": condition,
                        "method": method,
                        "object_size": size,
                        "gt": gt,
                        "tp": tp,
                        "fn": gt - tp,
                        "recall": ratio(tp, gt),
                    }
                )
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "all_groups.csv", all_rows)
    save_csv(output / "bird_count_groups.csv", band_rows)
    save_csv(output / "object_size_recall.csv", size_rows)
    plots(output, band_rows, size_rows, all_rows)
    return (
        choose_cases(grouped),
        protocol,
        {
            "image_records": sum(map(len, grouped.values())),
            "bird_count_rows": len(band_rows),
            "object_size_rows": len(size_rows),
            "annotation_count_groups": [band for band, _, _ in BANDS],
            "small_object_max_relative_area": (32 / 512) ** 2,
        },
    )
