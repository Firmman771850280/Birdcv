"""Recompute result tables, audit the recorded benchmark, and run live examples."""

from pathlib import Path
import json
import time

import numpy as np
import torch

from birdcv.data import read_rgb, read_split
from birdcv.deep import DeepDetector
from birdcv.hog import HOGDetector
from birdcv.metrics import calibrate, match_frame, operating_points, summarize
from experiment import (
    CONDITIONS,
    METHODS,
    fingerprint,
    metric_rows,
    read_csv,
    read_predictions,
    save_csv,
)


def replay_validation(art, samples, output, thresholds, selection):
    """Check the complete validation evidence before consuming its frozen thresholds."""
    stored = read_csv(Path(art) / 'validation/validation.csv')
    methods = tuple(row['method'] for row in stored)
    predictions = read_predictions(
        Path(art) / 'validation/predictions_validation.jsonl', samples, methods
    )
    calibrated = {m: calibrate(p, [s.boxes for s in samples]) for m, p in predictions.items()}
    rows, _, _ = metric_rows(predictions, samples, calibrated, 'validation')
    for row, old in zip(rows, stored, strict=True):
        for key, value in row.items():
            if key not in ['condition', 'method'] and value is not None:
                if not np.isclose(value, float(old[key]), atol=1e-8, rtol=1e-6):
                    raise ValueError('Validation evidence mismatch: ' + key)
    for method, configuration in selection.items():
        if not np.isclose(calibrated[configuration], thresholds[method]):
            raise ValueError('Test threshold differs from its validation selection')
    save_csv(Path(output) / 'verified_validation.csv', rows)
    print('Recomputed validation AP and F1 thresholds:', len(rows), 'configurations.', flush=True)


def replay(art, data, output):
    """Recompute all 15 accuracy rows; retain benchmark times with their provenance."""
    art, output = Path(art), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    samples = read_split(data, 'test')
    protocol = json.loads((art / 'test/test_protocol.json').read_text())
    if fingerprint(data, samples, 'test') != protocol['test_fingerprint']:
        raise ValueError('Test data differ from the frozen experiment')
    val = read_split(data, 'val')
    if fingerprint(data, val, 'val') != protocol['validation_fingerprint']:
        raise ValueError('Validation data differ from the frozen experiment')
    stored = read_csv(art / 'test/test_metrics.csv')
    all_rows = []
    all_curves = []
    expected_images = {}
    clean = None
    thresholds = {
        k: (float(v) if v is not None else float('inf')) for k, v in protocol['thresholds'].items()
    }
    # Recompute validation operating points before using the frozen test thresholds.
    replay_validation(art, val, output, thresholds, protocol['validation_selection'])
    for condition in CONDITIONS:
        predictions = read_predictions(art / f'test/predictions_{condition}.jsonl', samples)
        rows, images, curves = metric_rows(predictions, samples, thresholds, condition)
        expected_images.update({(r['condition'], r['method'], r['image']): r for r in images})
        for row in rows:
            old = next(
                r for r in stored if r['condition'] == condition and r['method'] == row['method']
            )
            for key, value in row.items():
                if key not in ['method', 'condition'] and value is not None:
                    if not np.isclose(value, float(old[key]), atol=1e-8, rtol=1e-6):
                        raise ValueError(f'Metric mismatch: {condition}/{row["method"]}/{key}')
            # Replay rebuilds the accuracy metrics. Keep the timings from the measured run.
            row.update(
                {
                    k: float(old[k])
                    for k in [
                        'train_seconds',
                        'mean_ms',
                        'median_ms',
                        'p95_ms',
                        'inference_seconds',
                    ]
                }
            )
            row['timing_source'] = 'Recorded benchmark'
        all_rows.extend(rows)
        all_curves.extend(curves)
        if condition == 'clean':
            clean = predictions
    # Independently verify operating-point counts and timing aggregation from every image.
    recorded_images = read_csv(art / 'test/test_per_image.csv')
    seen = set()
    for record in recorded_images:
        key = (record['condition'], record['method'], record['image'])
        if key in seen or key not in expected_images:
            raise ValueError('Unexpected/duplicate per-image record')
        seen.add(key)
        for field in ['gt', 'predicted', 'tp', 'fp', 'fn', 'small_gt', 'small_tp']:
            if int(record[field]) != expected_images[key][field]:
                raise ValueError('Per-image prediction/count disagreement')
    if seen != set(expected_images):
        raise ValueError('Incomplete per-image records')
    for row in all_rows:
        group = [
            r
            for r in recorded_images
            if r['method'] == row['method'] and r['condition'] == row['condition']
        ]
        counts = [
            {k: int(r[k]) for k in ['gt', 'predicted', 'tp', 'fp', 'fn', 'small_gt', 'small_tp']}
            for r in group
        ]
        counts_summary = summarize(counts)
        for k, v in counts_summary.items():
            if v is not None and not np.isclose(v, row[k]):
                raise ValueError('Per-image counts mismatch: ' + k)
        durations = np.array([float(r['inference_ms']) for r in group])
        if len(group) != 240:
            raise ValueError('Wrong number of timing records')
        for k, v in [
            ('mean_ms', durations.mean()),
            ('median_ms', np.median(durations)),
            ('p95_ms', np.quantile(durations, 0.95)),
            ('inference_seconds', durations.sum() / 1000),
        ]:
            if not np.isclose(v, row[k]):
                raise ValueError('Timing aggregation mismatch')
    save_csv(output / 'verified_metrics.csv', all_rows)
    plots(output, all_rows, all_curves)
    size_breakdown(output, clean, samples, thresholds)
    print(
        'Recomputed and verified all 15 metric rows and 3,600 per-image timing records.', flush=True
    )
    return samples, clean, thresholds, protocol


def size_breakdown(output, predictions, samples, thresholds):
    """Compare localization at two IoU cutoffs for small and other annotations."""
    rows = []
    for method, results in predictions.items():
        totals = {"small": [0, 0, 0], "other": [0, 0, 0]}
        for sample, (boxes, scores) in zip(samples, results, strict=True):
            area = (sample.boxes[:, 2:] - sample.boxes[:, :2]).prod(axis=1)
            small = area / (sample.width * sample.height) < (32 / 512) ** 2
            keep = scores >= thresholds[method]
            for name, mask in [("small", small), ("other", ~small)]:
                totals[name][0] += int(mask.sum())
            for index, iou in enumerate([0.5, 0.75], 1):
                matches = match_frame(boxes[keep], scores[keep], sample.boxes, iou=iou)
                hits = matches[matches >= 0]
                totals["small"][index] += int(small[hits].sum())
                totals["other"][index] += int((~small[hits]).sum())
        for group, (gt, tp50, tp75) in totals.items():
            rows.append(
                {
                    "method": method,
                    "size": group,
                    "gt": gt,
                    "tp50": tp50,
                    "tp75": tp75,
                    "recall50": tp50 / gt if gt else None,
                    "recall75": tp75 / gt if gt else None,
                }
            )
    save_csv(Path(output) / "localization_by_size.csv", rows)


def training_plot(art, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    for budget, color in [(12, "#657990"), (30, "#087d77")]:
        path = Path(art) / f"training/yolo_{budget}.csv"
        if not path.is_file():
            continue
        rows = read_csv(path)
        steps = [int(float(row["epoch"])) for row in rows]
        accuracy = [float(row["metrics/mAP50-95(B)"]) for row in rows]
        loss = [float(row["train/box_loss"]) for row in rows]
        axes[0].plot(
            steps, accuracy, "o-", markersize=3, color=color, label=f"{budget}-epoch budget"
        )
        axes[1].plot(steps, loss, color=color, label=f"{budget}-epoch budget")
    axes[0].set(xlabel="Epoch", ylabel="Validation mAP50–95", title="YOLO11n validation")
    axes[1].set(xlabel="Epoch", ylabel="Training box loss", title="Bounding box regression")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(Path(output) / "training.png", dpi=160)
    plt.close(fig)


def plots(output, rows, curves):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ['#718399', '#087d77', '#d87836']
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout='constrained')
    for method, color in zip(METHODS, colors):
        curve = [r for r in curves if r['condition'] == 'clean' and r['method'] == method]
        axes[0].plot(
            [r['recall'] for r in curve], [r['precision'] for r in curve], color=color, label=method
        )
        values = [
            next(r['map50'] for r in rows if r['method'] == method and r['condition'] == c)
            for c in CONDITIONS
        ]
        axes[1].plot(range(5), values, 'o-', color=color, label=method)
    axes[0].set(
        xlabel='Recall',
        ylabel='Precision',
        xlim=(0, 1),
        ylim=(0, 1.02),
        title='Clean test: shared 101-point AP50',
    )
    axes[1].set(
        xlabel='Test condition',
        ylabel='mAP@0.50',
        ylim=(0, 1),
        xticks=range(5),
        xticklabels=['Clean', 'Mild\nblur', 'Strong\nblur', 'Mild\nlow light', 'Strong\nlow light'],
        title='Distortions: same frozen checkpoint',
    )
    for ax in axes:
        ax.grid(axis='y', alpha=0.2)
        ax.legend(fontsize=8, loc='best')
    fig.savefig(Path(output) / 'benchmark.png', dpi=170)
    plt.close(fig)


def live_examples(art, data, output, samples, predictions, thresholds, device, profile, protocol):
    """Select examples from the saved results and infer them with the released models."""
    from birdcv.visualize import comparison

    output = Path(output)
    counts = {m: operating_points(predictions[m], samples, thresholds[m]) for m in METHODS}
    chosen = []
    remaining = set(range(len(samples)))

    def choose(name, accept, rank):
        options = [i for i in sorted(remaining) if accept(i)]
        if options:
            index = max(options, key=rank)
            chosen.append((name, index))
            remaining.remove(index)

    choose(
        'well_detected_flock',
        lambda i: counts[METHODS[1]][i]['gt'] >= 5,
        lambda i: 2
        * counts[METHODS[1]][i]['tp']
        / max(1, counts[METHODS[1]][i]['gt'] + counts[METHODS[1]][i]['predicted']),
    )
    choose(
        'dense_misses',
        lambda i: counts[METHODS[1]][i]['gt'] >= 21,
        lambda i: counts[METHODS[1]][i]['fn'],
    )
    choose(
        'small_bird_gain',
        lambda i: counts[METHODS[2]][i]['small_tp'] > counts[METHODS[1]][i]['small_tp'],
        lambda i: counts[METHODS[2]][i]['small_tp'] - counts[METHODS[1]][i]['small_tp'],
    )
    choose(
        'empty_annotation',
        lambda i: counts[METHODS[1]][i]['gt'] == 0,
        lambda i: (
            samples[i].path.name == "beach_bird_1885.jpg",
            sum(counts[m][i]['fp'] for m in METHODS),
        ),
    )
    hog = HOGDetector.load(Path(art) / 'models/model.npz')
    deep = DeepDetector(
        Path(art) / 'models/best.pt', profile['size'], device, protocol['fusion_nms_iou']
    )
    detectors = {METHODS[0]: hog, METHODS[1]: deep.full, METHODS[2]: deep.tiled}
    records = []
    files = []
    for case, index in chosen:
        sample = samples[index]
        image = read_rgb(sample.path)
        panels = []
        for method, detector in detectors.items():
            if device != 'cpu' and method != METHODS[0]:
                torch.cuda.synchronize()
            start = time.perf_counter()
            boxes, scores = detector(image)
            if device != 'cpu' and method != METHODS[0]:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            keep = scores >= thresholds[method]
            panels.append((method, boxes[keep], scores[keep]))
            point = summarize(operating_points([(boxes, scores)], [sample], thresholds[method]))
            records.append(
                {
                    'case': case,
                    'image': sample.path.name,
                    'method': method,
                    **point,
                    'live_seconds': elapsed,
                }
            )
        file = f'live_{sample.path.stem}.png'
        comparison(image, sample.boxes, panels).save(output / file)
        files.append(file)
    save_csv(output / 'live_predictions.csv', records)
    print('LIVE_DEMO_COMPLETE', len(chosen), 'images; device=', device, flush=True)
    return files
