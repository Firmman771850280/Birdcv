# Beach Bird Detection — V2

Open `COMP9517_BirdCV_RunAll.ipynb` with a Python 3.10–3.13 kernel and select **Run All**. The notebook includes the project source and prepares a separate Python worker. First-time dependency installation and dataset acquisition require internet access. Installation speed depends on the machine and connection.

The notebook downloads the checksum-pinned result ZIP from the public [Birdcv-artifacts release](https://github.com/Firmman771850280/Birdcv-artifacts/releases/tag/v2.0.0) when no local copy is present. Keeping `birdcv_artifacts_v2.zip` beside the notebook avoids that download. The implementation repository `Birdcv` stays private. The public repository contains only the result ZIP and its checksum, with no implementation source. No GitHub token is needed in the notebook.

Default settings are `RETRAIN=False`, `PREFER_GPU=True`, `RUN_ABLATIONS=False`. CUDA is used only after Torch/Torchvision NMS and NumPy interoperability checks succeed. Otherwise inference uses CPU. HOG always runs on CPU. Missing results fail with an explanation; they do not trigger unexpected training.

The default run verifies the result manifest and dataset fingerprints, recomputes all 15 accuracy rows from complete saved test boxes/scores, checks all 3,600 per-image timing records, regenerates the plots, and performs fresh inference on four diagnostic images. Saved benchmark timings identify their original hardware; the live example timings describe the current machine. Exact floating-point predictions can differ across environments.

## What was integrated

- B: HOG hard-negative mining ablation code, reported validation results and provenance. The supplied comparison combines different training environments and lacks raw scores. It is labelled exploratory. The optional refit runs both variants in the same environment.
- C: four validation configurations, complete saved validation predictions, and standalone latency measurement. Final fusion NMS 0.60 was selected on validation; source YOLO NMS remains 0.50. Four overlapping crops use the same filtering and coordinate transformation as the contributed implementation.
- D: shared detection metrics, five deterministic test conditions and standalone timing protocol. V2 regenerates the missing complete test predictions using the delivered evaluator and frozen checkpoints. Historical D results remain separately labelled evidence.

The two methods are HOG–SVM and fine-tuned YOLO11n. Tiled YOLO is an inference variant, not a separately trained third method. Thresholds are selected on validation and held fixed for all test distortions. Official annotations are unchanged. An empty label file is not proof that an image contains no birds.

## Reproduction and optional experiments

Set `RETRAIN=True` to refit HOG and YOLO, recalibrate thresholds on validation and repeat all five test conditions. This is substantially slower, especially on CPU. New models/results are exported separately under `.birdcv_runtime/fresh_experiment_*/`; they do not replace the frozen cache. A fresh fit may give different results; only one original seed/checkpoint was evaluated.

Set `RUN_ABLATIONS=True` to run the included B/C scripts after the main demo. B refits both HOG variants; C repeats validation ablations and validation latency measurements. These add-ons do not use test images. Both core and optional source are included in the notebook.

Run the metric checks with the prepared worker from this folder:

```text
.birdcv_runtime/venv/Scripts/python.exe -B -m unittest discover -s tests -v
```

Use `.birdcv_runtime/venv/bin/python` on macOS/Linux. Dependency setup logs are in `.birdcv_runtime/setup.log`; execution logs are in `.birdcv_runtime/last_run.log`. To switch notebook Python versions, use a new project folder or remove `.birdcv_runtime/venv` before running again.

## Outputs and hand-off

`.birdcv_runtime/last_result.json` points to the current `display` folder containing `verified_metrics.csv`, `live_predictions.csv`, `benchmark.png` and four genuine prediction figures. The artifact directory also contains raw predictions and the dataset/benchmark protocol. E can consume these records and add analysis after the final results without changing detector or evaluator code.

The result ZIP contains fitted models, numerical evidence and generator hashes. Actual generator source is kept separately in `provenance/generator_sources.json` in the private source package. `bundle_info.json` records the ZIP's SHA-256 and implementation signature. Images are obtained from the assigned Kaggle dataset and generated locally. Library implementations and paper/dataset links are identified in the notebook.

The source-only code ZIP excludes input images, fitted weights, output figures and notebook outputs. The complete sharing folder and result ZIP serve a different purpose; do not substitute them for a course code archive when its size/content rules exclude these assets.
