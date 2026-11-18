# V2 integration and evidence notes

V2 preserves the original B/C/D hand-offs. The final test table below comes from a complete new inference run using unchanged fitted models and the delivered D evaluator. All five raw prediction files are included in the result bundle. The original D summary is retained under `evidence/D_historical/` and is not substituted for the new run.

## Adopted changes

- B: retain the hard-negative mining ablation and its provenance. Supplied AP values lack raw scores and combine training/software environments. They remain labelled exploratory. Optional default mode now refits both variants in the same environment, with one inference process for comparable timing.
- C: independently replay all four validation configurations. NMS 0.60 has validation AP50 83.9070%, versus 83.8256% for 0.50: a gain of 0.0814 percentage points. Its validation F1 is lower and small-bird recall is unchanged. The AP-based choice is retained; it is not described as improving every metric. Source YOLO NMS remains 0.50.
- D: adopt one-to-one matching, score-ranked 101-point AP50/AP75, validation-selected F1 thresholds, per-image absolute count error, relative-area small-bird recall and five deterministic conditions. Supply complete new test predictions so AP can be recomputed. Exact generator source is retained in the private source package at `provenance/generator_sources.json`; the result bundle contains hashes only.
- A/integration: one self-contained notebook, compatible Python 3.10–3.13 worker setup, source/cache signatures, checksum-pinned local/remote assets, fresh live examples using fusion NMS 0.60, standalone timing provenance, metric/cache checks and a source-only submission archive.

## Current results

On clean test images, full-frame YOLO AP50 is 84.618% and tiled YOLO AP50 is 86.267%, a difference of 1.649 percentage points. This comparison belongs to this benchmark environment. Tiling is an inference variant using the same fitted checkpoint. Strong blur can favour the full-frame configuration; the results do not show universal improvement.

| Condition | Method | AP50 (%) | F1 | Small recall | Count MAE |
|---|---|---:|---:|---:|---:|
| clean | HOG + SVM | 0.662 | 0.0342 | 0.0330 | 10.592 |
| clean | YOLO11n full | 84.618 | 0.8109 | 0.6495 | 1.142 |
| clean | YOLO11n tiles NMS 0.6 | 86.267 | 0.8210 | 0.6679 | 1.050 |
| blur_mild | HOG + SVM | 0.916 | 0.0302 | 0.0440 | 15.058 |
| blur_mild | YOLO11n full | 82.995 | 0.7975 | 0.5303 | 1.508 |
| blur_mild | YOLO11n tiles NMS 0.6 | 83.801 | 0.7888 | 0.5174 | 1.637 |
| blur_strong | HOG + SVM | 0.155 | 0.0144 | 0.0202 | 28.375 |
| blur_strong | YOLO11n full | 69.720 | 0.6534 | 0.2220 | 2.925 |
| blur_strong | YOLO11n tiles NMS 0.6 | 68.146 | 0.6063 | 0.1761 | 3.233 |
| low_light_mild | HOG + SVM | 2.065 | 0.0426 | 0.0239 | 5.783 |
| low_light_mild | YOLO11n full | 84.631 | 0.8138 | 0.6569 | 1.142 |
| low_light_mild | YOLO11n tiles NMS 0.6 | 86.658 | 0.8278 | 0.6752 | 1.142 |
| low_light_strong | HOG + SVM | 1.376 | 0.0064 | 0.0037 | 6.208 |
| low_light_strong | YOLO11n full | 80.948 | 0.7810 | 0.5615 | 1.475 |
| low_light_strong | YOLO11n tiles NMS 0.6 | 82.216 | 0.7760 | 0.5541 | 1.542 |

The benchmark used Python 3.13.9, Torch 2.6.0+cu124, NumPy 2.2.6, NVIDIA GeForce RTX 4060 Laptop GPU for YOLO, and CPU HOG with requested Torch threads 5. C's historical validation latency uses a different CPU environment and is kept separate. All training times belong to the original training logs, not a new fit in this integration.

The shorter default Run All comes from reusing fitted models and complete prediction records. It is not a claim of faster full training or full-test HOG inference. Accuracy and validation thresholds are still recomputed from the saved boxes/scores, and four cases are inferred afresh.

## Interpretation limits

There is one original training seed/checkpoint, not a statistical significance study. Distortions are synthetic and preserve the annotation geometry. Official source groups and byte-identical overlap are checked; near-duplicate image leakage has not been excluded by perceptual matching. Empty annotation files may contain visible unlabelled birds, so unmatched detections should not automatically be called imaginary birds. Model selection uses validation only; test images are not used to choose the fusion threshold.

## E hand-off

Read `.birdcv_runtime/last_result.json` to locate `display_directory` and `artifact_directory`. Use `verified_metrics.csv`, `verified_validation.csv`, `live_predictions.csv`, the four diagnostic figures and the complete raw prediction JSONL records. Preserve method names, official splits, condition names and frozen operating thresholds. Add analysis after the final-results cells; do not replace shared matching/AP with another evaluator. Report/video and E's contribution still require their own final integration.

## Reproduction and download status

Default Run All uses the companion result ZIP and does not train. `RETRAIN=True` contains the full fitting/calibration/test path and exports a separate result bundle. The new complete training path was not executed during this integration; the frozen-model full inference experiment was. Validation records list only checks actually performed.

The implementation repository `Birdcv` stays private. Its release is a backup for authenticated collaborators. The separate public `Birdcv-artifacts` repository contains only the model/numerical result ZIP and checksum; no project source is published. The notebook's configured anonymous download URL is `https://github.com/Firmman771850280/Birdcv-artifacts/releases/download/v2.0.0/birdcv_artifacts_v2.zip`. The exact ZIP must match SHA-256 `faab7571c0e1de462fb390ec88ee71e3291c62e7706297bf0152abf2b93d4234`. A local companion ZIP avoids the result download.

## Executed validation

Windows Python 3.13.9: initial cold GPU Run All 139.1 s (including installation and assigned-data download); warm GPU Run All 32.9 s; relocated CPU Run All with a downloaded result ZIP 51.8 s (installed worker, supplied local data, local HTTP mirror). The final public GitHub ZIP was then downloaded without credentials or a local result ZIP, and CPU Run All passed in 34.6 s with the exact current SHA-256. All 23 code cells ran and all five figures were embedded, with no notebook errors. CPU/GPU cached metric CSVs and the four live examples' TP/FP/FN counts matched. Twelve metric/cache checks and twelve exact contributed-pipeline comparisons passed. All 129 original files in the preservation snapshot retained their hashes. See `validation_summary.json` and `validation/` for records. Other OS/Python combinations and the complete optional retraining/ablation paths were not fully executed in this integration.
