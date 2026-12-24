# Beach Bird Detection

Open `COMP9517_BirdCV_RunAll.ipynb` in Jupyter and select **Run All**. The notebook shows the training curves, recomputes the test metrics from verified predictions, and infers four examples with the released models. It also renders six cases and summarizes performance by bird count and box size. The first run downloads any missing dependencies, dataset and result bundle.

`COMP9517_BirdCV_V4_Source.zip` contains the notebook and source files. Its default replay uses the separately versioned `birdcv_artifacts_v3.zip`. Place a matching copy beside the notebook for local use, or let the notebook download and verify it. [Result bundle release](https://github.com/Firmman771850280/Birdcv-artifacts/releases/tag/v3.0.0)

## Source layout

```text
COMP9517_BirdCV_RunAll.ipynb  Experiment, results and demonstration
birdcv/                     Data, detectors, metrics and visualizations
experiment.py               Training, validation and benchmark
profile.json                Experiment parameters
run_experiment.py           Notebook worker entry point
notebook_runtime.py         Worker and dependencies
assets.py                   Dataset and download utilities
result_bundle.py            Result bundle verification
presentation.py             Metric replay, plots and live examples
subgroup_analysis.py        Statistics and case selection
subgroup_cases.py           Box verification and case figures
requirements.txt            Dependency pins
tests/                      Cache, HOG and metric tests
sync_notebook.py             Synchronize notebook source cells
```

## Environment and tests

The notebook prepares a Python 3.10–3.13 worker. A newer kernel can locate or install a Python 3.13 interpreter through uv. Set `BIRDCV_PYTHON` to point to a supported interpreter or `PREFER_GPU=False` to run on CPU. The worker checks Torchvision operators and CUDA availability before using a GPU. [uv Python installation](https://docs.astral.sh/uv/guides/install-python/)

To run the unit tests, use a supported Python environment and run these commands from the extracted source directory.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

On Python 3.13, `requirements.txt` pins NumPy 2.2.6 and OpenCV package 4.12.0.88. The worker prints the imported module versions and records them in `last_result.json`. Use the dependency pins for setup and the worker record for the libraries loaded during replay. The archived test protocol describes the original benchmark. Full test metrics can be checked by replaying the released boxes and scores. Fresh training and live examples can vary with the device and library environment.

## Reproduce the experiment

Set `RETRAIN=True` to repeat fitting, validation selection and all five test conditions. This takes substantially longer than the demonstration. YOLO11n fits a 30-epoch schedule from the pinned pretrained checkpoint. HOG–SVM fits a contrast control, a mining control and a mined detector on the same training split. Validation selects the HOG configuration, tile-fusion NMS and confidence thresholds. The released benchmark also evaluates the 12-epoch YOLO reference.

Set `BIRDCV_DATA_DIR` to use a local copy of the extracted dataset. Set `BIRDCV_WORK_DIR` to choose a different cache location. The worker saves tables and plots under `display/`, including all six case figures under `subgroup_analysis/examples/`. `last_result.json` records the latest output location. Retraining writes a new result bundle under its own run directory.

## Benchmark timing

The selected HOG pipeline with contrast weighting and no mining took **58.5 s on CPU** in a separate refit on all 1,369 training images. This measures feature extraction and one SVM fit. The original 72.1 s covers feature extraction and both initial SVM fits. The 439.6 s in the released HOG record also includes the two mining rounds. YOLO11n training took **681.4 s on an NVIDIA GeForce RTX 4060 Laptop GPU**, with one checkpoint shared by full-image and tiled inference. Inference timings refer to the recorded benchmark on the respective devices.

## Maintenance

The result ZIP hash and a signature over the experiment source and profile bind the benchmark to its detector and evaluation settings. If those settings change, generate corresponding updated results. After editing embedded source files, run `python sync_notebook.py` from the extracted source directory with `nbformat` available, then use Run All to refresh the notebook outputs.

## Dataset and references

Kai Liu. *Beach Bird Detection Dataset v1.0*. Kaggle, September 2026. [Dataset](https://www.kaggle.com/datasets/liugalhigh/beach-bird)

The HOG descriptor follows Dalal and Triggs. Slicing-aided inference is related work for the tiled method. [Dalal and Triggs](https://doi.org/10.1109/CVPR.2005.177) · [Akyon et al.](https://arxiv.org/abs/2202.06934)

The project implements window extraction, fitting, tiling and fusion, matching, and analysis using the following libraries. [scikit-learn LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [PyTorch](https://pytorch.org/) · [Torchvision NMS](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html) · [OpenCV](https://opencv.org/) · [NumPy](https://numpy.org/) · [Pillow](https://python-pillow.org/) · [Matplotlib](https://matplotlib.org/) · [pandas](https://pandas.pydata.org/) · [PyYAML](https://pyyaml.org/)
