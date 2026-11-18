"""Validation inference helper for B's optional HOG ablation."""
import time
import cv2
import numpy as np
import torch
from .data import read_rgb


def predict(detectors, samples, condition, seed, threads):
    if condition != 'clean':
        raise ValueError('This helper is for clean validation. Use v2_runner for the five-condition experiment.')
    predictions, times = {}, {}
    for name, detector in detectors.items():
        detector(read_rgb(samples[0].path))
        torch.set_num_threads(threads); cv2.setNumThreads(1)
        values, durations = [], []
        for index, sample in enumerate(samples, 1):
            image = read_rgb(sample.path)
            # B compares CPU HOG variants; file decoding is excluded from latency.
            start = time.perf_counter()
            values.append(detector(image))
            durations.append(time.perf_counter() - start)
            if index % 60 == 0 or index == len(samples):
                print(f'Validation | {name}: {index}/{len(samples)}', flush=True)
        predictions[name], times[name] = values, np.asarray(durations)
    return predictions, times
