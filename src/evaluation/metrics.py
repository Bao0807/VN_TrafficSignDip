"""Quantitative Evaluation Metrics (Rubric 2.2): Classification, ROI IoU/Dice, FPS."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    probs: np.ndarray | None = None,
    num_classes: int = 16,
) -> dict[str, Any]:
    """Compute standard recognition metrics including Top-3 Accuracy & Confusion Matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(num_classes))
    present_labels = sorted(set(yt.tolist())) if len(yt) > 0 else labels

    acc = float(accuracy_score(yt, yp))
    macro_p = float(precision_score(yt, yp, labels=present_labels, average="macro", zero_division=0))
    macro_r = float(recall_score(yt, yp, labels=present_labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(yt, yp, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=present_labels, average="weighted", zero_division=0))
    per_class_f1 = f1_score(yt, yp, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)

    top3_acc = acc
    if probs is not None and probs.ndim == 2 and probs.shape[1] >= 3:
        top3_idx = np.argsort(probs, axis=1)[:, -3:]
        hits = [int(yt[i] in top3_idx[i]) for i in range(len(yt))]
        top3_acc = float(np.mean(hits))

    return {
        "accuracy": round(acc * 100.0, 2),
        "macro_precision": round(macro_p * 100.0, 2),
        "macro_recall": round(macro_r * 100.0, 2),
        "macro_f1": round(macro_f1 * 100.0, 2),
        "weighted_f1": round(weighted_f1 * 100.0, 2),
        "top3_accuracy": round(top3_acc * 100.0, 2),
        "per_class_f1": [round(float(v) * 100.0, 2) for v in per_class_f1],
        "confusion_matrix": cm.tolist(),
    }


def benchmark_latency_fps(
    infer_fn: Callable[[Any], Any],
    samples: list[Any],
    warmup: int = 5,
    max_runs: int = 80,
) -> dict[str, float]:
    """Measure CPU inference latency (ms) and throughput (FPS)."""
    if not samples:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}

    for i in range(min(warmup, len(samples))):
        infer_fn(samples[i])

    times_ms: list[float] = []
    n_runs = min(max_runs, len(samples))
    for i in range(n_runs):
        t0 = time.perf_counter()
        infer_fn(samples[i])
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)
    return {
        "mean_ms": round(mean_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "fps": round(fps, 1),
    }


def compute_roi_iou_dice(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> dict[str, float]:
    """Compute IoU and Dice coefficient between two (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, aw * ah)
    area_b = max(0, bw * bh)
    union = area_a + area_b - inter
    iou = inter / max(union, 1)
    dice = (2.0 * inter) / max(area_a + area_b, 1)
    return {"iou": round(float(iou), 4), "dice": round(float(dice), 4)}
