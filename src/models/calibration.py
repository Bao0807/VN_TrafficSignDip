"""Post-hoc Probability Calibration (Temperature Scaling) & ECE Metrics.

Implements Guo et al. (ICML 2017) "On Calibration of Modern Neural Networks":
optimizes a single scalar temperature T > 0 on held-out validation logits to
minimize Negative Log-Likelihood (NLL) without altering top-k ranking or accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply numerically stable temperature-scaled softmax on 1D or 2D logits."""
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
    return probs.astype(np.float32)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Compute mean Negative Log-Likelihood (Cross-Entropy) for 2D logits."""
    t = max(float(temperature), 1e-4)
    z = np.asarray(logits, dtype=np.float64) / t
    y = np.asarray(labels, dtype=np.int64)
    z_max = np.max(z, axis=1, keepdims=True)
    log_sum_exp = z_max.squeeze(1) + np.log(np.sum(np.exp(z - z_max), axis=1))
    correct_logits = z[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp - correct_logits))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) in percentage points (0..100)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0:
        return 0.0

    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(ece * 100.0, 3)


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    t_bounds: tuple[float, float] = (0.15, 5.0),
) -> dict[str, Any]:
    """Fit optimal scalar temperature T* minimizing validation NLL (zero test leakage)."""
    logits_arr = np.asarray(val_logits, dtype=np.float64)
    labels_arr = np.asarray(val_labels, dtype=np.int64)

    probs_before = softmax_with_temperature(logits_arr, temperature=1.0)
    nll_before = compute_nll(logits_arr, labels_arr, temperature=1.0)
    ece_before = compute_ece(probs_before, labels_arr)

    res = minimize_scalar(
        lambda t: compute_nll(logits_arr, labels_arr, temperature=float(t)),
        bounds=t_bounds,
        method="bounded",
    )
    opt_t = float(np.clip(res.x, t_bounds[0], t_bounds[1]))

    probs_after = softmax_with_temperature(logits_arr, temperature=opt_t)
    nll_after = compute_nll(logits_arr, labels_arr, temperature=opt_t)
    ece_after = compute_ece(probs_after, labels_arr)

    return {
        "method": "post_hoc_temperature_scaling",
        "temperature": round(opt_t, 4),
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "ece_before_pct": ece_before,
        "ece_after_pct": ece_after,
        "mean_conf_before_pct": round(float(np.mean(np.max(probs_before, axis=1))) * 100.0, 2),
        "mean_conf_after_pct": round(float(np.mean(np.max(probs_after, axis=1))) * 100.0, 2),
        "val_samples": int(len(labels_arr)),
    }


def save_calibration(payload: dict[str, Any], path: Path) -> None:
    """Persist calibration metadata JSON alongside model weights."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_calibration(path: Path) -> dict[str, Any]:
    """Load calibration JSON, falling back cleanly to neutral T=1.0 if absent."""
    if not path.exists():
        return {"method": "uncalibrated", "temperature": 1.0}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["temperature"] = float(data.get("temperature", 1.0))
        return data
    except Exception:
        return {"method": "uncalibrated", "temperature": 1.0}
