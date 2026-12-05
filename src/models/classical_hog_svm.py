"""Baseline 1 (Classical Computer Vision): HOG + HSV Color Histogram + RBF-SVM.

Implements Rubric 1.3 & 2.4 classical reference baseline. Combines shape/edge
descriptors (Histogram of Oriented Gradients) with chromatic cues (HSV 2D hist)
to distinguish QCVN sign shapes and color families without deep learning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dip.spatial_filters import smart_resize


def render_hog_visualization(
    img_bgr: np.ndarray,
    size: int = 64,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Return a high-contrast BGR visualization of HOG edge orientation cells.

    Computes visualization on a fast 64x64 grid and scales cleanly to `size` (~7x faster on CPU).
    """
    compute_size = min(int(size), 64)
    resized = smart_resize(img_bgr, (compute_size, compute_size))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, hog_img = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        visualize=True,
    )
    max_v = float(np.max(hog_img))
    norm = (hog_img / max_v * 255.0).astype(np.uint8) if max_v > 1e-8 else np.zeros_like(gray)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
    if compute_size != size:
        colored = cv2.resize(colored, (int(size), int(size)), interpolation=cv2.INTER_NEAREST)
    return colored


class ClassicalHOGSVMClassifier:
    """HOG + HSV Color Histogram feature extractor paired with balanced RBF-SVM."""

    def __init__(
        self,
        image_size: int = 64,
        orientations: int = 9,
        pixels_per_cell: tuple[int, int] = (8, 8),
        cells_per_block: tuple[int, int] = (2, 2),
        hsv_hist_bins: tuple[int, int] = (12, 6),
        svm_c: float = 8.0,
        svm_gamma: str | float = "scale",
        random_state: int = 42,
    ) -> None:
        self.image_size = int(image_size)
        self.orientations = int(orientations)
        self.pixels_per_cell = tuple(pixels_per_cell)
        self.cells_per_block = tuple(cells_per_block)
        self.hsv_hist_bins = tuple(hsv_hist_bins)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        C=float(svm_c),
                        gamma=svm_gamma,
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.classes_: np.ndarray | None = None
        self.num_classes_: int | None = None

    def extract_features(self, img_bgr: np.ndarray) -> np.ndarray:
        """Extract concatenated [HOG, Hue-Sat Color Histogram] feature vector."""
        resized = smart_resize(img_bgr, (self.image_size, self.image_size))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        hog_vec = hog(
            gray,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float32)

        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [self.hsv_hist_bins[0], self.hsv_hist_bins[1]],
            [0, 180, 0, 256],
        ).flatten()
        hist = hist / (float(np.sum(hist)) + 1e-8)

        return np.concatenate([hog_vec, hist.astype(np.float32)], axis=0)

    def fit(
        self,
        images_bgr: list[np.ndarray],
        labels: list[int] | np.ndarray,
        num_classes: int | None = None,
    ) -> "ClassicalHOGSVMClassifier":
        x_mat = np.vstack([self.extract_features(img) for img in images_bgr])
        y_arr = np.asarray(labels, dtype=np.int64)
        self.pipeline.fit(x_mat, y_arr)
        self.classes_ = self.pipeline.named_steps["svm"].classes_
        self.num_classes_ = int(num_classes) if num_classes is not None else int(np.max(self.classes_) + 1)
        return self

    def _expand_probs(self, raw_probs: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        n_cls = int(self.num_classes_) if self.num_classes_ is not None else int(np.max(self.classes_) + 1)
        if len(self.classes_) == n_cls and np.array_equal(self.classes_, np.arange(n_cls)):
            return raw_probs
        full = np.zeros((raw_probs.shape[0], n_cls), dtype=np.float64)
        for col_i, cid in enumerate(self.classes_):
            if 0 <= int(cid) < n_cls:
                full[:, int(cid)] = raw_probs[:, col_i]
        return full

    def predict_proba_single(self, img_bgr: np.ndarray) -> tuple[int, np.ndarray]:
        feat = self.extract_features(img_bgr).reshape(1, -1)
        probs = self._expand_probs(self.pipeline.predict_proba(feat))[0]
        best_idx = int(np.argmax(probs))
        return best_idx, probs

    def predict_batch(self, images_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        x_mat = np.vstack([self.extract_features(img) for img in images_bgr])
        probs = self._expand_probs(self.pipeline.predict_proba(x_mat))
        preds = np.argmax(probs, axis=1)
        return preds, probs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "image_size": self.image_size,
            "orientations": self.orientations,
            "pixels_per_cell": self.pixels_per_cell,
            "cells_per_block": self.cells_per_block,
            "hsv_hist_bins": self.hsv_hist_bins,
            "pipeline": self.pipeline,
            "classes_": self.classes_,
            "num_classes_": self.num_classes_,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: Path) -> "ClassicalHOGSVMClassifier":
        payload = joblib.load(path)
        obj = cls(
            image_size=payload["image_size"],
            orientations=payload["orientations"],
            pixels_per_cell=payload["pixels_per_cell"],
            cells_per_block=payload["cells_per_block"],
            hsv_hist_bins=payload["hsv_hist_bins"],
        )
        obj.pipeline = payload["pipeline"]
        obj.classes_ = payload["classes_"]
        obj.num_classes_ = payload.get("num_classes_", int(np.max(obj.classes_) + 1) if obj.classes_ is not None else None)
        return obj
