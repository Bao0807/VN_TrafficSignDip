"""Direction-Aware Safe Data Augmentation for Traffic Sign Classification.

Critical domain rule (QCVN 41:2019/BGTVT):
NEVER apply horizontal flips to directional signs (e.g., No Left Turn vs No Right
Turn, Turn Right Only, Speed Limit digits) because flipping alters semantic class!
"""

from __future__ import annotations

import cv2
import numpy as np


class SafeTrafficSignAugmentor:
    """Applies physically valid photometric and geometric traffic sign augmentations."""

    def __init__(self, directional_class_ids: set[int] | None = None, seed: int = 42) -> None:
        self.directional_class_ids = directional_class_ids or set()
        self.rng = np.random.default_rng(seed)

    def augment(self, img_bgr: np.ndarray, class_id: int) -> np.ndarray:
        """Apply safe random augmentations preserving traffic-law class semantics."""
        out = img_bgr.copy()
        h, w = out.shape[:2]

        # 1. Horizontal flip ONLY for strictly symmetric, non-directional signs
        if class_id not in self.directional_class_ids and self.rng.random() < 0.25:
            out = cv2.flip(out, 1)

        # 2. Small rotation & translation (+/- 12 deg, +/- 6% shift)
        if self.rng.random() < 0.80:
            angle = float(self.rng.uniform(-12.0, 12.0))
            scale = float(self.rng.uniform(0.90, 1.08))
            tx = float(self.rng.uniform(-0.06, 0.06)) * w
            ty = float(self.rng.uniform(-0.06, 0.06)) * h
            m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            m[0, 2] += tx
            m[1, 2] += ty
            out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 3. Mild perspective distortion (simulating vehicle off-axis viewpoint)
        if self.rng.random() < 0.50:
            src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            delta = self.rng.uniform(-0.06, 0.06, size=(4, 2)).astype(np.float32)
            dst = src + delta * np.array([w, h], dtype=np.float32)
            pm = cv2.getPerspectiveTransform(src, dst)
            out = cv2.warpPerspective(out, pm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 4. Photometric illumination shift (gamma + contrast)
        if self.rng.random() < 0.75:
            gamma = float(self.rng.uniform(0.55, 1.85))
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut)

        # 5. Realistic camera degradations: Gaussian noise, directional motion blur, or low-res blur
        r = self.rng.random()
        if r < 0.28:
            sigma = float(self.rng.uniform(3.0, 14.0))
            noise = self.rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        elif r < 0.50:
            # Directional motion blur (simulates vehicle vibration / driving speed)
            k = int(self.rng.choice([3, 5, 7]))
            angle = float(self.rng.uniform(-25.0, 25.0))
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0
            rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
            kernel = cv2.warpAffine(kernel, rot, (k, k))
            ksum = float(np.sum(kernel))
            if ksum > 1e-6:
                kernel /= ksum
                out = cv2.filter2D(out, -1, kernel)
        elif r < 0.62:
            # Downscale-upscale blur (simulates distant traffic signs)
            scale_lr = float(self.rng.uniform(0.35, 0.65))
            sw, sh = max(12, int(w * scale_lr)), max(12, int(h * scale_lr))
            out = cv2.resize(cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        elif r < 0.72:
            out = cv2.GaussianBlur(out, (3, 3), 0)

        return out
