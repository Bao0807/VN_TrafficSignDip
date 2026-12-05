"""Controlled Image Corruptions for Robustness Stress Testing (Rubric 2.5).

Simulates real-world Vietnamese driving challenges:
1. Low light / harsh glare (Gamma shift)
2. Sensor noise (Gaussian & Salt-and-Pepper impulse noise)
3. Vehicle motion blur (directional linear PSF kernel)
4. Viewing angle / perspective tilt
5. Distant small signs (downscale-upscale low resolution)
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_brightness_gamma(img_bgr: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    """Apply power-law illumination degradation (gamma > 1 darkens; gamma < 1 brightens)."""
    g = max(0.2, min(4.0, float(gamma)))
    lut = np.array(
        [np.clip(((i / 255.0) ** g) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(img_bgr, lut)


def apply_gaussian_noise(
    img_bgr: np.ndarray,
    sigma: float = 20.0,
    seed: int = 42,
) -> np.ndarray:
    """Add zero-mean additive white Gaussian noise."""
    if sigma <= 0:
        return img_bgr.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(sigma), size=img_bgr.shape)
    noisy = img_bgr.astype(np.float32) + noise.astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_salt_pepper_noise(
    img_bgr: np.ndarray,
    amount: float = 0.03,
    seed: int = 42,
) -> np.ndarray:
    """Add impulse salt-and-pepper noise (fraction of corrupted pixels)."""
    if amount <= 0:
        return img_bgr.copy()
    rng = np.random.default_rng(seed)
    out = img_bgr.copy()
    h, w = out.shape[:2]
    probs = rng.random((h, w))
    out[probs < (amount / 2.0)] = 0
    out[probs > (1.0 - amount / 2.0)] = 255
    return out


def apply_motion_blur(
    img_bgr: np.ndarray,
    kernel_size: int = 9,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Apply directional linear motion blur simulating motorbike/car camera movement."""
    k = max(3, int(kernel_size) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), float(angle_deg), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(np.sum(kernel))
    if s > 1e-8:
        kernel /= s
    return cv2.filter2D(img_bgr, -1, kernel)


def apply_rotation_perspective(
    img_bgr: np.ndarray,
    angle_deg: float = 14.0,
    perspective_scale: float = 0.06,
) -> np.ndarray:
    """Simulate camera tilt and off-axis perspective distortion."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    if abs(angle_deg) > 0.1:
        rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
        out = cv2.warpAffine(
            out,
            rot,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    if perspective_scale > 0.005:
        dx = w * float(perspective_scale)
        dy = h * float(perspective_scale)
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = np.float32(
            [[dx, dy * 0.5], [w - 1 - dx * 0.4, 0], [w - 1 - dx, h - 1 - dy * 0.5], [0, h - 1]]
        )
        m = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(
            out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    return out


def apply_low_resolution(img_bgr: np.ndarray, downscale_size: int = 20) -> np.ndarray:
    """Simulate a distant small traffic sign resized back up to network input."""
    h, w = img_bgr.shape[:2]
    target = max(8, min(int(downscale_size), min(h, w)))
    small = cv2.resize(img_bgr, (target, target), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_corruption_preset(
    img_bgr: np.ndarray,
    corruption_name: str,
    severity: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Dispatch named corruption presets used by automated stress test & Web Lab."""
    s = max(0.0, float(severity))
    if corruption_name == "clean" or s <= 0.0:
        return img_bgr.copy()
    if corruption_name == "low_light":
        # severity 1 -> gamma 1.8, severity 2 -> gamma 2.5
        return apply_brightness_gamma(img_bgr, gamma=1.0 + 0.85 * s)
    if corruption_name == "glare":
        # severity 1 -> gamma 0.55, severity 2 -> gamma 0.35
        return apply_brightness_gamma(img_bgr, gamma=max(0.30, 1.0 - 0.38 * s))
    if corruption_name == "gaussian_noise":
        return apply_gaussian_noise(img_bgr, sigma=14.0 * s, seed=seed)
    if corruption_name == "salt_pepper":
        return apply_salt_pepper_noise(img_bgr, amount=min(0.12, 0.025 * s), seed=seed)
    if corruption_name == "motion_blur":
        k = max(3, int(round(3 + 4 * s)) | 1)
        return apply_motion_blur(img_bgr, kernel_size=k, angle_deg=12.0)
    if corruption_name == "perspective_tilt":
        return apply_rotation_perspective(
            img_bgr, angle_deg=9.0 * s, perspective_scale=min(0.14, 0.045 * s)
        )
    if corruption_name == "low_resolution":
        size = max(12, int(round(34 - 9 * s)))
        return apply_low_resolution(img_bgr, downscale_size=size)
    raise ValueError(f"Unknown corruption preset: {corruption_name}")
