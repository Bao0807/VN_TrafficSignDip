"""Spatial Domain Image Processing (Lectures 01-03).

Implements resampling, point transforms (Auto-Gamma, LAB-channel CLAHE),
edge-preserving & smoothing filters (Gaussian, Median, Bilateral),
Unsharp Masking, and quantitative quality metrics (PSNR, SSIM, Contrast).
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def smart_resize(img_bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize with anti-aliasing when downscaling (INTER_AREA) and cubic when upscaling."""
    target_w, target_h = size
    h, w = img_bgr.shape[:2]
    if w == target_w and h == target_h:
        return img_bgr.copy()
    interp = cv2.INTER_AREA if (target_w < w or target_h < h) else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (target_w, target_h), interpolation=interp)


def auto_gamma_correction(
    img_bgr: np.ndarray,
    target_mean: float = 128.0,
    min_gamma: float = 0.45,
    max_gamma: float = 2.20,
) -> tuple[np.ndarray, float]:
    """Adaptive power-law (gamma) transform applied via LUT on luminance.

    Formula: s = 255 * (r / 255)^gamma, where gamma = ln(target/255) / ln(mean/255).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    mean_val = float(np.mean(v_channel))
    clamped_mean = max(10.0, min(245.0, mean_val))
    raw_gamma = math.log(target_mean / 255.0) / math.log(clamped_mean / 255.0)
    gamma = float(np.clip(raw_gamma, min_gamma, max_gamma))

    # Avoid unnecessary distortion when exposure is already balanced
    if 0.88 <= gamma <= 1.12:
        return img_bgr.copy(), 1.0

    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    hsv[:, :, 2] = cv2.LUT(v_channel, lut)
    corrected = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return corrected, round(gamma, 3)


def detect_salt_pepper_ratio(img_bgr: np.ndarray, low_thresh: int = 3, high_thresh: int = 252) -> float:
    """Estimate fraction of isolated impulse (salt-and-pepper) pixels via median residual.

    Distinguishes genuine salt-and-pepper spikes from clean white/black sign backgrounds
    by checking pixels that are BOTH extreme (<=3 or >=252) AND differ sharply from
    their local 3x3 median neighborhood.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - med.astype(np.int16))
    is_extreme = (gray <= low_thresh) | (gray >= high_thresh)
    is_impulse = is_extreme & (diff >= 60)
    return float(np.mean(is_impulse))


def apply_clahe_lab(
    img_bgr: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (4, 4),
    clahe_obj: cv2.CLAHE | None = None,
) -> np.ndarray:
    """Apply CLAHE strictly on the L (lightness) channel of CIELAB space.

    Applying histogram equalization directly on R, G, B distorts traffic sign
    chromaticity (red/yellow/blue). Restricting CLAHE to L preserves hue fidelity.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = clahe_obj or cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def denoise_gaussian(img_bgr: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Gaussian low-pass spatial smoothing filter."""
    k = max(3, int(ksize) | 1)
    return cv2.GaussianBlur(img_bgr, (k, k), 0)


def denoise_median(img_bgr: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Non-linear Median filter (optimal against impulse / salt-and-pepper noise)."""
    k = max(3, int(ksize) | 1)
    return cv2.medianBlur(img_bgr, k)


def denoise_bilateral(
    img_bgr: np.ndarray,
    d: int = 5,
    sigma_color: float = 45.0,
    sigma_space: float = 45.0,
) -> np.ndarray:
    """Edge-preserving Bilateral Filter.

    Smooths sensor noise on flat sign regions while keeping sharp borders and
    inner speed digits / directional arrows intact.
    """
    return cv2.bilateralFilter(img_bgr, int(d), float(sigma_color), float(sigma_space))


def unsharp_mask(
    img_bgr: np.ndarray,
    sigma: float = 1.0,
    strength: float = 1.15,
) -> np.ndarray:
    """Unsharp Masking sharpening: I_sharp = (1 + k) * I - k * Gaussian(I)."""
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), float(sigma))
    sharpened = cv2.addWeighted(
        img_bgr, 1.0 + float(strength), blurred, -float(strength), 0
    )
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def compute_psnr_ssim(clean_bgr: np.ndarray, test_bgr: np.ndarray) -> dict[str, float]:
    """Compute PSNR (dB), SSIM, and RMS Contrast on luminance channel."""
    if clean_bgr.shape != test_bgr.shape:
        test_bgr = smart_resize(test_bgr, (clean_bgr.shape[1], clean_bgr.shape[0]))

    clean_f = clean_bgr.astype(np.float64)
    test_f = test_bgr.astype(np.float64)
    mse = float(np.mean((clean_f - test_f) ** 2))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * math.log10((255.0 ** 2) / mse))

    # Structural Similarity (SSIM) on grayscale luminance (Wang et al. 2004)
    g1 = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(g1, (7, 7), 1.5)
    mu2 = cv2.GaussianBlur(g2, (7, 7), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(g1 * g1, (7, 7), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(g2 * g2, (7, 7), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(g1 * g2, (7, 7), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim = float(np.mean(num / np.maximum(den, 1e-12)))

    contrast = float(np.std(g2))
    return {
        "psnr_db": round(psnr, 3),
        "ssim": round(float(np.clip(ssim, -1.0, 1.0)), 4),
        "rms_contrast": round(contrast, 2),
    }


def render_rgb_histogram_image(
    img_bgr: np.ndarray,
    width: int = 320,
    height: int = 160,
) -> np.ndarray:
    """Render a clean technical RGB intensity histogram on a dark slate canvas."""
    canvas = np.full((height, width, 3), (30, 23, 15), dtype=np.uint8)  # BGR dark slate

    # Subtle grid lines
    for frac in (0.25, 0.5, 0.75):
        y = int(height * frac)
        cv2.line(canvas, (0, y), (width, y), (52, 42, 30), 1)
    for frac in (0.25, 0.5, 0.75):
        x = int(width * frac)
        cv2.line(canvas, (x, 0), (x, height), (52, 42, 30), 1)

    channel_colors = [
        (246, 130, 59),   # Blue channel -> Sky/Blue (#3B82F6 in BGR)
        (129, 185, 16),   # Green channel -> Emerald (#10B981 in BGR)
        (68, 68, 239),    # Red channel -> Red (#EF4444 in BGR)
    ]

    pad_top = 14
    pad_bottom = 10
    plot_h = height - pad_top - pad_bottom

    xs = np.round(np.arange(256, dtype=np.float32) * (width - 1) / 255.0).astype(np.int32)
    for idx, color in enumerate(channel_colors):
        hist = cv2.calcHist([img_bgr], [idx], None, [256], [0, 256]).flatten()
        hist = cv2.GaussianBlur(hist.reshape(-1, 1), (5, 1), 0).flatten()
        max_val = float(np.max(hist))
        if max_val > 0:
            hist = hist / max_val
        ys = (height - pad_bottom - np.round(hist * plot_h)).astype(np.int32)
        pts_arr = np.column_stack((xs, ys)).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_arr], False, color, 2, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "RGB Intensity Distribution (0-255)",
        (8, 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )
    return canvas
