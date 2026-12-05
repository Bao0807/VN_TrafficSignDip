"""Frequency Domain Image Processing (Lecture 04).

Implements 2D-FFT centered magnitude spectrum visualization, high-frequency
energy blur diagnostics, Butterworth filtering, and Homomorphic illumination
normalization on luminance.
"""

from __future__ import annotations

import cv2
import numpy as np


def compute_fft_spectrum(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered 2D-FFT log magnitude spectrum for visualization & analysis."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    # Apply 2D Hann window to reduce border spectral leakage
    win_y = np.hanning(max(h, 2))[:h]
    win_x = np.hanning(max(w, 2))[:w]
    window = np.outer(win_y, win_x).astype(np.float32)
    windowed = (gray - float(np.mean(gray))) * window

    fft_shift = np.fft.fftshift(np.fft.fft2(windowed))
    magnitude = np.abs(fft_shift)
    log_mag = np.log1p(magnitude)
    max_log = float(np.max(log_mag))
    norm = (log_mag / max_log * 255.0).astype(np.uint8) if max_log > 1e-8 else np.zeros((h, w), dtype=np.uint8)
    spectrum_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    return spectrum_bgr, magnitude


def compute_hf_blur_score(
    img_bgr: np.ndarray,
    radius_ratio: float = 0.18,
    analysis_size: int = 128,
) -> dict[str, float]:
    """Measure image sharpness in the frequency domain via High-Frequency Energy Ratio.

    Normalizes resolution to `analysis_size x analysis_size` before FFT so the
    high-frequency threshold remains consistent across small crops and large photos.
    Motion blur and defocus attenuate high spatial frequencies dramatically.
    Returns both the FFT HF-ratio (0..1) and spatial Laplacian variance.
    """
    gray_raw = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h0, w0 = gray_raw.shape[:2]
    if h0 != analysis_size or w0 != analysis_size:
        interp = cv2.INTER_AREA if (h0 > analysis_size or w0 > analysis_size) else cv2.INTER_CUBIC
        gray = cv2.resize(gray_raw, (analysis_size, analysis_size), interpolation=interp).astype(np.float32)
    else:
        gray = gray_raw.astype(np.float32)

    h, w = gray.shape
    fft_shift = np.fft.fftshift(np.fft.fft2(gray - float(np.mean(gray))))
    power = np.abs(fft_shift) ** 2

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    cutoff_r = max(2.0, float(radius_ratio) * min(h, w) / 2.0)

    total_energy = float(np.sum(power)) + 1e-8
    hf_energy = float(np.sum(power[dist > cutoff_r]))
    hf_ratio = hf_energy / total_energy

    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return {
        "hf_energy_ratio": round(float(hf_ratio), 4),
        "laplacian_variance": round(lap_var, 2),
    }


def butterworth_filter(
    img_bgr: np.ndarray,
    cutoff: float = 24.0,
    order: int = 2,
    highpass: bool = False,
) -> np.ndarray:
    """Apply 2D Butterworth Low-Pass or High-Pass filter on CIELAB lightness channel."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    h, w = l_ch.shape

    fft_shift = np.fft.fftshift(np.fft.fft2(l_ch))
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    d0 = max(1.0, float(cutoff))
    if highpass:
        # H_hp = 1 / (1 + (D0 / D)^(2n))
        h_mask = 1.0 / (1.0 + (d0 / np.maximum(dist, 1e-5)) ** (2 * order))
        h_mask[int(cy), int(cx)] = 0.0
    else:
        # H_lp = 1 / (1 + (D / D0)^(2n))
        h_mask = 1.0 / (1.0 + (dist / d0) ** (2 * order))

    filtered = np.fft.ifft2(np.fft.ifftshift(fft_shift * h_mask))
    l_out = np.clip(np.real(filtered), 0, 255).astype(np.uint8)
    lab[:, :, 0] = l_out
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def homomorphic_filter(
    img_bgr: np.ndarray,
    gamma_low: float = 0.45,
    gamma_high: float = 1.55,
    cutoff: float = 18.0,
    c: float = 1.0,
) -> np.ndarray:
    """Homomorphic filtering in log-frequency domain to normalize uneven illumination.

    Models image intensity as I(x,y) = L(x,y) * R(x,y) (low-freq illumination *
    high-freq reflectance). Attenuates low frequencies (shadows/glare) and boosts
    high frequencies (sign borders & pictograms) strictly on the L channel.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32) / 255.0
    h, w = l_ch.shape

    log_l = np.log(l_ch + 1e-3)
    fft_shift = np.fft.fftshift(np.fft.fft2(log_l))

    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist_sq = (yy - cy) ** 2 + (xx - cx) ** 2
    d0_sq = max(1.0, float(cutoff) ** 2)

    h_homo = (gamma_high - gamma_low) * (1.0 - np.exp(-float(c) * (dist_sq / d0_sq))) + gamma_low
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(fft_shift * h_homo)))
    exp_l = np.exp(filtered) - 1e-3

    # Robust percentile normalization to avoid outlier clipping
    p1, p99 = np.percentile(exp_l, (1.0, 99.0))
    if p99 - p1 > 1e-6:
        exp_l = (exp_l - p1) / (p99 - p1)
    l_out = np.clip(exp_l * 255.0, 0, 255).astype(np.uint8)

    lab[:, :, 0] = l_out
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
