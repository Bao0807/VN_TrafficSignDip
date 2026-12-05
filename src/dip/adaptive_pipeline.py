"""Adaptive Digital Image Processing Pipeline (Rubric 1.2 & 1.5).

Orchestrates spatial filtering (Auto-Gamma, LAB-CLAHE, Bilateral/Median, Unsharp),
frequency-domain diagnostics (2D-FFT spectrum, HF blur detection, Homomorphic),
and HSV + Morphology segmentation with full intermediate image capture.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from .color_morphology import (
    extract_hsv_sign_masks,
    propose_roi_contours,
    render_color_mask_overlay,
)
from .frequency_filters import (
    compute_fft_spectrum,
    compute_hf_blur_score,
    homomorphic_filter,
)
from .spatial_filters import (
    apply_clahe_lab,
    auto_gamma_correction,
    denoise_bilateral,
    denoise_median,
    detect_salt_pepper_ratio,
    render_rgb_histogram_image,
    smart_resize,
    unsharp_mask,
)


@dataclass
class DIPOptions:
    """Toggleable switches for live Web Inspector and Ablation Studies."""

    enable_auto_gamma: bool = True
    enable_clahe_lab: bool = True
    enable_denoise: bool = True
    denoise_method: str = "bilateral"  # "bilateral" | "median"
    enable_homomorphic: bool = False
    enable_adaptive_sharpen: bool = True
    force_sharpen: bool = False
    enable_roi_crop: bool = False
    target_size: int = 64

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DIPResult:
    """Output bundle containing model-ready image, diagnostics, timings & intermediates."""

    processed_bgr: np.ndarray
    enhanced_full_bgr: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)
    roi_boxes: list[dict[str, Any]] = field(default_factory=list)


class AdaptiveDIPPipeline:
    """Configurable DIP pipeline combining Lectures 01-04 & Color/Morphology."""

    def __init__(self, dip_cfg: dict[str, Any] | None = None) -> None:
        self.cfg = dip_cfg or {}
        self._clahe: cv2.CLAHE | None = None

    def _get_clahe(self) -> cv2.CLAHE:
        if self._clahe is None:
            tile = self.cfg.get("clahe_tile_grid_size", [4, 4])
            self._clahe = cv2.createCLAHE(
                clipLimit=float(self.cfg.get("clahe_clip_limit", 2.5)),
                tileGridSize=(int(tile[0]), int(tile[1])),
            )
        return self._clahe

    def __getstate__(self) -> dict[str, Any]:
        return {"cfg": self.cfg}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.cfg = state.get("cfg", {})
        self._clahe = None

    def run(
        self,
        img_bgr: np.ndarray,
        options: DIPOptions | None = None,
        return_intermediates: bool = False,
    ) -> DIPResult:
        opts = options or DIPOptions()
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        intermediates: dict[str, np.ndarray] = {}

        work = img_bgr.copy()
        orig_h, orig_w = work.shape[:2]

        # Step 0: Optional ROI detection (only run when requested or capturing intermediates)
        roi_boxes: list[dict[str, Any]] = []
        cleaned_masks: dict[str, np.ndarray] = {}
        roi_overlay = work
        t0 = time.perf_counter()
        if return_intermediates or opts.enable_roi_crop:
            rois, cleaned_masks, roi_overlay = propose_roi_contours(work, self.cfg)
            roi_boxes = [r.to_dict() for r in rois]
            if opts.enable_roi_crop and rois:
                best = rois[0]
                # Only tight-crop when ROI is meaningfully smaller than full frame
                if (best.w * best.h) < 0.78 * (orig_h * orig_w):
                    work = work[best.y : best.y + best.h, best.x : best.x + best.w].copy()
        timings["hsv_morphology_roi_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Step 1: Frequency-domain & exposure diagnostics (Lecture 04 + 02)
        t0 = time.perf_counter()
        gray_in = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray_in))
        std_luma = float(np.std(gray_in))
        blur_metrics = compute_hf_blur_score(
            work, radius_ratio=float(self.cfg.get("fft_high_freq_radius_ratio", 0.18))
        )
        blur_thresh = float(self.cfg.get("fft_blur_threshold", 0.025))
        lap_thresh = float(self.cfg.get("fft_blur_laplacian_threshold", 280.0))
        is_blurry = (blur_metrics["hf_energy_ratio"] < blur_thresh) and (
            blur_metrics["laplacian_variance"] < lap_thresh
        )
        is_low_light = mean_luma < 82.0
        is_overexposed = mean_luma > 195.0
        timings["fft_diagnostics_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if return_intermediates:
            intermediates["01_original"] = img_bgr.copy()
            intermediates["01_histogram_before"] = render_rgb_histogram_image(work)
            fft_vis, _ = compute_fft_spectrum(work)
            intermediates["03_fft_spectrum"] = fft_vis

        # Step 2: Adaptive Denoising (Lecture 03 Spatial Smoothing)
        # Automatically switches to Median 3x3 when isolated salt-and-pepper impulses are detected.
        t0 = time.perf_counter()
        salt_pepper_ratio = detect_salt_pepper_ratio(work)
        sp_threshold = float(self.cfg.get("salt_pepper_auto_median_threshold", 0.012))
        applied_denoise = "none"
        if opts.enable_denoise:
            if opts.denoise_method == "median" or (
                opts.denoise_method in ("auto", "bilateral") and salt_pepper_ratio >= sp_threshold
            ):
                work = denoise_median(work, ksize=int(self.cfg.get("median_ksize", 3)))
                applied_denoise = "median_auto" if opts.denoise_method != "median" else "median"
            else:
                work = denoise_bilateral(
                    work,
                    d=int(self.cfg.get("bilateral_d", 5)),
                    sigma_color=float(self.cfg.get("bilateral_sigma_color", 45)),
                    sigma_space=float(self.cfg.get("bilateral_sigma_space", 45)),
                )
                applied_denoise = "bilateral"
        timings["spatial_denoise_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Step 3: Illumination & Contrast Normalization (Auto-Gamma, Homomorphic, LAB-CLAHE)
        t0 = time.perf_counter()
        applied_gamma = 1.0
        if opts.enable_homomorphic:
            work = homomorphic_filter(
                work,
                gamma_low=float(self.cfg.get("homomorphic_gamma_low", 0.45)),
                gamma_high=float(self.cfg.get("homomorphic_gamma_high", 1.55)),
                cutoff=float(self.cfg.get("homomorphic_cutoff", 18.0)),
            )
        if opts.enable_auto_gamma:
            work, applied_gamma = auto_gamma_correction(
                work, target_mean=float(self.cfg.get("auto_gamma_target_mean", 128.0))
            )
        if opts.enable_clahe_lab:
            work = apply_clahe_lab(work, clahe_obj=self._get_clahe())
        timings["contrast_clahe_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Step 4: Adaptive Frequency-Guided Unsharp Masking
        t0 = time.perf_counter()
        sharpen_applied = False
        if opts.force_sharpen or (opts.enable_adaptive_sharpen and is_blurry):
            work = unsharp_mask(
                work,
                sigma=float(self.cfg.get("unsharp_sigma", 1.0)),
                strength=float(self.cfg.get("unsharp_strength", 1.15)),
            )
            sharpen_applied = True
        timings["adaptive_sharpen_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        enhanced_full = work.copy()

        # Step 5: Anti-aliased Resampling to Model Input Size
        t0 = time.perf_counter()
        model_ready = smart_resize(work, (opts.target_size, opts.target_size))
        timings["resize_norm_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        timings["total_dip_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        if return_intermediates:
            intermediates["02_enhanced_clahe_denoise"] = enhanced_full
            intermediates["02_histogram_after"] = render_rgb_histogram_image(enhanced_full)
            mask_src = extract_hsv_sign_masks(enhanced_full, self.cfg) if opts.enable_roi_crop else cleaned_masks
            intermediates["04_hsv_morphology_mask"] = render_color_mask_overlay(mask_src)
            intermediates["05_roi_proposal"] = roi_overlay

        gray_out = cv2.cvtColor(enhanced_full, cv2.COLOR_BGR2GRAY)
        diagnostics = {
            "original_size": [orig_w, orig_h],
            "mean_luminance_before": round(mean_luma, 2),
            "mean_luminance_after": round(float(np.mean(gray_out)), 2),
            "rms_contrast_before": round(std_luma, 2),
            "rms_contrast_after": round(float(np.std(gray_out)), 2),
            "applied_gamma": applied_gamma,
            "applied_denoise_method": applied_denoise,
            "salt_pepper_ratio": round(salt_pepper_ratio, 4),
            "hf_energy_ratio": blur_metrics["hf_energy_ratio"],
            "laplacian_variance": blur_metrics["laplacian_variance"],
            "is_blurry": is_blurry,
            "is_low_light": is_low_light,
            "is_overexposed": is_overexposed,
            "sharpen_triggered": sharpen_applied,
            "roi_candidates_count": len(roi_boxes),
        }

        return DIPResult(
            processed_bgr=model_ready,
            enhanced_full_bgr=enhanced_full,
            diagnostics=diagnostics,
            timings_ms=timings,
            intermediates=intermediates,
            roi_boxes=roi_boxes,
        )
