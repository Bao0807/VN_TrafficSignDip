"""Unit tests for Core Digital Image Processing modules (Lectures 01-04)."""

from __future__ import annotations

import numpy as np

from src.data.qcvn_renderer import render_qcvn_sign
from src.dip.adaptive_pipeline import AdaptiveDIPPipeline, DIPOptions
from src.dip.color_morphology import propose_roi_contours
from src.dip.corruptions import apply_gaussian_noise, apply_motion_blur, apply_salt_pepper_noise
from src.dip.frequency_filters import butterworth_filter, compute_fft_spectrum, compute_hf_blur_score, homomorphic_filter
from src.dip.spatial_filters import (
    apply_clahe_lab,
    auto_gamma_correction,
    compute_psnr_ssim,
    denoise_bilateral,
    denoise_median,
    unsharp_mask,
)


def _sample_sign_bgr() -> np.ndarray:
    img, _ = render_qcvn_sign("speed_limit_50", size=96)
    return img


def test_spatial_filters_preserve_shape_and_dtype() -> None:
    img = _sample_sign_bgr()
    gamma_img, gamma = auto_gamma_correction(img)
    clahe_img = apply_clahe_lab(img)
    bilat_img = denoise_bilateral(img)
    sharp_img = unsharp_mask(img)

    for out in (gamma_img, clahe_img, bilat_img, sharp_img):
        assert out.shape == img.shape
        assert out.dtype == np.uint8
    assert 0.4 <= gamma <= 2.3


def test_median_filter_improves_salt_pepper_psnr() -> None:
    clean = _sample_sign_bgr()
    noisy = apply_salt_pepper_noise(clean, amount=0.05, seed=12)
    restored = denoise_median(noisy, ksize=3)

    m_noisy = compute_psnr_ssim(clean, noisy)
    m_restored = compute_psnr_ssim(clean, restored)
    assert m_restored["psnr_db"] > m_noisy["psnr_db"] + 5.0
    assert m_restored["ssim"] > m_noisy["ssim"]


def test_frequency_domain_detects_motion_blur() -> None:
    sharp = _sample_sign_bgr()
    blurred = apply_motion_blur(sharp, kernel_size=11, angle_deg=0.0)

    spec_bgr, mag = compute_fft_spectrum(sharp)
    assert spec_bgr.shape == sharp.shape
    assert np.isfinite(mag).all()

    hf_sharp = compute_hf_blur_score(sharp)["hf_energy_ratio"]
    hf_blur = compute_hf_blur_score(blurred)["hf_energy_ratio"]
    assert hf_sharp > hf_blur

    homo = homomorphic_filter(sharp)
    bw = butterworth_filter(sharp, cutoff=20.0, highpass=False)
    assert homo.shape == sharp.shape and bw.shape == sharp.shape


def test_adaptive_pipeline_returns_all_intermediates_and_rois() -> None:
    img = _sample_sign_bgr()
    noisy = apply_gaussian_noise(img, sigma=15.0, seed=42)
    dip = AdaptiveDIPPipeline()
    res = dip.run(noisy, options=DIPOptions(target_size=64), return_intermediates=True)

    assert res.processed_bgr.shape == (64, 64, 3)
    for key in (
        "01_original",
        "01_histogram_before",
        "02_enhanced_clahe_denoise",
        "02_histogram_after",
        "03_fft_spectrum",
        "04_hsv_morphology_mask",
        "05_roi_proposal",
    ):
        assert key in res.intermediates
        assert res.intermediates[key].dtype == np.uint8

    rois, _, _ = propose_roi_contours(img)
    assert len(rois) >= 1


def test_adaptive_pipeline_auto_switches_to_median_on_salt_pepper() -> None:
    clean = _sample_sign_bgr()
    sp_noisy = apply_salt_pepper_noise(clean, amount=0.05, seed=99)
    dip = AdaptiveDIPPipeline()

    res_clean = dip.run(clean, options=DIPOptions(target_size=64), return_intermediates=False)
    res_sp = dip.run(sp_noisy, options=DIPOptions(target_size=64), return_intermediates=False)
    assert res_clean.diagnostics["applied_denoise_method"] == "bilateral"
    assert res_sp.diagnostics["applied_denoise_method"] == "median_auto"


def test_post_hoc_temperature_scaling_reduces_ece_and_nll() -> None:
    from src.models.calibration import fit_temperature_scaling

    rng = np.random.default_rng(7)
    labels = rng.integers(0, 16, size=300)
    logits = rng.normal(0.0, 0.25, size=(300, 16))
    logits[np.arange(300), labels] += 2.0

    cal = fit_temperature_scaling(logits, labels)
    assert cal["nll_after"] < cal["nll_before"]
    assert cal["ece_after_pct"] < cal["ece_before_pct"]
    assert 0.15 <= cal["temperature"] <= 5.0
