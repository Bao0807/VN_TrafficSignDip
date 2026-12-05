"""Core Digital Image Processing (DIP) modules aligned with Lectures 01-04."""

from .adaptive_pipeline import AdaptiveDIPPipeline, DIPOptions, DIPResult
from .color_morphology import (
    ROICandidate,
    apply_morphology_cleanup,
    extract_hsv_sign_masks,
    propose_roi_contours,
)
from .corruptions import (
    apply_brightness_gamma,
    apply_corruption_preset,
    apply_gaussian_noise,
    apply_low_resolution,
    apply_motion_blur,
    apply_rotation_perspective,
    apply_salt_pepper_noise,
)
from .frequency_filters import (
    butterworth_filter,
    compute_fft_spectrum,
    compute_hf_blur_score,
    homomorphic_filter,
)
from .spatial_filters import (
    apply_clahe_lab,
    auto_gamma_correction,
    compute_psnr_ssim,
    denoise_bilateral,
    denoise_gaussian,
    denoise_median,
    render_rgb_histogram_image,
    smart_resize,
    unsharp_mask,
)

__all__ = [
    "AdaptiveDIPPipeline",
    "DIPOptions",
    "DIPResult",
    "ROICandidate",
    "apply_brightness_gamma",
    "apply_clahe_lab",
    "apply_corruption_preset",
    "apply_gaussian_noise",
    "apply_low_resolution",
    "apply_morphology_cleanup",
    "apply_motion_blur",
    "apply_rotation_perspective",
    "apply_salt_pepper_noise",
    "auto_gamma_correction",
    "butterworth_filter",
    "compute_fft_spectrum",
    "compute_hf_blur_score",
    "compute_psnr_ssim",
    "denoise_bilateral",
    "denoise_gaussian",
    "denoise_median",
    "extract_hsv_sign_masks",
    "homomorphic_filter",
    "propose_roi_contours",
    "render_rgb_histogram_image",
    "smart_resize",
    "unsharp_mask",
]
