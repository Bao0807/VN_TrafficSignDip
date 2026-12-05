"""Step 02: Quantitative PSNR/SSIM Benchmark of Spatial & Frequency Filters (Rubric 1.2 & 2.2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_project_path
from src.dip.adaptive_pipeline import AdaptiveDIPPipeline, DIPOptions
from src.dip.corruptions import (
    apply_brightness_gamma,
    apply_gaussian_noise,
    apply_motion_blur,
    apply_salt_pepper_noise,
)
from src.dip.frequency_filters import homomorphic_filter
from src.dip.spatial_filters import (
    apply_clahe_lab,
    compute_psnr_ssim,
    denoise_bilateral,
    denoise_gaussian,
    denoise_median,
)
from src.evaluation.report_charts import plot_dip_before_after_grid
from src.models.classical_hog_svm import render_hog_visualization


def main() -> None:
    cfg = load_config()
    processed_dir = resolve_project_path(cfg["paths"]["processed_data_dir"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics_dir"])
    figures_dir = resolve_project_path(cfg["paths"]["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_dir / "manifest.csv")
    test_df = df[df["split"] == "test"].head(60)
    clean_imgs = [cv2.imread(str(processed_dir / p)) for p in test_df["filepath"]]
    clean_imgs = [im for im in clean_imgs if im is not None]

    # 1. Benchmark denoising filters on Gaussian & Salt-and-Pepper noise
    filters = {
        "No Filter (Degraded)": lambda x: x,
        "Gaussian Filter (3x3)": lambda x: denoise_gaussian(x, 3),
        "Median Filter (3x3)": lambda x: denoise_median(x, 3),
        "Bilateral Filter (d=5)": lambda x: denoise_bilateral(x, 5, 45, 45),
        "Bilateral + LAB-CLAHE": lambda x: apply_clahe_lab(denoise_bilateral(x, 5, 45, 45)),
        "Homomorphic (Freq Domain)": lambda x: homomorphic_filter(x),
    }

    noise_scenarios = {
        "gaussian_sigma20": lambda x, i: apply_gaussian_noise(x, sigma=20.0, seed=100 + i),
        "salt_pepper_4pct": lambda x, i: apply_salt_pepper_noise(x, amount=0.04, seed=200 + i),
    }

    benchmark_table: dict[str, list[dict[str, float | str]]] = {}
    for sc_name, corrupt_fn in noise_scenarios.items():
        rows = []
        for f_name, f_fn in filters.items():
            psnrs, ssims, contrasts = [], [], []
            for idx, clean in enumerate(clean_imgs):
                degraded = corrupt_fn(clean, idx)
                restored = f_fn(degraded)
                m = compute_psnr_ssim(clean, restored)
                psnrs.append(m["psnr_db"])
                ssims.append(m["ssim"])
                contrasts.append(m["rms_contrast"])
            rows.append(
                {
                    "method": f_name,
                    "mean_psnr_db": round(float(np.mean(psnrs)), 2),
                    "mean_ssim": round(float(np.mean(ssims)), 4),
                    "mean_contrast": round(float(np.mean(contrasts)), 2),
                }
            )
        benchmark_table[sc_name] = rows

    out_json = metrics_dir / "dip_filter_benchmark.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(benchmark_table, f, indent=2, ensure_ascii=False)

    # 2. Generate Fig 2: Visual Before/After DIP Stages across 4 crisp, high-res real samples
    dip = AdaptiveDIPPipeline(cfg.get("dip", {}))
    opts = DIPOptions(target_size=int(cfg["project"]["image_size"]))
    # Prefer crisp (>= 64px) test crops from distinct classes so intermediate panels are clear
    test_all = df[df["split"] == "test"].copy()
    if "orig_w" in test_all.columns and "orig_h" in test_all.columns:
        test_all["min_dim"] = np.minimum(test_all["orig_w"], test_all["orig_h"])
        test_all = test_all.sort_values(by="min_dim", ascending=False)

    diverse_paths: list[np.ndarray] = []
    used_classes: set[int] = set()
    for _, row in test_all.iterrows():
        cid = int(row["class_id"])
        if cid in used_classes:
            continue
        im = cv2.imread(str(processed_dir / row["filepath"]))
        if im is not None and min(im.shape[:2]) >= 48:
            diverse_paths.append(im)
            used_classes.add(cid)
        if len(diverse_paths) >= 4:
            break
    base_samples = diverse_paths if len(diverse_paths) == 4 else clean_imgs[:4]
    visual_cases = [
        ("Ảnh bình thường", base_samples[0]),
        ("Thiếu sáng (γ=2.3)", apply_brightness_gamma(base_samples[1], gamma=2.3)),
        ("Nhiễu Gaussian (σ=24)", apply_gaussian_noise(base_samples[2], sigma=24.0, seed=7)),
        ("Mờ chuyển động (k=9)", apply_motion_blur(base_samples[3], kernel_size=9, angle_deg=15.0)),
    ]

    grid_rows = []
    for title, im in visual_cases:
        res = dip.run(im, options=opts, return_intermediates=True)
        stages = dict(res.intermediates)
        stages["06_hog_vis"] = render_hog_visualization(res.enhanced_full_bgr, size=128)
        grid_rows.append((title, stages))

    fig2_path = figures_dir / "fig02_dip_preprocessing_before_after.png"
    plot_dip_before_after_grid(grid_rows, fig2_path)

    print("[02_benchmark_dip_filters] Completed PSNR/SSIM benchmark:")
    print(json.dumps(benchmark_table, indent=2, ensure_ascii=False))
    print(f"Saved figure -> {fig2_path}")


if __name__ == "__main__":
    main()
