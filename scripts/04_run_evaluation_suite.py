"""Step 04: Complete Scientific Evaluation, Ablation Study, 5 Stress Tests & 300-DPI Charts.

Fulfills Rubric 2.2, 2.3, 2.4, 2.5, and 3.3 automatically in one reproducible pass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, load_sign_metadata, resolve_project_path
from src.dip.adaptive_pipeline import AdaptiveDIPPipeline, DIPOptions
from src.dip.corruptions import apply_corruption_preset
from src.evaluation.metrics import benchmark_latency_fps, compute_classification_metrics
from src.evaluation.report_charts import (
    plot_ablation_study,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_qualitative_gradcam_grid,
    plot_robustness_curves,
)
from src.models.calibration import compute_ece, load_calibration, softmax_with_temperature
from src.models.classical_hog_svm import ClassicalHOGSVMClassifier
from src.models.cnn_architectures import bgr_to_numpy_nchw, bgr_to_tensor, build_model
from src.models.explainability import compute_gradcam_overlay


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return softmax_with_temperature(logits, temperature=temperature)


def _arch_display_name(arch: str) -> str:
    if arch == "mobilenet_v3_small":
        return "MobileNetV3-Small"
    if arch == "signnet_se":
        return "SignNet-SE"
    return arch


def _arch_short_tag(arch: str) -> str:
    if arch == "mobilenet_v3_small":
        return "MV3"
    if arch == "signnet_se":
        return "SE"
    return arch


def _load_manifest_images(root_dir: Path, split: str | None = None) -> tuple[list[np.ndarray], list[int], set[str]]:
    manifest_path = root_dir / "manifest.csv"
    if not manifest_path.exists():
        return [], [], set()
    df = pd.read_csv(manifest_path)
    if split is not None:
        df = df[df["split"] == split]
    imgs, labels, sources = [], [], set()
    for _, row in df.iterrows():
        im = cv2.imread(str(root_dir / row["filepath"]))
        if im is not None:
            imgs.append(im)
            labels.append(int(row["class_id"]))
            if "source_image_id" in row:
                sources.add(str(row["source_image_id"]))
    return imgs, labels, sources


def _export_real_demo_samples(
    test_imgs: list[np.ndarray],
    test_y: list[int],
    preds: np.ndarray,
    probs: np.ndarray,
    classes_by_id: dict[int, Any],
    samples_dir: Path,
) -> None:
    """Export 6 crisp, real test-set sign images into data/samples/ for 1-Click Web Demo."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    preferred_codes = ["P.102", "P.123a", "P.127-50", "W.224", "P.130", "R.303", "P.124a", "W.207", "I.434a"]
    code_to_id = {m.code: cid for cid, m in classes_by_id.items()}

    # Collect high-resolution, correctly classified candidates per class
    best_per_class: dict[int, tuple[float, np.ndarray]] = {}
    for im, gt, pr, prob_vec in zip(test_imgs, test_y, preds, probs):
        if int(pr) != int(gt):
            continue
        min_dim = min(im.shape[:2])
        if min_dim < 44:
            continue
        score = float(prob_vec[gt]) * min(min_dim, 160)
        if gt not in best_per_class or score > best_per_class[gt][0]:
            best_per_class[gt] = (score, im)

    chosen_ids: list[int] = []
    for code in preferred_codes:
        cid = code_to_id.get(code)
        if cid is not None and cid in best_per_class and cid not in chosen_ids:
            chosen_ids.append(cid)
        if len(chosen_ids) >= 6:
            break
    for cid in sorted(best_per_class.keys(), key=lambda c: best_per_class[c][0], reverse=True):
        if len(chosen_ids) >= 6:
            break
        if cid not in chosen_ids:
            chosen_ids.append(cid)

    if len(chosen_ids) < 4:
        return

    catalog: list[dict[str, str]] = []
    for idx, cid in enumerate(chosen_ids, start=1):
        meta = classes_by_id[cid]
        _, im = best_per_class[cid]
        fname = f"sample_{idx:02d}_{meta.slug}.jpg"
        cv2.imwrite(str(samples_dir / fname), im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        catalog.append(
            {
                "filename": fname,
                "label": f"{meta.name_vi} ({meta.code}) — Ảnh thật VNTS",
                "expected_code": meta.code,
                "condition": "real_world",
            }
        )

    # Preserve multi-ROI street demo scene if present
    if (samples_dir / "sample_07_street_multi_roi.jpg").exists():
        catalog.append(
            {
                "filename": "sample_07_street_multi_roi.jpg",
                "label": "Cảnh đường phố nhiều biển báo (Test ROI Proposal)",
                "expected_code": "Multi-ROI",
                "condition": "multi_roi",
            }
        )

    (samples_dir / "samples_catalog.json").write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Exported {len(chosen_ids)} real test demo samples -> {samples_dir}")


def _eval_predictor(
    predict_single_probs: Callable[[np.ndarray], np.ndarray],
    images: list[np.ndarray],
    labels: list[int],
    num_classes: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    probs_list = [predict_single_probs(im) for im in images]
    probs = np.vstack(probs_list)
    preds = np.argmax(probs, axis=1)
    metrics = compute_classification_metrics(labels, preds, probs=probs, num_classes=num_classes)
    return metrics, preds, probs


def main() -> None:
    cfg = load_config()
    classes_by_id, _ = load_sign_metadata()
    num_classes = len(classes_by_id)
    image_size = int(cfg["project"]["image_size"])

    processed_dir = resolve_project_path(cfg["paths"]["processed_data_dir"])
    real_world_dir = resolve_project_path(cfg["paths"]["real_world_dir"])
    samples_dir = resolve_project_path(cfg["paths"]["samples_dir"])
    models_dir = resolve_project_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics_dir"])
    figures_dir = resolve_project_path(cfg["paths"]["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    test_imgs, test_y, test_sources = _load_manifest_images(processed_dir, split="test")
    rw_imgs, rw_y, rw_sources = _load_manifest_images(real_world_dir, split=None)
    has_independent_rw = bool(rw_imgs) and (len(test_sources & rw_sources) == 0)
    print(
        f"[04_run_evaluation_suite] Test={len(test_y)} | Real-World={len(rw_y)} "
        f"(independent_cross_domain={has_independent_rw})"
    )

    # Load all 4 trained models & detect actual trained image_size + architecture + calibration
    m1 = ClassicalHOGSVMClassifier.load(models_dir / "baseline_m1_hog_svm.joblib")

    ckpt2 = torch.load(str(models_dir / "baseline_m2_raw_cnn.pt"), map_location="cpu", weights_only=False)
    m2 = build_model(ckpt2["arch"], num_classes=num_classes).eval()
    m2.load_state_dict(ckpt2["state_dict"])

    ckpt3 = torch.load(str(models_dir / "baseline_m3_raw_signnet.pt"), map_location="cpu", weights_only=False)
    m3 = build_model(ckpt3["arch"], num_classes=num_classes).eval()
    m3.load_state_dict(ckpt3["state_dict"])

    ckpt4 = torch.load(str(models_dir / "proposed_m4.pt"), map_location="cpu", weights_only=False)
    m4_arch = str(ckpt4["arch"])
    m4_pt = build_model(m4_arch, num_classes=num_classes).eval()
    m4_pt.load_state_dict(ckpt4["state_dict"])
    m4_ort = ort.InferenceSession(str(models_dir / "proposed_m4.onnx"), providers=["CPUExecutionProvider"])

    # Match evaluation image_size strictly to what checkpoints/ONNX were exported with
    onnx_shape = m4_ort.get_inputs()[0].shape
    if isinstance(onnx_shape[-1], int) and onnx_shape[-1] > 0:
        image_size = int(onnx_shape[-1])
    elif "image_size" in ckpt4:
        image_size = int(ckpt4["image_size"])
    print(f"[04_run_evaluation_suite] Backbone={m4_arch} | InputSize={image_size}x{image_size} | Classes={num_classes}")

    cal_m4 = load_calibration(models_dir / "calibration_m4.json")
    m4_temp = float(cal_m4.get("temperature", 1.0))

    dip = AdaptiveDIPPipeline(cfg.get("dip", {}))
    dip_full_opts = DIPOptions(target_size=image_size)

    def predict_m1(im: np.ndarray) -> np.ndarray:
        _, probs = m1.predict_proba_single(im)
        return probs

    def predict_m2(im: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = m2(bgr_to_tensor(im, size=image_size))[0].numpy()
        return _softmax(logits, temperature=1.0)

    def predict_m3(im: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = m3(bgr_to_tensor(im, size=image_size))[0].numpy()
        return _softmax(logits, temperature=1.0)

    def predict_m4_with_opts(im: np.ndarray, opts: DIPOptions) -> np.ndarray:
        proc = dip.run(im, options=opts, return_intermediates=False).processed_bgr
        logits = m4_ort.run(["logits"], {"input": bgr_to_numpy_nchw(proc, size=image_size)})[0][0]
        return _softmax(logits, temperature=m4_temp)

    def predict_m4(im: np.ndarray) -> np.ndarray:
        return predict_m4_with_opts(im, dip_full_opts)

    arch_disp = _arch_display_name(m4_arch)
    arch_tag = _arch_short_tag(m4_arch)
    models_map = {
        "m1_hog_svm": ("M1: HOG+SVM\n(Classical)", predict_m1),
        "m2_raw_cnn": ("M2: Raw CNN\n(No DIP)", predict_m2),
        "m3_raw_signnet": (f"M3: {arch_disp}\n(No DIP/Aug)", predict_m3),
        "m4_proposed": (f"M4: Proposed\n(DIP+{arch_tag}+ONNX)", predict_m4),
    }

    # 1. Clean Test + Independent Real-World (if available) + Calibration ECE + CPU Latency
    model_summary: dict[str, Any] = {}
    m4_test_preds: np.ndarray | None = None
    m4_test_probs: np.ndarray | None = None

    for key, (label, fn) in models_map.items():
        print(f"Evaluating {key} on Clean Test...")
        test_m, preds, probs = _eval_predictor(fn, test_imgs, test_y, num_classes)
        test_m["ece_pct"] = compute_ece(probs, np.asarray(test_y))
        if has_independent_rw:
            rw_m, _, _ = _eval_predictor(fn, rw_imgs, rw_y, num_classes)
        else:
            rw_m = test_m
        lat = benchmark_latency_fps(fn, test_imgs, warmup=4, max_runs=60)
        model_summary[key] = {
            "label": label,
            "test": test_m,
            "real_world": rw_m,
            "latency": lat,
        }
        if key == "m4_proposed":
            m4_test_preds, m4_test_probs = preds, probs

    # 2. Robustness Stress Test (5 scenarios x 2 severities)
    print("Running 5-scenario Robustness Stress Test...")
    stress_scenarios = ["low_light", "gaussian_noise", "salt_pepper", "motion_blur", "low_resolution"]
    corrupted_cache: dict[str, list[np.ndarray]] = {}
    for sc in stress_scenarios:
        for sev in (1, 2):
            corrupted_cache[f"{sc}_s{sev}"] = [
                apply_corruption_preset(im, sc, severity=float(sev), seed=500 + idx)
                for idx, im in enumerate(test_imgs)
            ]

    stress_results: dict[str, dict[str, float]] = {}
    for key, (_, fn) in models_map.items():
        sc_scores: dict[str, float] = {"clean": model_summary[key]["test"]["macro_f1"]}
        all_stress_vals: list[float] = []
        for sc_key, c_imgs in corrupted_cache.items():
            m_sc, _, _ = _eval_predictor(fn, c_imgs, test_y, num_classes)
            sc_scores[sc_key] = m_sc["macro_f1"]
            all_stress_vals.append(m_sc["macro_f1"])
        stress_results[key] = sc_scores
        model_summary[key]["stress_avg_f1"] = round(float(np.mean(all_stress_vals)), 2)

    # 3. Ablation Study (Rubric 2.5) — evaluated across the ENTIRE test set (all classes covered)
    print("Running Full-Test Ablation Study...")
    harsh_keys = ["low_light_s2", "gaussian_noise_s2", "motion_blur_s2"]

    def _mean_harsh_f1(fn: Callable[[np.ndarray], np.ndarray]) -> float:
        vals = []
        for hk in harsh_keys:
            m_hk, _, _ = _eval_predictor(fn, corrupted_cache[hk], test_y, num_classes)
            vals.append(m_hk["macro_f1"])
        return round(float(np.mean(vals)), 2)

    ablation_rows: list[dict[str, Any]] = [
        {
            "variant": f"Full Proposed (M4: Adaptive DIP + SafeAug + {arch_disp})",
            "clean_macro_f1": model_summary["m4_proposed"]["test"]["macro_f1"],
            "clean_accuracy": model_summary["m4_proposed"]["test"]["accuracy"],
            "stress_macro_f1": round(float(np.mean([stress_results["m4_proposed"][hk] for hk in harsh_keys])), 2),
        }
    ]

    dip_ablation_specs = [
        (
            "(-) Bỏ CLAHE kênh L & Auto-Gamma",
            lambda im: predict_m4_with_opts(
                im, DIPOptions(enable_auto_gamma=False, enable_clahe_lab=False, target_size=image_size)
            ),
        ),
        (
            "(-) Bỏ Khử nhiễu Bilateral/Median & FFT Sharpen",
            lambda im: predict_m4_with_opts(
                im, DIPOptions(enable_denoise=False, enable_adaptive_sharpen=False, target_size=image_size)
            ),
        ),
        (
            "(-) Bỏ toàn bộ Adaptive DIP ở suy luận",
            lambda im: predict_m4_with_opts(
                im,
                DIPOptions(
                    enable_auto_gamma=False,
                    enable_clahe_lab=False,
                    enable_denoise=False,
                    enable_adaptive_sharpen=False,
                    target_size=image_size,
                ),
            ),
        ),
    ]
    for var_name, fn in dip_ablation_specs:
        c_m, _, _ = _eval_predictor(fn, test_imgs, test_y, num_classes)
        ablation_rows.append(
            {
                "variant": var_name,
                "clean_macro_f1": c_m["macro_f1"],
                "clean_accuracy": c_m["accuracy"],
                "stress_macro_f1": _mean_harsh_f1(fn),
            }
        )

    ablation_rows.extend(
        [
            {
                "variant": f"(-) Bỏ DIP + SafeAug + ClassWeight (M3 Raw {arch_disp})",
                "clean_macro_f1": model_summary["m3_raw_signnet"]["test"]["macro_f1"],
                "clean_accuracy": model_summary["m3_raw_signnet"]["test"]["accuracy"],
                "stress_macro_f1": round(float(np.mean([stress_results["m3_raw_signnet"][hk] for hk in harsh_keys])), 2),
            },
            {
                "variant": "(-) Mạng CNN cơ bản không Attention (M2 Raw CNN)",
                "clean_macro_f1": model_summary["m2_raw_cnn"]["test"]["macro_f1"],
                "clean_accuracy": model_summary["m2_raw_cnn"]["test"]["accuracy"],
                "stress_macro_f1": round(float(np.mean([stress_results["m2_raw_cnn"][hk] for hk in harsh_keys])), 2),
            },
        ]
    )

    # 4. Generate Qualitative Grad-CAM Grid (Correct vs Hard/Error cases)
    print("Generating Qualitative Grad-CAM analysis...")
    qual_base_imgs = rw_imgs if has_independent_rw else test_imgs
    qual_base_y = rw_y if has_independent_rw else test_y
    qual_imgs = qual_base_imgs + corrupted_cache["low_light_s2"][:40] + corrupted_cache["motion_blur_s2"][:40]
    qual_y = qual_base_y + test_y[:40] + test_y[:40]
    correct_cases, error_cases = [], []
    seen_correct_cls: set[int] = set()
    for im, gt in zip(qual_imgs, qual_y):
        proc = dip.run(im, options=dip_full_opts, return_intermediates=False).enhanced_full_bgr
        probs = predict_m4(im)
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
        if pred == gt and len(correct_cases) < 4 and conf > 0.80 and gt not in seen_correct_cls:
            seen_correct_cls.add(gt)
            cam_vis, _ = compute_gradcam_overlay(m4_pt, proc, target_class=pred, input_size=image_size)
            correct_cases.append(
                {
                    "img_bgr": cv2.resize(im, (96, 96)),
                    "gradcam_bgr": cv2.resize(cam_vis, (96, 96)),
                    "gt_code": classes_by_id[gt].code,
                    "pred_code": classes_by_id[pred].code,
                    "conf": conf,
                }
            )
        elif pred != gt and len(error_cases) < 4:
            cam_vis, _ = compute_gradcam_overlay(m4_pt, proc, target_class=pred, input_size=image_size)
            error_cases.append(
                {
                    "img_bgr": cv2.resize(im, (96, 96)),
                    "gradcam_bgr": cv2.resize(cam_vis, (96, 96)),
                    "gt_code": classes_by_id[gt].code,
                    "pred_code": classes_by_id[pred].code,
                    "conf": conf,
                }
            )
        if len(correct_cases) >= 4 and len(error_cases) >= 4:
            break

    # If M4 had fewer than 4 errors, include lowest-confidence hard cases for educational inspection
    if len(error_cases) < 4:
        scored_hard = []
        for im, gt in zip(qual_imgs, qual_y):
            probs = predict_m4(im)
            pred = int(np.argmax(probs))
            scored_hard.append((float(probs[pred]), im, gt, pred))
        scored_hard.sort(key=lambda x: x[0])
        for conf, im, gt, pred in scored_hard:
            if len(error_cases) >= 4:
                break
            proc = dip.run(im, options=dip_full_opts, return_intermediates=False).enhanced_full_bgr
            cam_vis, _ = compute_gradcam_overlay(m4_pt, proc, target_class=pred, input_size=image_size)
            error_cases.append(
                {
                    "img_bgr": cv2.resize(im, (96, 96)),
                    "gradcam_bgr": cv2.resize(cam_vis, (96, 96)),
                    "gt_code": classes_by_id[gt].code,
                    "pred_code": classes_by_id[pred].code,
                    "conf": conf,
                }
            )

    # 5. Export ALL 300-DPI Academic Report Figures
    plot_model_comparison(
        model_summary,
        figures_dir / "fig03_model_comparison.png",
        has_independent_real_world=has_independent_rw,
    )
    plot_confusion_matrix(
        model_summary["m4_proposed"]["test"]["confusion_matrix"],
        classes_by_id,
        f"Ma trận nhầm lẫn chuẩn hóa (%) — Proposed Model M4 (Adaptive DIP + {arch_disp})",
        figures_dir / "fig04_confusion_matrix_proposed.png",
    )
    plot_robustness_curves(
        stress_results,
        {k: v[0].replace("\n", " ") for k, v in models_map.items()},
        figures_dir / "fig05_robustness_stress_test.png",
    )
    plot_ablation_study(ablation_rows, figures_dir / "fig06_ablation_study.png")
    plot_qualitative_gradcam_grid(correct_cases, error_cases, figures_dir / "fig07_qualitative_gradcam.png")

    # Export curated real-world demo samples from test split when running on Kaggle YOLO data
    eda_path = processed_dir / "eda_summary.json"
    if eda_path.exists() and m4_test_preds is not None and m4_test_probs is not None:
        eda_info = json.loads(eda_path.read_text(encoding="utf-8"))
        if eda_info.get("source_mode") == "kaggle_yolo":
            _export_real_demo_samples(
                test_imgs, test_y, m4_test_preds, m4_test_probs, classes_by_id, samples_dir
            )

    # Save master JSON summary for Frontend Dashboard & Report tables
    full_report = {
        "backbone": m4_arch,
        "backbone_display": arch_disp,
        "image_size": image_size,
        "num_classes": num_classes,
        "has_independent_real_world": has_independent_rw,
        "calibration_m4": cal_m4,
        "models": {
            k: {
                "label": v["label"].replace("\n", " "),
                "test_accuracy": v["test"]["accuracy"],
                "test_macro_precision": v["test"]["macro_precision"],
                "test_macro_recall": v["test"]["macro_recall"],
                "test_macro_f1": v["test"]["macro_f1"],
                "test_weighted_f1": v["test"]["weighted_f1"],
                "test_top3_accuracy": v["test"]["top3_accuracy"],
                "test_ece_pct": v["test"].get("ece_pct", 0.0),
                "real_world_accuracy": v["real_world"]["accuracy"],
                "real_world_macro_f1": v["real_world"]["macro_f1"],
                "stress_avg_f1": v["stress_avg_f1"],
                "latency_ms": v["latency"]["mean_ms"],
                "fps_cpu": v["latency"]["fps"],
            }
            for k, v in model_summary.items()
        },
        "stress_curves": stress_results,
        "ablation": ablation_rows,
        "figures": [
            "fig01_dataset_class_distribution.png",
            "fig02_dip_preprocessing_before_after.png",
            "fig03_model_comparison.png",
            "fig04_confusion_matrix_proposed.png",
            "fig05_robustness_stress_test.png",
            "fig06_ablation_study.png",
            "fig07_qualitative_gradcam.png",
        ],
    }

    summary_path = metrics_dir / "evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(full_report["models"], indent=2, ensure_ascii=False))
    print("\n=== ABLATION STUDY ===")
    print(json.dumps(ablation_rows, indent=2, ensure_ascii=False))
    print(f"\nSaved metrics -> {summary_path} and 7 figures -> {figures_dir}")


if __name__ == "__main__":
    main()
