"""Unified CPU Inference Engine (ONNXRuntime M4 + Classical M1 Baseline + Grad-CAM).

Powers both the FastAPI Single-Image Pipeline Inspector (Rubric 1.5) and
interactive Robustness Stress Testing (Rubric 2.5).
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch

from src.config import load_config, load_sign_metadata, resolve_project_path
from src.dip.adaptive_pipeline import AdaptiveDIPPipeline, DIPOptions, DIPResult
from src.models.calibration import load_calibration, softmax_with_temperature
from src.models.classical_hog_svm import ClassicalHOGSVMClassifier, render_hog_visualization
from src.models.cnn_architectures import bgr_to_numpy_nchw, build_model
from src.models.explainability import compute_gradcam_overlay, compute_onnx_perturbation_cam


def encode_bgr_to_base64(img_bgr: np.ndarray, quality: int = 88) -> str:
    """Encode BGR numpy image as a data-URI JPEG string for direct frontend display."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image to JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return softmax_with_temperature(logits, temperature=temperature)


def _format_arch_name(arch: str) -> str:
    if arch == "mobilenet_v3_small":
        return "MobileNetV3-Small"
    if arch == "signnet_se":
        return "SignNet-SE"
    return arch


class UnifiedTrafficSignPredictor:
    """Thread-safe CPU predictor hosting Proposed ONNX M4, Grad-CAM PyTorch M4, and M1 Baseline."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.cfg = load_config(config_path)
        self.classes_by_id, self.groups = load_sign_metadata()
        self.num_classes = len(self.classes_by_id)
        self.image_size = int(self.cfg["project"]["image_size"])
        self.m2_image_size = self.image_size
        self.backbone_arch = "signnet_se"
        self.backbone_display = "SignNet-SE"
        self.dip = AdaptiveDIPPipeline(self.cfg.get("dip", {}))

        models_dir = resolve_project_path(self.cfg["paths"]["models_dir"])
        self.onnx_path = models_dir / "proposed_m4.onnx"
        self.pt_path = models_dir / "proposed_m4.pt"
        self.calibration_path = models_dir / "calibration_m4.json"
        self.baseline_m1_path = models_dir / "baseline_m1_hog_svm.joblib"
        self.baseline_m2_path = models_dir / "baseline_m2_raw_cnn.pt"

        self.ort_session: ort.InferenceSession | None = None
        self.pt_model: torch.nn.Module | None = None
        self.m1_model: ClassicalHOGSVMClassifier | None = None
        self.m2_model: torch.nn.Module | None = None
        self.calibration: dict[str, Any] = {"method": "uncalibrated", "temperature": 1.0}
        self.temperature: float = 1.0
        self.reload_models()

    def reload_models(self) -> dict[str, bool]:
        """Load available model weights & auto-detect actual input resolution + calibration."""
        # Cap OpenMP thread count for small single-image CPU tensors to prevent
        # PyTorch <-> ONNXRuntime thread-pool thrashing on hybrid P/E-core CPUs.
        cpu_threads = min(4, max(1, (os.cpu_count() or 4) // 2))
        torch.set_num_threads(cpu_threads)

        self.calibration = load_calibration(self.calibration_path)
        self.temperature = float(self.calibration.get("temperature", 1.0))

        if self.onnx_path.exists():
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = cpu_threads
            sess_opts.inter_op_num_threads = 1
            self.ort_session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            onnx_shape = self.ort_session.get_inputs()[0].shape
            if isinstance(onnx_shape[-1], int) and onnx_shape[-1] > 0:
                self.image_size = int(onnx_shape[-1])
        if self.pt_path.exists():
            ckpt = torch.load(str(self.pt_path), map_location="cpu", weights_only=False)
            arch = str(ckpt.get("arch", "signnet_se"))
            self.backbone_arch = arch
            self.backbone_display = _format_arch_name(arch)
            if "image_size" in ckpt and self.ort_session is None:
                self.image_size = int(ckpt["image_size"])
            model = build_model(arch, num_classes=self.num_classes, pretrained=False)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.pt_model = model
        if self.baseline_m1_path.exists():
            self.m1_model = ClassicalHOGSVMClassifier.load(self.baseline_m1_path)
        if self.baseline_m2_path.exists():
            ckpt2 = torch.load(str(self.baseline_m2_path), map_location="cpu", weights_only=False)
            self.m2_image_size = int(ckpt2.get("image_size", self.image_size))
            model2 = build_model("raw_cnn", num_classes=self.num_classes, pretrained=False)
            model2.load_state_dict(ckpt2["state_dict"])
            model2.eval()
            for p in model2.parameters():
                p.requires_grad_(False)
            self.m2_model = model2
        return self.status()

    def status(self) -> dict[str, bool]:
        return {
            "proposed_m4_onnx_ready": self.ort_session is not None,
            "proposed_m4_gradcam_ready": self.pt_model is not None,
            "baseline_m1_hog_svm_ready": self.m1_model is not None,
            "baseline_m2_raw_cnn_ready": self.m2_model is not None,
        }

    def predict_proposed_probs(self, processed_bgr: np.ndarray) -> np.ndarray:
        """Run fast ONNXRuntime CPU inference with Temperature Scaling calibration."""
        if self.ort_session is not None:
            inp = bgr_to_numpy_nchw(processed_bgr, size=self.image_size)
            logits = self.ort_session.run(["logits"], {"input": inp})[0][0]
            return _softmax(logits, temperature=self.temperature)
        if self.pt_model is not None:
            from src.models.cnn_architectures import bgr_to_tensor

            with torch.no_grad():
                logits = self.pt_model(bgr_to_tensor(processed_bgr, size=self.image_size))[0].numpy()
            return _softmax(logits, temperature=self.temperature)
        raise RuntimeError("Proposed M4 model is not loaded. Run scripts/03_train_all_models.py first.")

    def _format_topk(self, probs: np.ndarray, k: int = 3) -> list[dict[str, Any]]:
        idxs = np.argsort(probs)[::-1][:k]
        out: list[dict[str, Any]] = []
        for idx in idxs:
            cid = int(idx)
            meta = self.classes_by_id[cid]
            grp = self.groups.get(meta.group, {})
            out.append(
                {
                    "class_id": cid,
                    "code": meta.code,
                    "slug": meta.slug,
                    "name_vi": meta.name_vi,
                    "name_en": meta.name_en,
                    "group": meta.group,
                    "group_name_vi": grp.get("name_vi", meta.group),
                    "group_color": grp.get("color_hex", "#2563EB"),
                    "description": meta.description,
                    "confidence": round(float(probs[cid]), 4),
                }
            )
        return out

    def analyze_image(
        self,
        img_bgr: np.ndarray,
        dip_options: DIPOptions | None = None,
        include_intermediates: bool = True,
        include_baselines: bool = True,
        precomputed_dip: DIPResult | None = None,
    ) -> dict[str, Any]:
        """Run full DIP + M4 ONNX + Grad-CAM + Baseline comparison pipeline."""
        opts = dip_options or DIPOptions(target_size=self.image_size)
        opts.target_size = self.image_size

        t_total = time.perf_counter()
        dip_res = (
            precomputed_dip
            if precomputed_dip is not None
            else self.dip.run(img_bgr, options=opts, return_intermediates=include_intermediates)
        )

        # Proposed M4 inference
        t_inf = time.perf_counter()
        m4_probs = self.predict_proposed_probs(dip_res.processed_bgr)
        m4_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
        m4_top3 = self._format_topk(m4_probs, k=3)
        top1_id = m4_top3[0]["class_id"]

        # Out-of-Distribution / Low-Confidence heuristic (margin + top-1 threshold)
        top1_conf = float(m4_top3[0]["confidence"])
        top2_conf = float(m4_top3[1]["confidence"]) if len(m4_top3) > 1 else 0.0
        conf_margin = round(top1_conf - top2_conf, 4)
        is_uncertain = (top1_conf < 0.30) or (conf_margin < 0.06)

        # Baseline comparisons (on raw input without Adaptive DIP for honest comparison)
        baselines: dict[str, Any] = {}
        if include_baselines:
            if self.m1_model is not None:
                tb = time.perf_counter()
                _, m1_probs = self.m1_model.predict_proba_single(img_bgr)
                b_ms = round((time.perf_counter() - tb) * 1000.0, 2)
                m1_top = self._format_topk(m1_probs, k=1)[0]
                baselines["m1_hog_svm"] = {
                    "model_name": "Baseline 1: HOG + HSV + SVM",
                    "prediction": m1_top,
                    "latency_ms": b_ms,
                }
            if self.m2_model is not None:
                from src.models.cnn_architectures import bgr_to_tensor

                tb = time.perf_counter()
                with torch.no_grad():
                    m2_logits = self.m2_model(bgr_to_tensor(img_bgr, size=self.m2_image_size))[0].numpy()
                m2_probs = _softmax(m2_logits, temperature=1.0)
                b_ms = round((time.perf_counter() - tb) * 1000.0, 2)
                m2_top = self._format_topk(m2_probs, k=1)[0]
                baselines["m2_raw_cnn"] = {
                    "model_name": "Baseline 2: Raw Custom CNN (No DIP)",
                    "prediction": m2_top,
                    "latency_ms": b_ms,
                }

        # Build step-by-step intermediate visualization cards (Rubric 1.5)
        steps_payload: list[dict[str, Any]] = []
        if include_intermediates:
            hog_vis = render_hog_visualization(dip_res.enhanced_full_bgr, size=128)
            if self.pt_model is not None:
                gradcam_vis, _ = compute_gradcam_overlay(
                    self.pt_model, dip_res.enhanced_full_bgr, target_class=top1_id, input_size=self.image_size
                )
            else:
                gradcam_vis = compute_onnx_perturbation_cam(
                    self.predict_proposed_probs, dip_res.enhanced_full_bgr, target_class=top1_id
                )

            step_specs = [
                (
                    "01_original",
                    "Bước 1: Ảnh đầu vào (Input)",
                    "Lecture 01-02 · Ảnh gốc chưa qua xử lý & biểu đồ phân bố cường độ RGB.",
                    dip_res.intermediates["01_original"],
                ),
                (
                    "02_enhanced",
                    "Bước 2: Khử nhiễu & Cân bằng sáng CLAHE (Kênh L)",
                    "Lecture 03 · Lọc Bilateral bảo toàn cạnh + Auto-Gamma + CLAHE trên kênh L (LAB) giữ nguyên sắc độ biển báo.",
                    dip_res.intermediates["02_enhanced_clahe_denoise"],
                ),
                (
                    "03_fft",
                    "Bước 3: Phổ tần số 2D-FFT (Magnitude Spectrum)",
                    f"Lecture 04 · Tỷ lệ năng lượng tần số cao HF={dip_res.diagnostics['hf_energy_ratio']:.3f} → {'Kích hoạt làm nét' if dip_res.diagnostics['sharpen_triggered'] else 'Ảnh đủ sắc nét'}.",
                    dip_res.intermediates["03_fft_spectrum"],
                ),
                (
                    "04_hsv_morph",
                    "Bước 4: Phân đoạn màu HSV & Hình thái học",
                    "Tách dải màu Đỏ (2 dải Hue), Vàng, Xanh dương + Opening/Closing loại bỏ nhiễu nền.",
                    dip_res.intermediates["04_hsv_morphology_mask"],
                ),
                (
                    "05_hog",
                    "Bước 5: Đặc trưng biên hướng (HOG Descriptor)",
                    "Biểu diễn hướng gradient cạnh (hình tròn, tam giác, mũi tên, chữ số) cho nhánh Baseline cổ điển.",
                    hog_vis,
                ),
                (
                    "06_gradcam",
                    "Bước 6: Bản đồ chú ý Grad-CAM (Proposed M4)",
                    f"Vùng đặc trưng trên biển báo mà mạng {self.backbone_display} tập trung mạnh nhất để đưa ra quyết định.",
                    gradcam_vis,
                ),
            ]

            for sid, title, desc, img in step_specs:
                steps_payload.append(
                    {
                        "id": sid,
                        "title": title,
                        "description": desc,
                        "image_base64": encode_bgr_to_base64(img),
                    }
                )

            histograms = {
                "before_base64": encode_bgr_to_base64(dip_res.intermediates["01_histogram_before"]),
                "after_base64": encode_bgr_to_base64(dip_res.intermediates["02_histogram_after"]),
                "roi_overlay_base64": encode_bgr_to_base64(dip_res.intermediates["05_roi_proposal"]),
            }
        else:
            histograms = {}

        timings = dict(dip_res.timings_ms)
        timings["m4_onnx_inference_ms"] = m4_ms
        timings["m4_pipeline_ms"] = round(float(timings.get("total_dip_ms", 0.0)) + m4_ms, 2)
        timings["end_to_end_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)

        diagnostics = dict(dip_res.diagnostics)
        diagnostics["confidence_margin"] = conf_margin
        diagnostics["is_uncertain"] = is_uncertain
        diagnostics["calibration_temperature"] = self.temperature

        return {
            "prediction": m4_top3[0],
            "top3": m4_top3,
            "baselines": baselines,
            "diagnostics": diagnostics,
            "timings_ms": timings,
            "roi_boxes": dip_res.roi_boxes,
            "dip_options": opts.to_dict(),
            "intermediate_steps": steps_payload,
            "histograms": histograms,
            "model_backbone": self.backbone_display,
            "calibration": self.calibration,
        }
