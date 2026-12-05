"""FastAPI REST & WebSocket Server for Vietnamese Traffic Sign DIP System.

Run locally with:
    uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import AnalyzeImageResponse, HealthResponse, StressTestResponse
from src.config import PROJECT_ROOT, load_config, resolve_project_path
from src.dip.adaptive_pipeline import DIPOptions
from src.dip.corruptions import apply_corruption_preset
from src.dip.spatial_filters import compute_psnr_ssim
from src.inference.dashcam_engine import DashcamEngine
from src.inference.predictor import UnifiedTrafficSignPredictor, encode_bgr_to_base64

app = FastAPI(
    title="VNTS-DIP — Vietnamese Traffic Sign Recognition & Dashcam API",
    description=(
        "Hệ thống nhận dạng biển báo giao thông Việt Nam (QCVN 41:2019/BGTVT) "
        "kết hợp Xử lý ảnh số (Spatial/FFT/HSV/Morphology) và Học sâu ONNX."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cfg = load_config()
SAMPLES_DIR = resolve_project_path(cfg["paths"]["samples_dir"])
FIGURES_DIR = resolve_project_path(cfg["paths"]["figures_dir"])
METRICS_DIR = resolve_project_path(cfg["paths"]["metrics_dir"])
PROCESSED_DIR = resolve_project_path(cfg["paths"]["processed_data_dir"])
FRONTEND_DIR = PROJECT_ROOT / "frontend"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

predictor = UnifiedTrafficSignPredictor()
dashcam_engine = DashcamEngine(predictor)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Không thể giải mã tệp ảnh. Hãy tải lên ảnh JPG/PNG/WEBP hợp lệ.")
    return img


async def _load_input_image(file: UploadFile | None, sample_filename: str | None) -> np.ndarray:
    if file is not None:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Tệp ảnh rỗng.")
        return _decode_image_bytes(data)

    if sample_filename:
        safe_name = Path(sample_filename).name
        target = SAMPLES_DIR / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu: {safe_name}")
        img = cv2.imread(str(target))
        if img is None:
            raise HTTPException(status_code=500, detail="Lỗi đọc ảnh mẫu từ đĩa.")
        return img

    raise HTTPException(status_code=400, detail="Vui lòng cung cấp `file` hoặc `sample_filename`.")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        standard="QCVN 41:2019/BGTVT",
        num_classes=predictor.num_classes,
        model_backbone=predictor.backbone_display,
        input_size=predictor.image_size,
        models=predictor.status(),
    )


@app.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    samples_catalog_path = SAMPLES_DIR / "samples_catalog.json"
    samples = []
    if samples_catalog_path.exists():
        samples = json.loads(samples_catalog_path.read_text(encoding="utf-8"))
    demo_video_url = None
    if (SAMPLES_DIR / "dashcam_vn_demo.webm").exists():
        demo_video_url = "/samples/dashcam_vn_demo.webm"
    elif (SAMPLES_DIR / "dashcam_vn_demo.mp4").exists():
        demo_video_url = "/samples/dashcam_vn_demo.mp4"
    return {
        "standard": "QCVN 41:2019/BGTVT",
        "model_backbone": predictor.backbone_display,
        "input_size": predictor.image_size,
        "calibration": predictor.calibration,
        "groups": predictor.groups,
        "classes": [m.to_dict() for m in predictor.classes_by_id.values()],
        "samples": samples,
        "demo_video_url": demo_video_url,
    }


@app.get("/api/experiments")
def get_experiments_summary() -> dict[str, Any]:
    """Return persisted quantitative evaluation, DIP PSNR/SSIM benchmark, and EDA JSON."""
    payload: dict[str, Any] = {"available": False}
    eval_path = METRICS_DIR / "evaluation_summary.json"
    dip_path = METRICS_DIR / "dip_filter_benchmark.json"
    eda_path = PROCESSED_DIR / "eda_summary.json"

    if eval_path.exists():
        payload["evaluation"] = json.loads(eval_path.read_text(encoding="utf-8"))
        payload["available"] = True
    if dip_path.exists():
        payload["dip_benchmark"] = json.loads(dip_path.read_text(encoding="utf-8"))
    if eda_path.exists():
        payload["eda"] = json.loads(eda_path.read_text(encoding="utf-8"))
    return payload


@app.post("/api/analyze-image", response_model=AnalyzeImageResponse)
async def analyze_image(
    file: UploadFile | None = File(default=None),
    sample_filename: str | None = Form(default=None),
    enable_auto_gamma: bool = Form(default=True),
    enable_clahe_lab: bool = Form(default=True),
    enable_denoise: bool = Form(default=True),
    denoise_method: str = Form(default="bilateral"),
    enable_homomorphic: bool = Form(default=False),
    enable_adaptive_sharpen: bool = Form(default=True),
    force_sharpen: bool = Form(default=False),
    enable_roi_crop: bool = Form(default=False),
) -> dict[str, Any]:
    """Run full DIP Pipeline + M4 ONNX + Grad-CAM + Baseline comparison on one image."""
    img_bgr = await _load_input_image(file, sample_filename)
    opts = DIPOptions(
        enable_auto_gamma=enable_auto_gamma,
        enable_clahe_lab=enable_clahe_lab,
        enable_denoise=enable_denoise,
        denoise_method=denoise_method if denoise_method in ("bilateral", "median") else "bilateral",
        enable_homomorphic=enable_homomorphic,
        enable_adaptive_sharpen=enable_adaptive_sharpen,
        force_sharpen=force_sharpen,
        enable_roi_crop=enable_roi_crop,
        target_size=predictor.image_size,
    )
    return await run_in_threadpool(
        predictor.analyze_image,
        img_bgr,
        dip_options=opts,
        include_intermediates=True,
        include_baselines=True,
    )


@app.post("/api/stress-test", response_model=StressTestResponse)
async def run_stress_test(
    file: UploadFile | None = File(default=None),
    sample_filename: str | None = Form(default=None),
    corruption: str = Form(default="low_light"),
    severity: float = Form(default=1.5),
) -> dict[str, Any]:
    """Apply live degradation and compare Proposed Adaptive DIP vs Raw Baselines (single DIP pass)."""
    img_bgr = await _load_input_image(file, sample_filename)

    def _compute_stress() -> dict[str, Any]:
        degraded = apply_corruption_preset(img_bgr, corruption_name=corruption, severity=severity, seed=42)
        opts = DIPOptions(
            enable_auto_gamma=True,
            enable_clahe_lab=True,
            enable_denoise=True,
            denoise_method="median" if corruption == "salt_pepper" else "bilateral",
            enable_homomorphic=(corruption in ("low_light", "glare") and severity >= 1.5),
            enable_adaptive_sharpen=True,
            target_size=predictor.image_size,
        )
        dip_res = predictor.dip.run(degraded, options=opts, return_intermediates=False)
        analysis = predictor.analyze_image(
            degraded,
            dip_options=opts,
            include_intermediates=False,
            include_baselines=True,
            precomputed_dip=dip_res,
        )

        psnr_deg = compute_psnr_ssim(img_bgr, degraded)
        psnr_res = compute_psnr_ssim(img_bgr, dip_res.enhanced_full_bgr)

        return {
            "corruption": corruption,
            "severity": severity,
            "degraded_image_base64": encode_bgr_to_base64(degraded),
            "restored_image_base64": encode_bgr_to_base64(dip_res.enhanced_full_bgr),
            "psnr_degraded_vs_orig": psnr_deg,
            "psnr_restored_vs_orig": psnr_res,
            "proposed_result": {
                "prediction": analysis["prediction"],
                "latency_ms": analysis["timings_ms"]["m4_pipeline_ms"],
                "model_backbone": analysis["model_backbone"],
            },
            "baseline_raw_cnn_result": analysis["baselines"].get("m2_raw_cnn"),
            "baseline_hog_svm_result": analysis["baselines"].get("m1_hog_svm"),
            "diagnostics": analysis["diagnostics"],
        }

    try:
        return await run_in_threadpool(_compute_stress)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dashcam/frame")
async def analyze_dashcam_frame(
    file: UploadFile = File(...),
    detector_mode: str = Form(default="classical_roi"),
    conf_threshold: float = Form(default=0.55),
    reset_buffer: bool = Form(default=False),
) -> dict[str, Any]:
    """Process one video/webcam frame for Dashcam HUD Simulator."""
    if reset_buffer:
        dashcam_engine.reset_temporal_buffer()
    data = await file.read()
    frame_bgr = _decode_image_bytes(data)
    res = await run_in_threadpool(
        dashcam_engine.process_frame,
        frame_bgr,
        detector_mode=detector_mode,
        conf_threshold=conf_threshold,
    )
    return res.to_payload(include_frame_b64=False)


@app.get("/api/dashcam/demo-step")
def dashcam_demo_step(
    frame_idx: int = 0,
    conf_threshold: float = 0.55,
    reset_buffer: bool = False,
) -> dict[str, Any]:
    """Server-decoded demo video step fallback (codec-independent across all browsers)."""
    video_file = SAMPLES_DIR / "dashcam_vn_demo.mp4"
    if not video_file.exists():
        video_file = SAMPLES_DIR / "dashcam_vn_demo.webm"
    if not video_file.exists():
        raise HTTPException(status_code=404, detail="Chưa có video hành trình mẫu.")

    if reset_buffer:
        dashcam_engine.reset_temporal_buffer()

    cap = cv2.VideoCapture(str(video_file))
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    target_idx = int(frame_idx) % total
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        raise HTTPException(status_code=500, detail="Không thể giải mã khung hình từ video mẫu.")

    res = dashcam_engine.process_frame(
        frame_bgr, detector_mode="classical_roi", conf_threshold=conf_threshold
    )
    payload = res.to_payload(include_frame_b64=True)
    payload["raw_frame_base64"] = encode_bgr_to_base64(frame_bgr, quality=84)
    payload["frame_idx"] = target_idx
    payload["total_frames"] = total
    return payload


@app.websocket("/ws/dashcam")
async def websocket_dashcam(ws: WebSocket) -> None:
    """Real-time WebSocket stream receiving base64 JPEG frames and emitting ADAS telemetry."""
    await ws.accept()
    dashcam_engine.reset_temporal_buffer()
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("action") == "reset":
                dashcam_engine.reset_temporal_buffer()
                await ws.send_json({"status": "reset_ok"})
                continue

            frame_b64 = msg.get("frame_base64", "")
            if "," in frame_b64:
                frame_b64 = frame_b64.split(",", 1)[1]
            raw = base64.b64decode(frame_b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame_bgr is None:
                continue

            conf = float(msg.get("conf_threshold", 0.55))
            mode = str(msg.get("detector_mode", "classical_roi"))
            res = dashcam_engine.process_frame(frame_bgr, detector_mode=mode, conf_threshold=conf)
            await ws.send_json(res.to_payload(include_frame_b64=False))
    except WebSocketDisconnect:
        return
