"""Verify ONNX CPU inference parity, speed, Grad-CAM, and Dashcam Engine."""

from __future__ import annotations

import time

import numpy as np
import torch

from src.config import load_config, resolve_project_path
from src.data.qcvn_renderer import render_qcvn_sign, render_street_scene_with_signs
from src.inference.dashcam_engine import DashcamEngine
from src.inference.predictor import UnifiedTrafficSignPredictor
from src.models.cnn_architectures import bgr_to_tensor


def test_onnx_matches_pytorch_and_runs_fast_on_cpu() -> None:
    predictor = UnifiedTrafficSignPredictor()
    status = predictor.status()
    assert status["proposed_m4_onnx_ready"] is True
    assert status["proposed_m4_gradcam_ready"] is True
    if predictor.baseline_m1_path.exists():
        assert status["baseline_m1_hog_svm_ready"] is True

    sign_bgr, _ = render_qcvn_sign("no_left_turn", size=predictor.image_size)

    # Compare ONNX vs PyTorch probabilities (using same resolution & calibrated temperature)
    onnx_probs = predictor.predict_proposed_probs(sign_bgr)
    assert predictor.pt_model is not None
    with torch.no_grad():
        logits = predictor.pt_model(bgr_to_tensor(sign_bgr, size=predictor.image_size))[0].numpy()
    from src.models.calibration import softmax_with_temperature

    pt_probs = softmax_with_temperature(logits, temperature=predictor.temperature)

    assert float(np.max(np.abs(onnx_probs - pt_probs))) < 1e-4
    assert len(onnx_probs) >= 16
    assert abs(float(np.sum(onnx_probs)) - 1.0) < 1e-4

    # Latency check (< 35ms single ONNX call on CPU)
    t0 = time.perf_counter()
    for _ in range(10):
        predictor.predict_proposed_probs(sign_bgr)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert avg_ms < 35.0


def test_dashcam_engine_detects_sign_in_street_scene() -> None:
    predictor = UnifiedTrafficSignPredictor()
    engine = DashcamEngine(predictor)

    scene, _ = render_street_scene_with_signs(
        [{"class_id": 2, "slug": "no_left_turn", "cx": 200, "cy": 120, "sign_size": 96}],
        width=480,
        height=270,
        rng=np.random.default_rng(123),
    )

    res = engine.process_frame(scene, conf_threshold=0.20)
    assert res.annotated_bgr.shape[:2] == scene.shape[:2]
    assert res.fps > 0
    assert len(res.detections) >= 1
