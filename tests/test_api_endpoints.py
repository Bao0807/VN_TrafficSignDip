"""Automated FastAPI Endpoint & Schema Integration Tests (ASGI in-process)."""

from __future__ import annotations

import asyncio

import cv2
import httpx

from backend.main import app
from src.data.qcvn_renderer import render_qcvn_sign, render_street_scene_with_signs


def _run(coro):
    return asyncio.run(coro)


async def _make_client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


def test_health_metadata_and_experiments_endpoints() -> None:
    async def _check() -> None:
        async with await _make_client() as client:
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            body = r_health.json()
            assert body["status"] == "ok"
            assert body["num_classes"] >= 16
            assert body["models"]["proposed_m4_onnx_ready"] is True

            r_meta = await client.get("/api/metadata")
            assert r_meta.status_code == 200
            meta = r_meta.json()
            assert len(meta["classes"]) == body["num_classes"]
            assert len(meta["samples"]) >= 5

            r_exp = await client.get("/api/experiments")
            assert r_exp.status_code == 200
            assert r_exp.json()["available"] is True

            r_idx = await client.get("/")
            assert r_idx.status_code == 200
            assert "VNTS-DIP Recognition Studio" in r_idx.text

    _run(_check())


def test_analyze_image_returns_6_intermediate_steps_and_baselines() -> None:
    async def _check() -> None:
        img, _ = render_qcvn_sign("no_left_turn", size=96)
        ok, encoded = cv2.imencode(".jpg", img)
        assert ok

        async with await _make_client() as client:
            resp = await client.post(
                "/api/analyze-image",
                files={"file": ("no_left.jpg", encoded.tobytes(), "image/jpeg")},
                data={
                    "enable_auto_gamma": "true",
                    "enable_clahe_lab": "true",
                    "enable_denoise": "true",
                    "enable_adaptive_sharpen": "true",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["prediction"]["code"]
            assert 0.0 <= data["prediction"]["confidence"] <= 1.0
            assert len(data["top3"]) == 3
            assert len(data["intermediate_steps"]) == 6
            assert "m2_raw_cnn" in data["baselines"]
            assert "before_base64" in data["histograms"]

    _run(_check())


def test_stress_test_and_dashcam_frame_endpoints() -> None:
    async def _check() -> None:
        async with await _make_client() as client:
            resp = await client.post(
                "/api/stress-test",
                data={
                    "sample_filename": "sample_01_p_102_02.jpg",
                    "corruption": "low_light",
                    "severity": "1.5",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["degraded_image_base64"].startswith("data:image/jpeg;base64,")
            assert data["restored_image_base64"].startswith("data:image/jpeg;base64,")
            assert "prediction" in data["proposed_result"]

            scene, _ = render_street_scene_with_signs(
                [{"class_id": 8, "slug": "speed_limit_50", "cx": 220, "cy": 120, "sign_size": 92}],
                width=480,
                height=270,
            )
            _, buf = cv2.imencode(".jpg", scene)
            r_dash = await client.post(
                "/api/dashcam/frame",
                files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
                data={"conf_threshold": "0.45", "reset_buffer": "true"},
            )
            assert r_dash.status_code == 200
            dash_body = r_dash.json()
            assert "detections" in dash_body and "fps" in dash_body

    _run(_check())


def test_invalid_file_returns_400() -> None:
    async def _check() -> None:
        async with await _make_client() as client:
            resp = await client.post(
                "/api/analyze-image",
                files={"file": ("corrupt.jpg", b"not-an-image-payload", "image/jpeg")},
            )
            assert resp.status_code == 400

    _run(_check())
