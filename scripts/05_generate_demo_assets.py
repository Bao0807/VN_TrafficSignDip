"""Step 05: Generate curated Web Demo sample images & simulated Vietnamese Dashcam video."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, load_sign_metadata, resolve_project_path
from src.data.qcvn_renderer import render_qcvn_sign, render_street_scene_with_signs
from src.dip.corruptions import apply_brightness_gamma, apply_gaussian_noise, apply_motion_blur


def generate_dashcam_video(out_path: Path, fps: int = 20, width: int = 640, height: int = 360) -> None:
    """Render a smooth 12-second simulated motorbike/car dashcam clip passing 6 VN signs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Schedule of signs approaching along the right roadside of a Vietnamese street
    sign_sequence = [
        (0, 42, "speed_limit_50", "P.127-50"),
        (38, 82, "no_left_turn", "P.123a"),
        (78, 122, "danger_pedestrian", "W.224"),
        (118, 162, "stop", "R.122"),
        (158, 202, "mandatory_turn_right", "R.301d"),
        (198, 240, "no_stopping_and_parking", "P.130"),
    ]
    total_frames = 240

    fourcc_str = "VP80" if out_path.suffix.lower() == ".webm" else "mp4v"
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    horizon = int(height * 0.44)

    sign_cache = {slug: render_qcvn_sign(slug, size=144) for _, _, slug, _ in sign_sequence}

    for f_idx in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Sky gradient
        for y in range(horizon):
            t = y / max(horizon - 1, 1)
            frame[y, :] = (
                int(215 - 25 * t),
                int(195 - 15 * t),
                int(160 + 20 * t),
            )
        # Road surface
        frame[horizon:, :] = (76, 76, 80)

        # Roadside treeline & urban blocks moving subtly
        shift = (f_idx * 4) % 96
        for x in range(-96, width + 96, 96):
            bx = x - shift
            cv2.rectangle(frame, (bx, horizon - 52), (bx + 62, horizon + 6), (118, 122, 128), -1)
            cv2.circle(frame, (bx + 76, horizon - 18), 26, (56, 108, 62), -1, cv2.LINE_AA)

        # Perspective road lanes + moving dashed center divider
        vp_x = width // 2
        cv2.line(frame, (vp_x, horizon), (40, height), (210, 210, 210), 3, cv2.LINE_AA)
        cv2.line(frame, (vp_x, horizon), (width - 40, height), (210, 210, 210), 3, cv2.LINE_AA)

        dash_phase = (f_idx * 9) % 44
        for step in range(5):
            t1 = ((step * 44 + dash_phase) / 220.0) ** 1.45
            t2 = min(1.0, (((step * 44 + dash_phase) + 18) / 220.0) ** 1.45)
            y1 = int(horizon + t1 * (height - horizon))
            y2 = int(horizon + t2 * (height - horizon))
            if y2 > y1 + 3:
                cv2.line(frame, (vp_x, y1), (vp_x, y2), (225, 225, 225), max(2, int(2 + 4 * t1)))

        # Draw active signs growing smoothly in perspective from roadside
        for start_f, end_f, slug, _ in sign_sequence:
            if start_f <= f_idx < end_f:
                prog = (f_idx - start_f) / max(end_f - start_f - 1, 1)
                # Exponential perspective growth
                size = int(28 + (prog ** 1.65) * 96)
                cx = int(vp_x + 42 + (prog ** 1.35) * (width * 0.38))
                cy = int(horizon - 6 - (prog ** 1.1) * 28 + 18)

                s_bgr, s_alpha = sign_cache[slug]
                rs = cv2.resize(s_bgr, (size, size), interpolation=cv2.INTER_AREA)
                ra = cv2.resize(s_alpha, (size, size), interpolation=cv2.INTER_AREA)

                x1 = max(0, min(width - size, cx - size // 2))
                y1 = max(0, min(height - size, cy - size // 2))
                x2, y2 = x1 + size, y1 + size

                # Metal pole
                pole_x = (x1 + x2) // 2
                cv2.rectangle(frame, (pole_x - 2, y2 - 2), (pole_x + 2, min(height, y2 + size + 40)), (135, 138, 145), -1)

                roi = frame[y1:y2, x1:x2]
                mf = (ra.astype(np.float32) / 255.0)[:, :, None]
                blended = rs.astype(np.float32) * mf + roi.astype(np.float32) * (1.0 - mf)
                frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        writer.write(frame)

    writer.release()


def main() -> None:
    cfg = load_config()
    classes_by_id, _ = load_sign_metadata()
    samples_dir = resolve_project_path(cfg["paths"]["samples_dir"])
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)

    # 1. Curated sample sign crops for 1-click Web Inspector demos
    presets = [
        ("sample_01_stop_clean.jpg", 0, "stop", "Biển STOP (R.122) — Điều kiện chuẩn", "clean"),
        ("sample_02_no_left_dark.jpg", 2, "no_left_turn", "Cấm rẽ trái (P.123a) — Thiếu sáng ban đêm", "low_light"),
        ("sample_03_speed50_noisy.jpg", 8, "speed_limit_50", "Tốc độ 50 km/h (P.127) — Nhiễu camera", "gaussian_noise"),
        ("sample_04_pedestrian_blur.jpg", 11, "danger_pedestrian", "Người đi bộ (W.224) — Mờ chuyển động", "motion_blur"),
        ("sample_05_turn_right_clean.jpg", 14, "mandatory_turn_right", "Hiệu lệnh rẽ phải (R.301d) — Đường phố", "clean"),
        ("sample_06_no_stop_dark.jpg", 6, "no_stopping_and_parking", "Cấm dừng đỗ (P.130) — Ngược sáng", "low_light"),
    ]

    catalog = []
    for fname, cid, slug, label, mode in presets:
        scene, anns = render_street_scene_with_signs(
            [{"class_id": cid, "slug": slug, "sign_size": 116}],
            width=260,
            height=220,
            rng=rng,
            harsh_domain=(mode != "clean"),
        )
        ann = anns[0]
        pad = 12
        x1 = max(0, ann["x"] - pad)
        y1 = max(0, ann["y"] - pad)
        x2 = min(scene.shape[1], ann["x"] + ann["w"] + pad)
        y2 = min(scene.shape[0], ann["y"] + ann["h"] + pad)
        crop = scene[y1:y2, x1:x2]

        if mode == "low_light":
            crop = apply_brightness_gamma(crop, gamma=2.3)
        elif mode == "gaussian_noise":
            crop = apply_gaussian_noise(crop, sigma=22.0, seed=cid + 10)
        elif mode == "motion_blur":
            crop = apply_motion_blur(crop, kernel_size=7, angle_deg=14.0)

        fpath = samples_dir / fname
        cv2.imwrite(str(fpath), crop)
        catalog.append(
            {
                "filename": fname,
                "label": label,
                "expected_code": classes_by_id[cid].code,
                "condition": mode,
            }
        )

    # Full-scene multi-sign image for ROI proposal demo
    scene_multi, _ = render_street_scene_with_signs(
        [
            {"class_id": 2, "slug": "no_left_turn", "cx": 150, "cy": 120, "sign_size": 92},
            {"class_id": 8, "slug": "speed_limit_50", "cx": 420, "cy": 118, "sign_size": 96},
        ],
        width=560,
        height=300,
        rng=rng,
    )
    cv2.imwrite(str(samples_dir / "sample_07_street_multi_roi.jpg"), scene_multi)
    catalog.append(
        {
            "filename": "sample_07_street_multi_roi.jpg",
            "label": "Cảnh đường phố 2 biển báo (Test ROI Proposal)",
            "expected_code": "P.123a + P.127-50",
            "condition": "multi_roi",
        }
    )

    with (samples_dir / "samples_catalog.json").open("w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    # 2. Simulated Vietnamese motorbike/car dashcam video (WebM VP8 for native HTML5 + MP4 for VLC/OpenCV)
    webm_path = samples_dir / "dashcam_vn_demo.webm"
    mp4_path = samples_dir / "dashcam_vn_demo.mp4"
    generate_dashcam_video(webm_path)
    generate_dashcam_video(mp4_path)
    print(f"[05_generate_demo_assets] Generated {len(catalog)} demo images + {webm_path} + {mp4_path}")


if __name__ == "__main__":
    main()
