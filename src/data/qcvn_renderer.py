"""High-fidelity QCVN 41:2019/BGTVT Traffic Sign & Vietnamese Road Scene Renderer.

Used to:
1. Build a realistic, reproducible benchmark dataset with controlled road lighting,
   perspective tilt, camera noise, and class imbalance when Kaggle raw files are
   not yet downloaded locally.
2. Render clean reference sign icons & realistic dashcam demo videos.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

# QCVN BGR Color Palette
BGR_RED = (34, 34, 214)
BGR_YELLOW = (22, 206, 248)
BGR_BLUE = (196, 98, 18)
BGR_WHITE = (246, 246, 248)
BGR_BLACK = (24, 24, 28)


def _draw_arrow(
    canvas: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    tip_length: float = 0.38,
) -> None:
    cv2.arrowedLine(canvas, p1, p2, color, thickness, cv2.LINE_AA, tipLength=tip_length)


def _draw_octagon_mask(size: int) -> np.ndarray:
    c = size / 2.0
    r = size * 0.45
    pts = []
    for k in range(8):
        ang = math.radians(22.5 + k * 45.0)
        pts.append([int(round(c + r * math.cos(ang))), int(round(c + r * math.sin(ang)))])
    return np.array(pts, dtype=np.int32)


def _draw_triangle_pts(size: int, margin: float = 0.08) -> np.ndarray:
    m = size * margin
    return np.array(
        [
            [int(round(size * 0.5)), int(round(m))],
            [int(round(size - m)), int(round(size - m * 1.1))],
            [int(round(m)), int(round(size - m * 1.1))],
        ],
        dtype=np.int32,
    )


def render_qcvn_sign(slug: str, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Render a crisp QCVN 41:2019 traffic sign (BGR image + alpha mask 0/255)."""
    s = int(size)
    c = s // 2
    img = np.zeros((s, s, 3), dtype=np.uint8)
    alpha = np.zeros((s, s), dtype=np.uint8)
    r_outer = int(s * 0.45)
    r_inner = int(s * 0.34)
    thick = max(2, int(s * 0.065))

    if slug == "stop":
        pts_out = _draw_octagon_mask(s)
        cv2.fillPoly(img, [pts_out], BGR_WHITE, cv2.LINE_AA)
        cv2.fillPoly(alpha, [pts_out], 255, cv2.LINE_AA)
        pts_in = ((pts_out - c) * 0.90 + c).astype(np.int32)
        cv2.fillPoly(img, [pts_in], BGR_RED, cv2.LINE_AA)
        font_scale = s / 115.0
        (tw, th), _ = cv2.getTextSize("STOP", cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(2, int(s * 0.045)))
        cv2.putText(
            img,
            "STOP",
            (c - tw // 2, c + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            BGR_WHITE,
            max(2, int(s * 0.045)),
            cv2.LINE_AA,
        )

    elif slug == "no_entry":
        cv2.circle(img, (c, c), r_outer, BGR_RED, -1, cv2.LINE_AA)
        cv2.circle(alpha, (c, c), r_outer, 255, -1, cv2.LINE_AA)
        bar_w = int(s * 0.56)
        bar_h = int(s * 0.14)
        cv2.rectangle(
            img,
            (c - bar_w // 2, c - bar_h // 2),
            (c + bar_w // 2, c + bar_h // 2),
            BGR_WHITE,
            -1,
        )

    elif slug in ("no_left_turn", "no_right_turn"):
        cv2.circle(img, (c, c), r_outer, BGR_RED, -1, cv2.LINE_AA)
        cv2.circle(alpha, (c, c), r_outer, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r_inner, BGR_WHITE, -1, cv2.LINE_AA)
        direction = -1 if slug == "no_left_turn" else 1
        stem_x = c - direction * int(s * 0.08)
        cv2.line(img, (stem_x, int(s * 0.72)), (stem_x, int(s * 0.44)), BGR_BLACK, thick, cv2.LINE_AA)
        _draw_arrow(
            img,
            (stem_x, int(s * 0.44)),
            (c + direction * int(s * 0.24), int(s * 0.44)),
            BGR_BLACK,
            thick,
            tip_length=0.45,
        )
        # Diagonal red prohibition slash
        d = int(r_inner * 0.78)
        cv2.line(img, (c - d, c - d), (c + d, c + d), BGR_RED, max(2, int(s * 0.075)), cv2.LINE_AA)

    elif slug == "no_u_turn":
        cv2.circle(img, (c, c), r_outer, BGR_RED, -1, cv2.LINE_AA)
        cv2.circle(alpha, (c, c), r_outer, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r_inner, BGR_WHITE, -1, cv2.LINE_AA)
        # U-turn arch pointing down on left
        ax_r = int(s * 0.12)
        cv2.ellipse(img, (c, int(s * 0.44)), (ax_r, ax_r), 0, 180, 360, BGR_BLACK, thick, cv2.LINE_AA)
        cv2.line(img, (c + ax_r, int(s * 0.44)), (c + ax_r, int(s * 0.70)), BGR_BLACK, thick, cv2.LINE_AA)
        _draw_arrow(
            img,
            (c - ax_r, int(s * 0.44)),
            (c - ax_r, int(s * 0.68)),
            BGR_BLACK,
            thick,
            tip_length=0.48,
        )
        d = int(r_inner * 0.78)
        cv2.line(img, (c - d, c - d), (c + d, c + d), BGR_RED, max(2, int(s * 0.075)), cv2.LINE_AA)

    elif slug in ("no_parking", "no_stopping_and_parking"):
        cv2.circle(img, (c, c), r_outer, BGR_RED, -1, cv2.LINE_AA)
        cv2.circle(alpha, (c, c), r_outer, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r_inner, BGR_BLUE, -1, cv2.LINE_AA)
        d = int(r_inner * 0.76)
        slash_t = max(2, int(s * 0.08))
        cv2.line(img, (c - d, c - d), (c + d, c + d), BGR_RED, slash_t, cv2.LINE_AA)
        if slug == "no_stopping_and_parking":
            cv2.line(img, (c + d, c - d), (c - d, c + d), BGR_RED, slash_t, cv2.LINE_AA)

    elif slug in ("speed_limit_40", "speed_limit_50", "speed_limit_60"):
        speed_txt = slug.split("_")[-1]
        cv2.circle(img, (c, c), r_outer, BGR_RED, -1, cv2.LINE_AA)
        cv2.circle(alpha, (c, c), r_outer, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r_inner, BGR_WHITE, -1, cv2.LINE_AA)
        font_scale = s / 82.0
        font_t = max(2, int(s * 0.065))
        (tw, th), _ = cv2.getTextSize(speed_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_t)
        cv2.putText(
            img,
            speed_txt,
            (c - tw // 2, c + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            BGR_BLACK,
            font_t,
            cv2.LINE_AA,
        )

    elif slug in ("danger_intersection", "danger_pedestrian", "danger_slow"):
        pts_out = _draw_triangle_pts(s, margin=0.07)
        cv2.fillPoly(img, [pts_out], BGR_RED, cv2.LINE_AA)
        cv2.fillPoly(alpha, [pts_out], 255, cv2.LINE_AA)
        center_tri = np.mean(pts_out, axis=0)
        pts_in = ((pts_out - center_tri) * 0.72 + center_tri).astype(np.int32)
        cv2.fillPoly(img, [pts_in], BGR_YELLOW, cv2.LINE_AA)

        if slug == "danger_intersection":
            cy_sym = int(s * 0.62)
            arm = int(s * 0.14)
            cv2.line(img, (c, cy_sym - arm), (c, cy_sym + arm), BGR_BLACK, thick, cv2.LINE_AA)
            cv2.line(img, (c - arm, cy_sym), (c + arm, cy_sym), BGR_BLACK, thick, cv2.LINE_AA)
        elif slug == "danger_pedestrian":
            # Stylized walking pedestrian + zebra stripes
            cv2.circle(img, (c, int(s * 0.45)), max(3, int(s * 0.045)), BGR_BLACK, -1, cv2.LINE_AA)
            cv2.line(img, (c, int(s * 0.50)), (c, int(s * 0.64)), BGR_BLACK, max(2, thick - 1), cv2.LINE_AA)
            cv2.line(img, (c - int(s * 0.08), int(s * 0.56)), (c + int(s * 0.08), int(s * 0.53)), BGR_BLACK, max(2, thick - 2), cv2.LINE_AA)
            cv2.line(img, (c, int(s * 0.64)), (c - int(s * 0.07), int(s * 0.74)), BGR_BLACK, max(2, thick - 1), cv2.LINE_AA)
            cv2.line(img, (c, int(s * 0.64)), (c + int(s * 0.07), int(s * 0.74)), BGR_BLACK, max(2, thick - 1), cv2.LINE_AA)
            for dx in (-18, -6, 6, 18):
                px = c + int(dx * s / 128.0)
                cv2.line(img, (px, int(s * 0.77)), (px, int(s * 0.81)), BGR_BLACK, max(2, int(s * 0.025)))
        else:
            # Exclamation mark for general danger / slow
            cv2.line(img, (c, int(s * 0.42)), (c, int(s * 0.64)), BGR_BLACK, max(3, int(s * 0.075)), cv2.LINE_AA)
            cv2.circle(img, (c, int(s * 0.74)), max(3, int(s * 0.045)), BGR_BLACK, -1, cv2.LINE_AA)

    elif slug in ("mandatory_straight", "mandatory_turn_right"):
        cv2.circle(img, (c, c), r_outer, BGR_BLUE, -1, cv2.LINE_AA)
        cv2.circle(alpha, (c, c), r_outer, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), int(r_outer * 0.94), BGR_WHITE, max(1, int(s * 0.025)), cv2.LINE_AA)
        if slug == "mandatory_straight":
            _draw_arrow(
                img,
                (c, int(s * 0.76)),
                (c, int(s * 0.24)),
                BGR_WHITE,
                max(3, int(s * 0.08)),
                tip_length=0.38,
            )
        else:
            cv2.line(img, (int(s * 0.36), int(s * 0.74)), (int(s * 0.36), int(s * 0.46)), BGR_WHITE, max(3, int(s * 0.075)), cv2.LINE_AA)
            _draw_arrow(
                img,
                (int(s * 0.36), int(s * 0.46)),
                (int(s * 0.76), int(s * 0.46)),
                BGR_WHITE,
                max(3, int(s * 0.075)),
                tip_length=0.45,
            )

    elif slug == "guidance_parking":
        pad = int(s * 0.08)
        cv2.rectangle(img, (pad, pad), (s - pad, s - pad), BGR_BLUE, -1)
        cv2.rectangle(alpha, (pad, pad), (s - pad, s - pad), 255, -1)
        cv2.rectangle(img, (pad + 3, pad + 3), (s - pad - 3, s - pad - 3), BGR_WHITE, max(2, int(s * 0.03)))
        font_scale = s / 48.0
        font_t = max(3, int(s * 0.09))
        (tw, th), _ = cv2.getTextSize("P", cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_t)
        cv2.putText(
            img,
            "P",
            (c - tw // 2, c + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            BGR_WHITE,
            font_t,
            cv2.LINE_AA,
        )
    else:
        raise ValueError(f"Unsupported QCVN slug: {slug}")

    return img, alpha


def _generate_street_background(
    width: int,
    height: int,
    rng: np.random.Generator,
    harsh_domain: bool = False,
) -> np.ndarray:
    """Synthesize a realistic Vietnamese urban/suburban street background."""
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    horizon = int(height * rng.uniform(0.38, 0.56))

    # Sky gradient (daylight, overcast, dusk, or night-ish when harsh_domain=True)
    if harsh_domain and rng.random() < 0.45:
        sky_top = np.array([rng.integers(35, 75), rng.integers(35, 70), rng.integers(40, 80)], dtype=np.float32)
        sky_bot = np.array([rng.integers(55, 105), rng.integers(55, 100), rng.integers(60, 110)], dtype=np.float32)
    else:
        sky_top = np.array([rng.integers(150, 235), rng.integers(155, 220), rng.integers(140, 210)], dtype=np.float32)
        sky_bot = np.array([rng.integers(190, 245), rng.integers(195, 240), rng.integers(190, 235)], dtype=np.float32)

    for y in range(horizon):
        t = y / max(horizon - 1, 1)
        bg[y, :] = np.clip((1 - t) * sky_top + t * sky_bot, 0, 255).astype(np.uint8)

    # Asphalt / road surface
    road_col = np.array([rng.integers(55, 105), rng.integers(55, 105), rng.integers(58, 108)], dtype=np.float32)
    for y in range(horizon, height):
        t = (y - horizon) / max(height - horizon - 1, 1)
        shade = 0.85 + 0.30 * t
        bg[y, :] = np.clip(road_col * shade, 0, 255).astype(np.uint8)

    # Urban buildings / storefronts / trees in mid-ground
    n_buildings = int(rng.integers(4, 9))
    for _ in range(n_buildings):
        bx1 = int(rng.integers(0, max(1, width - 30)))
        bw = int(rng.integers(max(18, width // 10), max(30, width // 4)))
        bh = int(rng.integers(max(20, height // 6), max(35, int(horizon * 0.95))))
        by1 = max(0, horizon - bh)
        # Neutral concrete/earth tones (avoid strong red/blue/yellow false positives)
        b_col = (
            int(rng.integers(85, 165)),
            int(rng.integers(90, 168)),
            int(rng.integers(95, 170)),
        )
        cv2.rectangle(bg, (bx1, by1), (min(width - 1, bx1 + bw), horizon + 8), b_col, -1)

    # Green roadside foliage (common in Vietnam)
    n_trees = int(rng.integers(3, 8))
    for _ in range(n_trees):
        tx = int(rng.integers(0, width))
        ty = int(rng.integers(max(8, horizon - height // 4), min(height - 1, horizon + height // 10)))
        tr = int(rng.integers(max(12, width // 16), max(22, width // 7)))
        t_col = (
            int(rng.integers(35, 78)),
            int(rng.integers(80, 145)),
            int(rng.integers(40, 82)),
        )
        cv2.circle(bg, (tx, ty), tr, t_col, -1, cv2.LINE_AA)

    # Road perspective lane markings
    cx = width // 2 + int(rng.integers(-width // 10, width // 10))
    cv2.line(bg, (cx, horizon + 6), (int(width * 0.12), height), (195, 195, 195), 2, cv2.LINE_AA)
    cv2.line(bg, (cx, horizon + 6), (int(width * 0.88), height), (195, 195, 195), 2, cv2.LINE_AA)

    # Subtle background sensor texture
    texture = rng.normal(0.0, 5.5, size=bg.shape).astype(np.float32)
    bg = np.clip(bg.astype(np.float32) + texture, 0, 255).astype(np.uint8)
    return bg


def _warp_sign_patch(
    sign_bgr: np.ndarray,
    alpha: np.ndarray,
    rng: np.random.Generator,
    harsh: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply realistic camera angle rotation, perspective tilt & local illumination."""
    h, w = sign_bgr.shape[:2]
    max_angle = 13.0 if harsh else 8.5
    angle = float(rng.uniform(-max_angle, max_angle))
    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, float(rng.uniform(0.92, 1.02)))
    s_rot = cv2.warpAffine(sign_bgr, rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    a_rot = cv2.warpAffine(alpha, rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Mild perspective skew
    p_lim = 0.085 if harsh else 0.055
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    jitter = rng.uniform(-p_lim, p_lim, size=(4, 2)).astype(np.float32)
    dst = src + jitter * np.array([w, h], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    s_warp = cv2.warpPerspective(s_rot, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    a_warp = cv2.warpPerspective(a_rot, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Slight directional shadow gradient across sign face
    if rng.random() < (0.75 if harsh else 0.45):
        grad_x = np.linspace(rng.uniform(0.65, 0.95), rng.uniform(0.95, 1.20), w, dtype=np.float32)
        if rng.random() < 0.5:
            grad_x = grad_x[::-1]
        grad_map = np.tile(grad_x, (h, 1))[:, :, None]
        s_warp = np.clip(s_warp.astype(np.float32) * grad_map, 0, 255).astype(np.uint8)

    return s_warp, a_warp


def render_street_scene_with_signs(
    sign_specs: list[dict[str, Any]],
    width: int = 384,
    height: int = 256,
    rng: np.random.Generator | None = None,
    harsh_domain: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Composite one or more QCVN signs onto a realistic Vietnamese road scene.

    Each entry in `sign_specs` accepts:
      - slug (str), class_id (int)
      - optional cx, cy, sign_size (auto-placed if omitted)
    Returns `(scene_bgr, annotations)` where each annotation has `[x, y, w, h, class_id, slug]`.
    """
    gen = rng if rng is not None else np.random.default_rng(42)
    scene = _generate_street_background(width, height, gen, harsh_domain=harsh_domain)
    annotations: list[dict[str, Any]] = []

    for idx, spec in enumerate(sign_specs):
        slug = str(spec["slug"])
        class_id = int(spec["class_id"])
        sign_size = int(
            spec.get("sign_size", int(gen.integers(max(36, height // 5), max(68, int(height * 0.42)))))
        )
        sign_size = max(24, min(sign_size, min(width, height) - 12))

        base_sign, base_alpha = render_qcvn_sign(slug, size=128)
        warped_sign, warped_alpha = _warp_sign_patch(base_sign, base_alpha, gen, harsh=harsh_domain)
        resized_sign = cv2.resize(warped_sign, (sign_size, sign_size), interpolation=cv2.INTER_AREA)
        resized_alpha = cv2.resize(warped_alpha, (sign_size, sign_size), interpolation=cv2.INTER_AREA)

        if "cx" in spec and "cy" in spec:
            cx, cy = int(spec["cx"]), int(spec["cy"])
        else:
            slot_w = width // max(len(sign_specs), 1)
            x_min = idx * slot_w + sign_size // 2 + 8
            x_max = max(x_min + 1, (idx + 1) * slot_w - sign_size // 2 - 8)
            cx = int(gen.integers(x_min, x_max))
            cy = int(gen.integers(sign_size // 2 + 12, max(sign_size // 2 + 14, int(height * 0.62))))

        x1 = max(0, min(width - sign_size, cx - sign_size // 2))
        y1 = max(0, min(height - sign_size, cy - sign_size // 2))
        x2 = x1 + sign_size
        y2 = y1 + sign_size

        # Draw metal signpost pole beneath the sign
        pole_x = (x1 + x2) // 2
        pole_w = max(2, sign_size // 18)
        cv2.rectangle(scene, (pole_x - pole_w, y2 - 4), (pole_x + pole_w, height), (135, 138, 142), -1)

        # Alpha-blend sign into road scene
        roi = scene[y1:y2, x1:x2]
        mask_f = (resized_alpha.astype(np.float32) / 255.0)[:, :, None]
        blended = resized_sign.astype(np.float32) * mask_f + roi.astype(np.float32) * (1.0 - mask_f)
        scene[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        # Tight bounding box around non-zero warped alpha mask
        ys, xs = np.where(resized_alpha > 40)
        if len(xs) > 0 and len(ys) > 0:
            bx1 = int(x1 + np.min(xs))
            by1 = int(y1 + np.min(ys))
            bx2 = int(x1 + np.max(xs))
            by2 = int(y1 + np.max(ys))
        else:
            bx1, by1, bx2, by2 = x1, y1, x2, y2

        annotations.append(
            {
                "x": bx1,
                "y": by1,
                "w": max(8, bx2 - bx1),
                "h": max(8, by2 - by1),
                "class_id": class_id,
                "slug": slug,
            }
        )

    # Global camera degradation (lighting shift, sensor noise, occasional motion blur)
    gamma = float(gen.uniform(0.65, 1.95 if harsh_domain else 1.55))
    lut = np.array([np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
    scene = cv2.LUT(scene, lut)

    noise_sigma = float(gen.uniform(4.0, 18.0 if harsh_domain else 11.0))
    noise = gen.normal(0.0, noise_sigma, size=scene.shape).astype(np.float32)
    scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if gen.random() < (0.45 if harsh_domain else 0.25):
        k = int(gen.choice([3, 5]))
        scene = cv2.GaussianBlur(scene, (k, k), 0)

    return scene, annotations
