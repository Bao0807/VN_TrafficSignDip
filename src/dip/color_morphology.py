"""Color-space segmentation (HSV), Mathematical Morphology, and Classical ROI Proposal.

Targets Vietnamese traffic sign primary chromatic bands (QCVN 41:2019/BGTVT):
- Red (two Hue bands wrapping around 0/180): Prohibition & Warning borders
- Yellow: Warning triangles
- Blue: Mandatory circles & Guidance squares
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class ROICandidate:
    """Candidate traffic sign region proposed by HSV + Morphology + Contour geometry."""

    x: int
    y: int
    w: int
    h: int
    color_family: str
    score: float
    area: float
    aspect_ratio: float
    solidity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "color_family": self.color_family,
            "score": round(float(self.score), 4),
            "area": round(float(self.area), 1),
            "aspect_ratio": round(float(self.aspect_ratio), 3),
            "solidity": round(float(self.solidity), 3),
        }


def extract_hsv_sign_masks(
    img_bgr: np.ndarray,
    dip_cfg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Segment red, yellow, and blue chromatic sign bands in HSV space."""
    cfg = dip_cfg or {}
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    r_l1 = np.array(cfg.get("hsv_red_low_1", [0, 75, 55]), dtype=np.uint8)
    r_h1 = np.array(cfg.get("hsv_red_high_1", [11, 255, 255]), dtype=np.uint8)
    r_l2 = np.array(cfg.get("hsv_red_low_2", [168, 75, 55]), dtype=np.uint8)
    r_h2 = np.array(cfg.get("hsv_red_high_2", [180, 255, 255]), dtype=np.uint8)
    y_l = np.array(cfg.get("hsv_yellow_low", [16, 85, 70]), dtype=np.uint8)
    y_h = np.array(cfg.get("hsv_yellow_high", [36, 255, 255]), dtype=np.uint8)
    b_l = np.array(cfg.get("hsv_blue_low", [96, 85, 55]), dtype=np.uint8)
    b_h = np.array(cfg.get("hsv_blue_high", [132, 255, 255]), dtype=np.uint8)

    mask_red = cv2.bitwise_or(cv2.inRange(hsv, r_l1, r_h1), cv2.inRange(hsv, r_l2, r_h2))
    mask_yellow = cv2.inRange(hsv, y_l, y_h)
    mask_blue = cv2.inRange(hsv, b_l, b_h)
    combined = cv2.bitwise_or(cv2.bitwise_or(mask_red, mask_yellow), mask_blue)

    return {
        "red": mask_red,
        "yellow": mask_yellow,
        "blue": mask_blue,
        "combined": combined,
    }


def apply_morphology_cleanup(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply Morphological Opening (noise removal) then Closing (hole filling)."""
    k = max(3, int(ksize) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def render_color_mask_overlay(masks: dict[str, np.ndarray]) -> np.ndarray:
    """Colorize cleaned HSV masks: Red->Red, Yellow->Amber, Blue->Blue on dark canvas."""
    h, w = masks["combined"].shape[:2]
    vis = np.full((h, w, 3), (24, 19, 13), dtype=np.uint8)
    vis[masks["blue"] > 0] = (235, 130, 37)     # BGR blue
    vis[masks["yellow"] > 0] = (11, 158, 245)   # BGR amber
    vis[masks["red"] > 0] = (38, 38, 220)       # BGR red
    return vis


def _iou_box(a: ROICandidate, b: ROICandidate) -> float:
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a.w * a.h + b.w * b.h - inter
    return inter / max(union, 1)


def _nms_candidates(
    candidates: list[ROICandidate],
    iou_thresh: float = 0.35,
) -> list[ROICandidate]:
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    kept: list[ROICandidate] = []
    for cand in ordered:
        if all(_iou_box(cand, prev) < iou_thresh for prev in kept):
            kept.append(cand)
    return kept


def propose_roi_contours(
    img_bgr: np.ndarray,
    dip_cfg: dict[str, Any] | None = None,
    max_candidates: int = 6,
    pad_ratio: float = 0.08,
) -> tuple[list[ROICandidate], dict[str, np.ndarray], np.ndarray]:
    """Propose traffic sign ROIs from a full scene using HSV + Morphology + Shape cues."""
    cfg = dip_cfg or {}
    h_img, w_img = img_bgr.shape[:2]
    img_area = float(h_img * w_img)
    min_area = max(256.0, float(cfg.get("min_roi_area_ratio", 0.0025)) * img_area)
    max_area = float(cfg.get("max_roi_area_ratio", 0.95)) * img_area
    ksize = int(cfg.get("morph_kernel_size", 3))

    raw_masks = extract_hsv_sign_masks(img_bgr, cfg)
    cleaned_masks = {
        name: apply_morphology_cleanup(m, ksize=ksize) for name, m in raw_masks.items()
    }

    candidates: list[ROICandidate] = []
    for family in ("red", "yellow", "blue"):
        contours, _ = cv2.findContours(
            cleaned_masks[family], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            box_area = float(bw * bh)
            if box_area < min_area or box_area > max_area:
                continue
            if bw < 16 or bh < 16:
                continue

            aspect = bw / max(float(bh), 1.0)
            if not (0.62 <= aspect <= 1.55):
                continue

            cnt_area = float(cv2.contourArea(cnt))
            hull = cv2.convexHull(cnt)
            hull_area = max(float(cv2.contourArea(hull)), 1.0)
            solidity = cnt_area / hull_area
            fill_ratio = cnt_area / max(box_area, 1.0)

            # Signs have compact, convex shapes (circles/triangles/squares)
            if solidity < 0.45 or fill_ratio < 0.12:
                continue

            # Expand slightly so borders are never clipped
            px = int(bw * pad_ratio)
            py = int(bh * pad_ratio)
            nx = max(0, x - px)
            ny = max(0, y - py)
            nw = min(w_img - nx, bw + 2 * px)
            nh = min(h_img - ny, bh + 2 * py)

            # Geometric quality score favoring square-ish, solid regions
            aspect_penalty = abs(1.0 - aspect)
            score = float(
                0.45 * min(1.0, solidity)
                + 0.35 * max(0.0, 1.0 - aspect_penalty)
                + 0.20 * min(1.0, fill_ratio * 2.2)
            )
            candidates.append(
                ROICandidate(
                    x=nx,
                    y=ny,
                    w=nw,
                    h=nh,
                    color_family=family,
                    score=score,
                    area=box_area,
                    aspect_ratio=aspect,
                    solidity=solidity,
                )
            )

    kept = _nms_candidates(candidates, iou_thresh=0.35)[:max_candidates]

    overlay = img_bgr.copy()
    palette = {
        "red": (38, 38, 220),
        "yellow": (11, 158, 245),
        "blue": (235, 130, 37),
    }
    for idx, c in enumerate(kept, start=1):
        col = palette.get(c.color_family, (105, 150, 5))
        cv2.rectangle(overlay, (c.x, c.y), (c.x + c.w, c.y + c.h), col, 2)
        cv2.putText(
            overlay,
            f"ROI#{idx} ({c.color_family[0].upper()}:{c.score:.2f})",
            (c.x, max(14, c.y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            col,
            1,
            cv2.LINE_AA,
        )

    return kept, cleaned_masks, overlay
