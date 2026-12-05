"""Dashcam & Motorcycle/Car Camera Simulator Engine (Project Extension).

Detects candidate traffic signs per frame using Classical DIP (HSV + Morphology +
Contour Shape Filter) or optional YOLOv8n-ONNX detector, classifies each ROI with
Adaptive DIP + Proposed M4 ONNX, and applies Temporal Voting Smoothing across
consecutive frames to prevent label flicker.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.dip.adaptive_pipeline import DIPOptions
from src.dip.color_morphology import propose_roi_contours
from src.inference.predictor import UnifiedTrafficSignPredictor, encode_bgr_to_base64


@dataclass
class DashcamFrameResult:
    """Structured output for a single processed dashcam/webcam frame."""

    annotated_bgr: np.ndarray
    detections: list[dict[str, Any]]
    stable_alerts: list[dict[str, Any]]
    fps: float
    latency_ms: float
    detector_mode: str

    def to_payload(self, include_frame_b64: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "detections": self.detections,
            "stable_alerts": self.stable_alerts,
            "fps": round(self.fps, 1),
            "latency_ms": round(self.latency_ms, 2),
            "detector_mode": self.detector_mode,
        }
        if include_frame_b64:
            payload["annotated_frame_base64"] = encode_bgr_to_base64(self.annotated_bgr, quality=80)
        return payload


class DashcamEngine:
    """Real-time frame analyzer with sliding-window temporal voting stabilization."""

    def __init__(self, predictor: UnifiedTrafficSignPredictor) -> None:
        self.predictor = predictor
        dash_cfg = predictor.cfg.get("dashcam", {})
        self.conf_threshold = float(dash_cfg.get("confidence_threshold", 0.55))
        self.temporal_window = int(dash_cfg.get("temporal_window", 5))
        self.min_votes = int(dash_cfg.get("min_votes", 2))
        self.max_frame_width = int(dash_cfg.get("max_frame_width", 960))
        self._recent_class_history: deque[list[int]] = deque(maxlen=self.temporal_window)
        self._dip_fast_opts = DIPOptions(
            enable_auto_gamma=True,
            enable_clahe_lab=True,
            enable_denoise=True,
            denoise_method="bilateral",
            enable_homomorphic=False,
            enable_adaptive_sharpen=True,
            enable_roi_crop=False,
            target_size=predictor.image_size,
        )

    def reset_temporal_buffer(self) -> None:
        self._recent_class_history.clear()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        detector_mode: str = "classical_roi",
        conf_threshold: float | None = None,
    ) -> DashcamFrameResult:
        """Detect & classify traffic signs on a single video/webcam frame."""
        t0 = time.perf_counter()
        thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        # Downscale overly large webcam/4K frames for responsive CPU FPS
        h, w = frame_bgr.shape[:2]
        work = frame_bgr
        if w > self.max_frame_width:
            scale = self.max_frame_width / float(w)
            work = cv2.resize(frame_bgr, (self.max_frame_width, int(h * scale)), interpolation=cv2.INTER_AREA)

        # Step 1: Propose candidate sign ROIs using Classical HSV + Morphology + Shape Filter
        rois, _, _ = propose_roi_contours(work, self.predictor.cfg.get("dip", {}), max_candidates=5)

        annotated = work.copy()
        detections: list[dict[str, Any]] = []
        frame_class_ids: list[int] = []

        # Group-specific BGR colors for HUD overlays
        group_bgr = {
            "prohibition": (38, 38, 220),   # Red
            "warning": (6, 119, 217),       # Amber
            "mandatory": (199, 132, 2),     # Cyan/Blue
            "guidance": (216, 78, 29),      # Royal Blue
        }

        for roi in rois:
            crop = work[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue

            dip_res = self.predictor.dip.run(crop, options=self._dip_fast_opts, return_intermediates=False)
            probs = self.predictor.predict_proposed_probs(dip_res.processed_bgr)
            best_id = int(np.argmax(probs))
            best_conf = float(probs[best_id])

            if best_conf < thresh:
                continue

            meta = self.predictor.classes_by_id[best_id]
            grp = self.predictor.groups.get(meta.group, {})
            frame_class_ids.append(best_id)

            det = {
                "bbox": [roi.x, roi.y, roi.w, roi.h],
                "class_id": best_id,
                "code": meta.code,
                "slug": meta.slug,
                "name_vi": meta.name_vi,
                "group": meta.group,
                "group_name_vi": grp.get("name_vi", meta.group),
                "group_color": grp.get("color_hex", "#2563EB"),
                "description": meta.description,
                "confidence": round(best_conf, 4),
                "roi_color_family": roi.color_family,
            }
            detections.append(det)

            # Draw crisp ADAS bounding box & label tag
            col = group_bgr.get(meta.group, (105, 150, 5))
            cv2.rectangle(annotated, (roi.x, roi.y), (roi.x + roi.w, roi.y + roi.h), col, 2)
            # Corner brackets for clean HUD aesthetics
            c_len = max(8, min(roi.w, roi.h) // 4)
            x1, y1, x2, y2 = roi.x, roi.y, roi.x + roi.w, roi.y + roi.h
            for (px, py, dx, dy) in [
                (x1, y1, c_len, 0), (x1, y1, 0, c_len),
                (x2, y1, -c_len, 0), (x2, y1, 0, c_len),
                (x1, y2, c_len, 0), (x1, y2, 0, -c_len),
                (x2, y2, -c_len, 0), (x2, y2, 0, -c_len),
            ]:
                cv2.line(annotated, (px, py), (px + dx, py + dy), (248, 250, 252), 2)

            label = f"{meta.code} {best_conf * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            tag_y1 = max(0, y1 - th - 10)
            cv2.rectangle(annotated, (x1, tag_y1), (x1 + tw + 10, tag_y1 + th + 10), col, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 5, tag_y1 + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Step 2: Temporal Voting Smoothing across sliding window
        self._recent_class_history.append(frame_class_ids)
        vote_counts: Counter[int] = Counter()
        for f_ids in self._recent_class_history:
            for cid in set(f_ids):
                vote_counts[cid] += 1

        stable_alerts: list[dict[str, Any]] = []
        for cid, votes in vote_counts.most_common():
            if votes >= self.min_votes or any(
                d["class_id"] == cid and d["confidence"] >= 0.85 for d in detections
            ):
                meta = self.predictor.classes_by_id[cid]
                grp = self.predictor.groups.get(meta.group, {})
                max_conf = max(
                    (d["confidence"] for d in detections if d["class_id"] == cid),
                    default=0.75,
                )
                stable_alerts.append(
                    {
                        "class_id": cid,
                        "code": meta.code,
                        "name_vi": meta.name_vi,
                        "group": meta.group,
                        "group_color": grp.get("color_hex", "#2563EB"),
                        "description": meta.description,
                        "votes": votes,
                        "window": len(self._recent_class_history),
                        "confidence": round(float(max_conf), 4),
                    }
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(elapsed_ms, 1e-3)

        return DashcamFrameResult(
            annotated_bgr=annotated,
            detections=detections,
            stable_alerts=stable_alerts,
            fps=fps,
            latency_ms=elapsed_ms,
            detector_mode=detector_mode,
        )
