"""Pydantic API Schemas for OpenAPI / Swagger Documentation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    standard: str = "QCVN 41:2019/BGTVT"
    num_classes: int
    model_backbone: str = "SignNet-SE"
    input_size: int = 64
    models: dict[str, bool]


class PredictionItem(BaseModel):
    class_id: int
    code: str
    slug: str
    name_vi: str
    name_en: str
    group: str
    group_name_vi: str
    group_color: str
    description: str
    confidence: float


class IntermediateStepItem(BaseModel):
    id: str
    title: str
    description: str
    image_base64: str


class AnalyzeImageResponse(BaseModel):
    prediction: PredictionItem
    top3: list[PredictionItem]
    baselines: dict[str, Any]
    diagnostics: dict[str, Any]
    timings_ms: dict[str, float]
    roi_boxes: list[dict[str, Any]]
    dip_options: dict[str, Any]
    intermediate_steps: list[IntermediateStepItem]
    histograms: dict[str, str]
    model_backbone: str = "SignNet-SE"
    calibration: dict[str, Any] = Field(default_factory=dict)


class StressTestResponse(BaseModel):
    corruption: str
    severity: float
    degraded_image_base64: str
    restored_image_base64: str
    psnr_degraded_vs_orig: dict[str, float]
    psnr_restored_vs_orig: dict[str, float]
    proposed_result: dict[str, Any]
    baseline_raw_cnn_result: dict[str, Any] | None = None
    baseline_hog_svm_result: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)
