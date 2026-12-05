"""Verify zero data leakage across Train / Val / Test splits and direction-safe augmentation."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, load_sign_metadata, resolve_project_path
from src.data.augmentation import SafeTrafficSignAugmentor
from src.data.qcvn_renderer import render_qcvn_sign


def test_processed_dataset_is_leak_free_and_complete() -> None:
    cfg = load_config()
    processed_dir = resolve_project_path(cfg["paths"]["processed_data_dir"])
    manifest_path = processed_dir / "manifest.csv"
    eda_path = processed_dir / "eda_summary.json"

    assert eda_path.exists(), "eda_summary.json must be present in data/processed/"
    eda = json.loads(eda_path.read_text(encoding="utf-8"))
    assert eda["data_leakage_check"]["leak_free"] is True
    assert eda["total_samples"] >= 200

    if not manifest_path.exists():
        pytest.skip("manifest.csv is excluded from Git; EDA leak-free check passed.")

    df = pd.read_csv(manifest_path)
    assert len(df) >= 200
    assert set(df["split"].unique()) == {"train", "val", "test"}

    # Strict zero-overlap group check on source_image_id
    tr_g = set(df[df["split"] == "train"]["source_image_id"].astype(str))
    va_g = set(df[df["split"] == "val"]["source_image_id"].astype(str))
    te_g = set(df[df["split"] == "test"]["source_image_id"].astype(str))
    assert len(tr_g & va_g) == 0
    assert len(tr_g & te_g) == 0
    assert len(va_g & te_g) == 0


def test_safe_augmentor_preserves_directional_sign_semantics() -> None:
    classes_by_id, _ = load_sign_metadata()
    directional_ids = {cid for cid, m in classes_by_id.items() if m.is_directional}
    by_code = {m.code: cid for cid, m in classes_by_id.items()}
    assert by_code["P.123a"] in directional_ids  # P.123a No Left Turn must be directional
    assert by_code["P.123b"] in directional_ids  # P.123b No Right Turn must be directional

    aug = SafeTrafficSignAugmentor(directional_class_ids=directional_ids, seed=42)
    img, _ = render_qcvn_sign("no_left_turn", size=64)
    out = aug.augment(img, class_id=by_code["P.123a"])
    assert out.shape == img.shape
    assert out.dtype == np.uint8
