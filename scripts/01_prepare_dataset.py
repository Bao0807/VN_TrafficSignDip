"""Step 01: Prepare dataset (QCVN Benchmark, Kaggle VNTS YOLO, or Cropped Folder) + EDA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_project_path
from src.data.dataset_builder import (
    build_dataset_from_folder,
    build_dataset_from_yolo,
    build_qcvn_benchmark_dataset,
)
from src.evaluation.report_charts import plot_dataset_distribution


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Vietnamese Traffic Sign dataset & EDA.")
    parser.add_argument(
        "--source",
        choices=["qcvn_benchmark", "yolo", "folder"],
        default="qcvn_benchmark",
        help="Input source mode (use `yolo` for Kaggle maitam/vietnamese-traffic-signs).",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Path to raw YOLO or cropped folder dataset (required for yolo/folder modes).",
    )
    args = parser.parse_args()

    cfg = load_config()
    processed_dir = resolve_project_path(cfg["paths"]["processed_data_dir"])
    real_world_dir = resolve_project_path(cfg["paths"]["real_world_dir"])
    figures_dir = resolve_project_path(cfg["paths"]["figures_dir"])
    ds_cfg = cfg["dataset"]
    seed = int(cfg["project"]["seed"])

    print(f"[01_prepare_dataset] Mode: {args.source}")
    if args.source == "qcvn_benchmark":
        eda = build_qcvn_benchmark_dataset(
            processed_dir=processed_dir,
            real_world_dir=real_world_dir,
            base_scenes_per_class=int(ds_cfg["synthetic_scenes_per_class"]),
            real_world_per_class=int(ds_cfg["real_world_samples_per_class"]),
            crop_padding_ratio=float(ds_cfg["crop_padding_ratio"]),
            seed=seed,
        )
    elif args.source == "yolo":
        raw_dir = Path(args.raw_dir) if args.raw_dir else resolve_project_path(cfg["paths"]["raw_data_dir"])
        eda = build_dataset_from_yolo(
            raw_yolo_dir=raw_dir,
            processed_dir=processed_dir,
            min_crop_size=int(ds_cfg["min_crop_size"]),
            crop_padding_ratio=float(ds_cfg["crop_padding_ratio"]),
            seed=seed,
        )
    else:
        raw_dir = Path(args.raw_dir) if args.raw_dir else resolve_project_path(cfg["paths"]["raw_data_dir"])
        eda = build_dataset_from_folder(
            raw_folder_dir=raw_dir,
            processed_dir=processed_dir,
            min_crop_size=int(ds_cfg["min_crop_size"]),
            seed=seed,
        )

    fig_path = figures_dir / "fig01_dataset_class_distribution.png"
    plot_dataset_distribution(eda, fig_path)

    print(json.dumps(
        {
            "total_samples": eda["total_samples"],
            "num_classes": eda["num_classes"],
            "split_counts": eda["split_counts"],
            "leak_free": eda["data_leakage_check"]["leak_free"],
            "imbalance_ratio": eda["imbalance_ratio"],
            "real_world_samples": eda.get("real_world_samples", 0),
            "figure_saved": str(fig_path),
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
