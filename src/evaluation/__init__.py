"""Evaluation metrics, FPS benchmarking, and 300-DPI IEEE report chart generators."""

from .metrics import benchmark_latency_fps, compute_classification_metrics, compute_roi_iou_dice
from .report_charts import (
    plot_ablation_study,
    plot_confusion_matrix,
    plot_dataset_distribution,
    plot_dip_before_after_grid,
    plot_model_comparison,
    plot_qualitative_gradcam_grid,
    plot_robustness_curves,
)

__all__ = [
    "benchmark_latency_fps",
    "compute_classification_metrics",
    "compute_roi_iou_dice",
    "plot_ablation_study",
    "plot_confusion_matrix",
    "plot_dataset_distribution",
    "plot_dip_before_after_grid",
    "plot_model_comparison",
    "plot_qualitative_gradcam_grid",
    "plot_robustness_curves",
]
