"""Publication-Ready 300-DPI Academic Report Charts (Rubric 2.1, 2.3, 2.4, 2.5, 3.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import SignClassMeta

# Academic Swiss-clean palette (accessible, high contrast, print-friendly)
COLOR_BLUE = "#2563EB"
COLOR_RED = "#DC2626"
COLOR_AMBER = "#D97706"
COLOR_EMERALD = "#059669"
COLOR_SLATE = "#475569"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def plot_dataset_distribution(eda: dict[str, Any], out_path: Path) -> None:
    """Fig 1: Class distribution stacked by Train / Val / Test splits (scales cleanly to 49+ classes)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(eda["per_class"], key=lambda r: r["total"], reverse=True)
    n_cls = len(rows)
    labels = []
    for r in rows:
        name = str(r.get("name_vi", r.get("slug", "")))
        short_name = (name[:26] + "…") if len(name) > 27 else name
        labels.append(f"{r['code']} · {short_name}" if short_name != r["code"] else str(r["code"]))

    tr = np.array([r["train"] for r in rows])
    va = np.array([r["val"] for r in rows])
    te = np.array([r["test"] for r in rows])
    y = np.arange(n_cls)

    fig_h = max(6.4, 0.27 * n_cls + 1.4)
    tick_fs = 7.6 if n_cls > 24 else 8.5
    fig, ax = plt.subplots(figsize=(11.5, fig_h))
    ax.barh(y, tr, color=COLOR_BLUE, label="Train (70%)")
    ax.barh(y, va, left=tr, color=COLOR_AMBER, label="Validation (15%)")
    ax.barh(y, te, left=tr + va, color=COLOR_EMERALD, label="Test (15%)")

    max_total = int(np.max(tr + va + te)) if n_cls else 1
    offset = max(0.8, max_total * 0.008)
    for i, total in enumerate(tr + va + te):
        ax.text(total + offset, i, f"{int(total)}", va="center", fontsize=tick_fs, color="#1E293B", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=tick_fs)
    ax.set_xlim(0, max_total * 1.12)
    ax.invert_yaxis()
    ax.set_xlabel("Số lượng mẫu biển báo (crops)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Phân bố {n_cls} lớp dữ liệu VNTS (Tổng: {eda['total_samples']} mẫu | Imbalance: {eda['imbalance_ratio']}x | Leak-Free: {eda['data_leakage_check']['leak_free']})",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_dip_before_after_grid(
    samples: list[tuple[str, dict[str, np.ndarray]]],
    out_path: Path,
) -> None:
    """Fig 2: Visual matrix of DIP pipeline stages (Before/After) for Rubric 1.2."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        ("01_original", "1. Ảnh đầu vào"),
        ("02_enhanced_clahe_denoise", "2. Bilateral + CLAHE (L)"),
        ("03_fft_spectrum", "3. Phổ 2D-FFT (Lec 04)"),
        ("04_hsv_morphology_mask", "4. HSV + Morphology"),
        ("06_hog_vis", "5. Đặc trưng HOG"),
    ]
    n_rows = len(samples)
    n_cols = len(cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.0, 2.55 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (row_title, stages) in enumerate(samples):
        for c, (key, col_title) in enumerate(cols):
            ax = axes[r, c]
            img = stages.get(key)
            if img is not None:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_title, fontsize=9.5, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(row_title, fontsize=9, fontweight="bold", rotation=90, labelpad=8)

    fig.suptitle(
        "Minh họa ảnh trung gian qua các bước Tiền xử lý & Trích đặc trưng Xử lý ảnh (Rubric 1.2)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_model_comparison(
    model_summary: dict[str, dict[str, Any]],
    out_path: Path,
    has_independent_real_world: bool = True,
) -> None:
    """Fig 3: Quantitative comparison across M1 (Classical), M2, M3, and M4 (Proposed)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(model_summary.keys())
    labels = [model_summary[k]["label"] for k in keys]
    test_acc = [model_summary[k]["test"]["accuracy"] for k in keys]
    test_f1 = [model_summary[k]["test"]["macro_f1"] for k in keys]
    if has_independent_real_world:
        third_vals = [model_summary[k]["real_world"]["macro_f1"] for k in keys]
        third_label = "Real-World Cross-Domain F1 (%)"
    else:
        third_vals = [model_summary[k]["test"]["top3_accuracy"] for k in keys]
        third_label = "Test Top-3 Accuracy (%)"
    stress_avg = [model_summary[k]["stress_avg_f1"] for k in keys]

    x = np.arange(len(labels))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.4, 5.8))
    b1 = ax.bar(x - 1.5 * w, test_acc, w, label="Test Accuracy (%)", color=COLOR_SLATE)
    b2 = ax.bar(x - 0.5 * w, test_f1, w, label="Test Macro-F1 (%)", color=COLOR_BLUE)
    b3 = ax.bar(x + 0.5 * w, third_vals, w, label=third_label, color=COLOR_AMBER)
    b4 = ax.bar(x + 1.5 * w, stress_avg, w, label="Stress-Test Avg F1 (%)", color=COLOR_EMERALD)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Điểm số (%)", fontsize=10, fontweight="bold")
    ax.set_title(
        "So sánh hiệu năng giữa Baseline truyền thống, CNN gốc và Phương pháp đề xuất (Rubric 2.4)",
        fontsize=11.5,
        fontweight="bold",
        pad=32,
    )
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    classes_by_id: dict[int, SignClassMeta],
    title: str,
    out_path: Path,
) -> None:
    """Fig 4: Normalized Confusion Matrix with QCVN codes (scales cleanly for 16-49+ classes)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_arr / row_sums * 100.0
    tick_labels = [classes_by_id[i].code for i in sorted(classes_by_id.keys())]
    n_cls = len(tick_labels)

    if n_cls > 24:
        fig_w, fig_h = 15.0, 13.5
        annot_fs, tick_fs = 5.8, 7.2
    else:
        fig_w, fig_h = 9.5, 8.2
        annot_fs, tick_fs = 7.5, 8.5

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        cbar_kws={"label": "Tỷ lệ phân loại đúng (%)"},
        linewidths=0.35,
        linecolor="#E2E8F0",
        ax=ax,
        annot_kws={"size": annot_fs},
    )
    ax.set_xlabel("Nhãn dự đoán (Predicted QCVN Code)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Nhãn thực tế (Ground Truth QCVN Code)", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=tick_fs)
    plt.yticks(rotation=0, fontsize=tick_fs)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_robustness_curves(
    stress_results: dict[str, dict[str, dict[str, float]]],
    model_labels: dict[str, str],
    out_path: Path,
) -> None:
    """Fig 5: Robustness degradation curves across 5 stress scenarios (Rubric 2.5)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scenarios = [
        ("low_light", "Thiếu sáng (Low Light)"),
        ("gaussian_noise", "Nhiễu Gaussian"),
        ("salt_pepper", "Nhiễu Muối tiêu"),
        ("motion_blur", "Mờ chuyển động"),
        ("low_resolution", "Độ phân giải thấp"),
    ]
    severities = ["Clean", "Mức 1 (Vừa)", "Mức 2 (Nặng)"]
    palette = {
        "m1_hog_svm": (COLOR_SLATE, "--", "o"),
        "m2_raw_cnn": (COLOR_RED, "-.", "s"),
        "m3_raw_signnet": (COLOR_AMBER, ":", "^"),
        "m4_proposed": (COLOR_EMERALD, "-", "D"),
    }

    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.9), sharey=True)
    for idx, (sc_key, sc_title) in enumerate(scenarios):
        ax = axes[idx]
        for m_key, m_name in model_labels.items():
            if m_key not in stress_results:
                continue
            vals = [
                stress_results[m_key].get("clean", 0.0),
                stress_results[m_key].get(f"{sc_key}_s1", 0.0),
                stress_results[m_key].get(f"{sc_key}_s2", 0.0),
            ]
            col, ls, mk = palette.get(m_key, (COLOR_BLUE, "-", "o"))
            lw = 2.6 if m_key == "m4_proposed" else 1.7
            ax.plot(severities, vals, label=m_name, color=col, linestyle=ls, marker=mk, linewidth=lw)
        ax.set_title(sc_title, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.grid(True)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        if idx == 0:
            ax.set_ylabel("Macro-F1 (%)", fontsize=10, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=8.8)
    fig.suptitle(
        "Đánh giá độ bền vững (Stress Test) qua 5 kịch bản suy giảm chất lượng ảnh (Rubric 2.5)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.11, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_ablation_study(ablation_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Fig 6: Ablation study bar chart quantifying contribution of each component."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [r["variant"] for r in ablation_rows]
    clean_f1 = [r["clean_macro_f1"] for r in ablation_rows]
    stress_f1 = [r["stress_macro_f1"] for r in ablation_rows]
    y = np.arange(len(names))
    h = 0.35

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    b1 = ax.barh(y - h / 2, clean_f1, h, label="Clean Test Macro-F1 (%)", color=COLOR_BLUE)
    b2 = ax.barh(y + h / 2, stress_f1, h, label="Harsh Stress-Test Macro-F1 (%)", color=COLOR_EMERALD)

    for bars in (b1, b2):
        for bar in bars:
            w_val = bar.get_width()
            ax.text(w_val + 0.8, bar.get_y() + bar.get_height() / 2.0, f"{w_val:.1f}%", va="center", fontsize=8.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Macro-F1 (%)", fontsize=10, fontweight="bold")
    ax.set_title("Thí nghiệm loại bỏ từng thành phần — Ablation Study (Rubric 2.5)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_gradcam_grid(
    correct_cases: list[dict[str, Any]],
    error_cases: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 7: Qualitative True vs False predictions paired with Grad-CAM (Rubric 2.3)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cols = 4
    rows = [
        ("ĐÚNG (True Positives)\nẢnh gốc & Grad-CAM", correct_cases[:n_cols], COLOR_EMERALD),
        ("SAI / KHÓ (Failure Cases)\nẢnh gốc & Grad-CAM", error_cases[:n_cols], COLOR_RED),
    ]
    fig, axes = plt.subplots(2, n_cols, figsize=(13.0, 6.2))
    for r, (section_title, cases, col) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c < len(cases):
                item = cases[c]
                side_by_side = np.hstack([item["img_bgr"], item["gradcam_bgr"]])
                ax.imshow(cv2.cvtColor(side_by_side, cv2.COLOR_BGR2RGB))
                ax.set_title(
                    f"GT: {item['gt_code']} | Pred: {item['pred_code']} ({item['conf']*100:.0f}%)",
                    fontsize=8.5,
                    fontweight="bold",
                    color=col,
                )
                for spine in ax.spines.values():
                    spine.set_edgecolor(col)
                    spine.set_linewidth(1.5)
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel(section_title, fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "Phân tích định tính kết quả Đúng / Sai kèm Bản đồ chú ý Grad-CAM (Rubric 2.3)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
