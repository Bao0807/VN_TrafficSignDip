"""Step 03: Train all 4 models (M1 HOG+SVM, M2 Raw CNN, M3 Raw SignNet-SE, M4 Proposed) + ONNX.

Designed to run smoothly on CPU locally (fast convergence) AND scales cleanly on
GPU when passing `--backbone mobilenet_v3_small` on Google Colab with Kaggle VNTS.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, load_sign_metadata, resolve_project_path
from src.data.augmentation import SafeTrafficSignAugmentor
from src.dip.adaptive_pipeline import AdaptiveDIPPipeline, DIPOptions
from src.models.calibration import fit_temperature_scaling, save_calibration
from src.models.classical_hog_svm import ClassicalHOGSVMClassifier
from src.models.cnn_architectures import bgr_to_tensor, build_model
from src.models.onnx_exporter import export_and_verify_onnx


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TrafficSignTorchDataset(Dataset):
    """In-memory Traffic Sign dataset with optional Adaptive DIP & Safe Augmentation."""

    def __init__(
        self,
        images_bgr: list[np.ndarray],
        labels: list[int],
        image_size: int = 64,
        dip_pipeline: AdaptiveDIPPipeline | None = None,
        dip_options: DIPOptions | None = None,
        augmentor: SafeTrafficSignAugmentor | None = None,
        is_train: bool = False,
    ) -> None:
        self.images_bgr = images_bgr
        self.labels = labels
        self.image_size = image_size
        self.dip_pipeline = dip_pipeline
        self.dip_options = dip_options
        self.augmentor = augmentor
        self.is_train = is_train

        # Precompute DIP on validation/clean data when augmentation is off for faster epochs
        self._cached: list[np.ndarray] | None = None
        if not self.is_train and self.dip_pipeline is not None:
            self._cached = [
                self.dip_pipeline.run(im, options=self.dip_options, return_intermediates=False).processed_bgr
                for im in self.images_bgr
            ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        label = int(self.labels[idx])
        if self._cached is not None:
            img = self._cached[idx]
        else:
            img = self.images_bgr[idx]
            if self.is_train and self.augmentor is not None:
                img = self.augmentor.augment(img, class_id=label)
            if self.dip_pipeline is not None:
                img = self.dip_pipeline.run(img, options=self.dip_options, return_intermediates=False).processed_bgr
        tensor = bgr_to_tensor(img, size=self.image_size).squeeze(0)
        return tensor, label


def _seed_dataloader_worker(worker_id: int) -> None:
    """Ensure every forked DataLoader worker gets an independent NumPy/Python RNG stream."""
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    base_seed = int(worker_info.seed) % (2**32 - 1)
    random.seed(base_seed)
    np.random.seed(base_seed)
    ds = worker_info.dataset
    if hasattr(ds, "augmentor") and ds.augmentor is not None:
        ds.augmentor.rng = np.random.default_rng(base_seed + worker_id)


def train_pytorch_model(
    arch: str,
    num_classes: int,
    train_ds: Dataset,
    val_ds: Dataset,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    class_weights: torch.Tensor | None,
    device: str,
    pretrained: bool = False,
    seed: int = 42,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a PyTorch model with CosineAnnealingLR and keep best validation checkpoint."""
    set_seed(seed)
    model = build_model(arch, num_classes=num_classes, pretrained=pretrained).to(device)
    workers = 2 if (os.name != "nt" and device == "cuda") else 0
    pin_mem = device == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_mem,
        worker_init_fn=_seed_dataloader_worker if workers > 0 else None,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin_mem)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None,
        label_smoothing=label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_acc = -1.0
    best_state: dict[str, Any] | None = None
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            tr_n += len(yb)
        scheduler.step()

        model.eval()
        va_loss_sum, va_correct, va_n = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += float(loss.item()) * len(yb)
                va_correct += int((logits.argmax(dim=1) == yb).sum().item())
                va_n += len(yb)

        tr_loss = tr_loss_sum / max(tr_n, 1)
        va_loss = va_loss_sum / max(va_n, 1)
        va_acc = va_correct / max(va_n, 1) * 100.0
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 2))

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [{arch}] Epoch {ep:02d}/{epochs:02d} | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | val_acc={va_acc:.2f}%")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu").eval()
    train_sec = round(time.perf_counter() - t0, 2)
    num_params = sum(p.numel() for p in model.parameters())
    return model, {
        "best_val_acc": round(best_val_acc, 2),
        "train_seconds": train_sec,
        "num_params": num_params,
        "history": history,
    }


def _load_split_images(processed_dir: Path, df: pd.DataFrame, split: str) -> tuple[list[np.ndarray], list[int]]:
    sub = df[df["split"] == split]
    imgs, labels = [], []
    for _, row in sub.iterrows():
        im = cv2.imread(str(processed_dir / row["filepath"]))
        if im is not None:
            imgs.append(im)
            labels.append(int(row["class_id"]))
    return imgs, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M1-M4 Traffic Sign Recognition models.")
    parser.add_argument(
        "--backbone",
        choices=["signnet_se", "mobilenet_v3_small"],
        default="signnet_se",
        help="Proposed/M3 deep architecture (`mobilenet_v3_small` recommended on Colab GPU).",
    )
    parser.add_argument("--image-size", type=int, default=None, help="Override input resolution from pipeline_config.yaml.")
    parser.add_argument("--epochs-scale", type=float, default=1.0, help="Scale epochs for quick smoke tests.")
    args = parser.parse_args()

    cfg = load_config()
    classes_by_id, _ = load_sign_metadata()
    num_classes = len(classes_by_id)
    seed = int(cfg["project"]["seed"])
    image_size = int(args.image_size) if args.image_size else int(cfg["project"]["image_size"])
    set_seed(seed)

    processed_dir = resolve_project_path(cfg["paths"]["processed_data_dir"])
    models_dir = resolve_project_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_project_path(cfg["paths"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[03_train_all_models] Device: {device} | Classes: {num_classes} | Image Size: {image_size}")

    df = pd.read_csv(processed_dir / "manifest.csv")
    train_imgs, train_y = _load_split_images(processed_dir, df, "train")
    val_imgs, val_y = _load_split_images(processed_dir, df, "val")
    print(f"Loaded splits -> train={len(train_y)}, val={len(val_y)}")

    # Compute dampened inverse-frequency class weights (prevents gradient explosion on high imbalance ratios)
    deep_cfg = cfg["models"]["deep"]
    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    raw_inv = np.sum(counts) / np.maximum(counts * num_classes, 1.0)
    cw_power = float(deep_cfg.get("class_weight_power", 0.35))
    cw_clip = deep_cfg.get("class_weight_clip", [0.5, 4.0])
    dampened = np.power(np.maximum(raw_inv, 1e-6), cw_power)
    dampened = dampened / max(float(np.mean(dampened)), 1e-6)
    dampened = np.clip(dampened, float(cw_clip[0]), float(cw_clip[1]))
    class_weights_t = torch.tensor(dampened, dtype=torch.float32)
    print(f"Class weights (power={cw_power}, clip={cw_clip}) -> min={dampened.min():.2f}, max={dampened.max():.2f}")

    directional_ids = {cid for cid, meta in classes_by_id.items() if meta.is_directional}
    print(f"Direction-Aware Safe Augmentation -> protecting {len(directional_ids)}/{num_classes} directional classes from horizontal flip")
    augmentor = SafeTrafficSignAugmentor(directional_class_ids=directional_ids, seed=seed)
    dip = AdaptiveDIPPipeline(cfg.get("dip", {}))
    dip_opts = DIPOptions(target_size=image_size)

    training_summary: dict[str, Any] = {
        "device": device,
        "backbone": args.backbone,
        "image_size": image_size,
        "num_classes": num_classes,
    }

    # --- M1: Classical Baseline (HOG + HSV Color Histogram + RBF-SVM) ---
    print("\n=== Training M1 (Baseline 1: Classical HOG + HSV ColorHist + SVM) ===")
    t0 = time.perf_counter()
    hog_cfg = cfg["models"]["hog_svm"]
    m1_size = int(hog_cfg.get("image_size", 64))
    m1 = ClassicalHOGSVMClassifier(
        image_size=m1_size,
        orientations=int(hog_cfg["orientations"]),
        pixels_per_cell=tuple(hog_cfg["pixels_per_cell"]),
        cells_per_block=tuple(hog_cfg["cells_per_block"]),
        hsv_hist_bins=tuple(hog_cfg["hsv_hist_bins"]),
        svm_c=float(hog_cfg["svm_c"]),
        svm_gamma=hog_cfg["svm_gamma"],
        random_state=seed,
    )
    m1.fit(train_imgs, train_y, num_classes=num_classes)
    m1_val_preds, _ = m1.predict_batch(val_imgs)
    m1_val_acc = float(np.mean(m1_val_preds == np.asarray(val_y))) * 100.0
    m1.save(models_dir / "baseline_m1_hog_svm.joblib")
    training_summary["m1_hog_svm"] = {
        "best_val_acc": round(m1_val_acc, 2),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    print(f"  [M1 HOG+SVM] val_acc={m1_val_acc:.2f}% | saved baseline_m1_hog_svm.joblib")

    bs = int(deep_cfg["batch_size"])
    lr = float(deep_cfg["learning_rate"])
    lr_pretrained = float(deep_cfg.get("learning_rate_pretrained", lr))
    wd = float(deep_cfg["weight_decay"])
    use_pretrained = args.backbone == "mobilenet_v3_small"
    lr_deep = lr_pretrained if use_pretrained else lr

    # --- M2: Baseline 2 (Raw Custom CNN — No DIP, No Augmentation, Plain CE) ---
    print("\n=== Training M2 (Baseline 2: Raw Custom CNN — No DIP / No Aug) ===")
    ep_m2 = max(4, int(round(int(deep_cfg["epochs_raw_cnn"]) * args.epochs_scale)))
    m2_model, m2_info = train_pytorch_model(
        arch="raw_cnn",
        num_classes=num_classes,
        train_ds=TrafficSignTorchDataset(train_imgs, train_y, image_size=image_size, is_train=True),
        val_ds=TrafficSignTorchDataset(val_imgs, val_y, image_size=image_size, is_train=False),
        epochs=ep_m2,
        batch_size=bs,
        lr=lr,
        weight_decay=wd,
        label_smoothing=0.0,
        class_weights=None,
        device=device,
        seed=seed,
    )
    m2_info["image_size"] = image_size
    torch.save({"arch": "raw_cnn", "image_size": image_size, "state_dict": m2_model.state_dict(), "meta": m2_info}, models_dir / "baseline_m2_raw_cnn.pt")
    training_summary["m2_raw_cnn"] = m2_info

    # --- M3: Baseline 3 (Raw Deeper SE/MobileNet — No DIP, No Safe Aug) ---
    print(f"\n=== Training M3 (Baseline 3: Raw {args.backbone} — No DIP / No Safe Aug) ===")
    ep_m3 = max(4, int(round(int(deep_cfg["epochs_pretrained_raw"]) * args.epochs_scale)))
    m3_model, m3_info = train_pytorch_model(
        arch=args.backbone,
        num_classes=num_classes,
        train_ds=TrafficSignTorchDataset(train_imgs, train_y, image_size=image_size, is_train=True),
        val_ds=TrafficSignTorchDataset(val_imgs, val_y, image_size=image_size, is_train=False),
        epochs=ep_m3,
        batch_size=bs,
        lr=lr_deep,
        weight_decay=wd,
        label_smoothing=0.0,
        class_weights=None,
        device=device,
        pretrained=use_pretrained,
        seed=seed + 1,
    )
    m3_info["image_size"] = image_size
    torch.save({"arch": args.backbone, "image_size": image_size, "state_dict": m3_model.state_dict(), "meta": m3_info}, models_dir / "baseline_m3_raw_signnet.pt")
    training_summary["m3_raw_signnet"] = m3_info

    # --- M4: Proposed Method (Adaptive DIP + Safe Augmentation + Dampened Class-Weighted LS + MobileNetV3/SE) ---
    print(f"\n=== Training M4 (PROPOSED: Adaptive DIP + Safe Aug + Dampened Weighted Loss + {args.backbone}) ===")
    ep_m4 = max(6, int(round(int(deep_cfg["epochs_proposed"]) * args.epochs_scale)))
    m4_val_ds = TrafficSignTorchDataset(
        val_imgs,
        val_y,
        image_size=image_size,
        dip_pipeline=dip,
        dip_options=dip_opts,
        is_train=False,
    )
    m4_model, m4_info = train_pytorch_model(
        arch=args.backbone,
        num_classes=num_classes,
        train_ds=TrafficSignTorchDataset(
            train_imgs,
            train_y,
            image_size=image_size,
            dip_pipeline=dip,
            dip_options=dip_opts,
            augmentor=augmentor,
            is_train=True,
        ),
        val_ds=m4_val_ds,
        epochs=ep_m4,
        batch_size=bs,
        lr=lr_deep,
        weight_decay=wd,
        label_smoothing=float(deep_cfg["label_smoothing"]),
        class_weights=class_weights_t if bool(deep_cfg["use_class_weights"]) else None,
        device=device,
        pretrained=use_pretrained,
        seed=seed + 2,
    )
    m4_info["image_size"] = image_size
    torch.save({"arch": args.backbone, "image_size": image_size, "state_dict": m4_model.state_dict(), "meta": m4_info}, models_dir / "proposed_m4.pt")

    # Fit Post-hoc Temperature Scaling on held-out Validation logits (zero test leakage)
    m4_model.eval()
    val_loader_cal = DataLoader(m4_val_ds, batch_size=bs, shuffle=False, num_workers=0)
    all_val_logits, all_val_labels = [], []
    with torch.no_grad():
        for xb, yb in val_loader_cal:
            all_val_logits.append(m4_model(xb).cpu().numpy())
            all_val_labels.append(yb.numpy())
    cal_report = fit_temperature_scaling(
        np.concatenate(all_val_logits, axis=0),
        np.concatenate(all_val_labels, axis=0),
    )
    save_calibration(cal_report, models_dir / "calibration_m4.json")
    m4_info["calibration"] = cal_report
    print(f"  [Calibration M4] {json.dumps(cal_report)}")

    # Export Proposed M4 to ONNX & verify parity on CPU
    onnx_report = export_and_verify_onnx(
        m4_model, models_dir / "proposed_m4.onnx", input_size=image_size
    )
    m4_info["onnx_export"] = onnx_report
    training_summary["m4_proposed"] = m4_info
    print(f"  [ONNX Export] {json.dumps(onnx_report)}")

    with (metrics_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2, ensure_ascii=False)
    print("\n[03_train_all_models] All 4 models trained & verified successfully!")


if __name__ == "__main__":
    main()
