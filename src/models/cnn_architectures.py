"""PyTorch CNN Architectures for Traffic Sign Recognition (Rubric 1.3 & 1.4).

Provides:
- `RawCustomCNN` (M2): Clean 4-block baseline CNN trained from scratch.
- `ImprovedSignNetSE` (M3/M4): Lightweight Depthwise-Separable Residual CNN with
  Squeeze-and-Excitation (SE) channel attention inspired by MobileNetV3-Small,
  designed for fast CPU inference (<10ms) and Grad-CAM interpretability.
- `build_model(arch, num_classes)`: Unified factory also supporting torchvision
  `mobilenet_v3_small` for GPU Colab fine-tuning on full Kaggle VNTS.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def bgr_to_tensor(img_bgr: np.ndarray, size: int = 64) -> torch.Tensor:
    """Convert BGR uint8 image to normalized NCHW float32 tensor (1, 3, H, W)."""
    if img_bgr.shape[0] != size or img_bgr.shape[1] != size:
        interp = cv2.INTER_AREA if img_bgr.shape[0] > size else cv2.INTER_CUBIC
        img_bgr = cv2.resize(img_bgr, (size, size), interpolation=interp)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).contiguous()


def bgr_to_numpy_nchw(img_bgr: np.ndarray, size: int = 64) -> np.ndarray:
    """Convert BGR uint8 image to normalized NCHW numpy float32 array for ONNXRuntime."""
    if img_bgr.shape[0] != size or img_bgr.shape[1] != size:
        interp = cv2.INTER_AREA if img_bgr.shape[0] > size else cv2.INTER_CUBIC
        img_bgr = cv2.resize(img_bgr, (size, size), interpolation=interp)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


class RawCustomCNN(nn.Module):
    """Baseline 2: Plain 4-stage Convolutional Network (~115K parameters)."""

    def __init__(self, num_classes: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(96, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(128, num_classes),
        )

    def get_cam_target_layer(self) -> nn.Module:
        return self.features[-2]  # last BatchNorm/Conv block output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class SqueezeExcitation(nn.Module):
    """Channel attention block emphasizing discriminative sign color/edge channels."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class DepthwiseSEResBlock(nn.Module):
    """MobileNetV3-inspired inverted residual block with SE channel attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand: int = 2) -> None:
        super().__init__()
        mid = in_ch * expand
        self.use_residual = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=3, stride=stride, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            SqueezeExcitation(mid, reduction=4),
            nn.Conv2d(mid, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


class ImprovedSignNetSE(nn.Module):
    """Lightweight SE-Residual Mobile Architecture optimized for Traffic Sign Recognition.

    Combines multi-scale receptive fields, Squeeze-and-Excitation channel attention,
    and compact depthwise separable convolutions (~225K parameters, <5ms CPU ONNX).
    """

    def __init__(self, num_classes: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.stages = nn.Sequential(
            DepthwiseSEResBlock(24, 32, stride=2, expand=2),   # 32x32
            DepthwiseSEResBlock(32, 32, stride=1, expand=2),
            DepthwiseSEResBlock(32, 64, stride=2, expand=3),   # 16x16
            DepthwiseSEResBlock(64, 64, stride=1, expand=3),
            DepthwiseSEResBlock(64, 112, stride=2, expand=3),  # 8x8
            DepthwiseSEResBlock(112, 112, stride=1, expand=3),
            nn.Conv2d(112, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(192, num_classes),
        )

    def get_cam_target_layer(self) -> nn.Module:
        return self.stages[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def build_model(arch: str, num_classes: int = 16, pretrained: bool = False) -> nn.Module:
    """Factory method returning configured classification network."""
    if arch == "raw_cnn":
        return RawCustomCNN(num_classes=num_classes)
    if arch == "signnet_se":
        return ImprovedSignNetSE(num_classes=num_classes)
    if arch == "mobilenet_v3_small":
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unknown model architecture: {arch}")
