"""Export PyTorch models to ONNX and verify numerical parity on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


def export_and_verify_onnx(
    model: nn.Module,
    onnx_path: Path,
    input_size: int = 64,
    opset_version: int = 17,
) -> dict[str, float | str]:
    """Export trained model to ONNX and verify max absolute diff vs PyTorch."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    with torch.no_grad():
        torch_out = model_cpu(dummy).numpy()

    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch_size")}},
            external_data=False,
        )
    except Exception:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": dummy.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "onnx_path": str(onnx_path),
        "max_abs_diff": round(max_abs_diff, 7),
        "size_mb": round(size_mb, 3),
        "verified": max_abs_diff < 1e-3,
    }
