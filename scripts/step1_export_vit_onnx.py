#!/usr/bin/env python3
"""
Step-1: HuggingFace ViT -> ONNX export (dynamo=True) with dynamic batch axis.

What it does:
- downloads a pretrained ViT from HF
- wraps it into a torch.nn.Module with an extra projection layer to (B, 32)
- exports to ONNX with meaningful input/output names in CAPS
- runs a quick numeric sanity check: torch vs onnxruntime on identical inputs
"""

from __future__ import annotations

import os
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ExportConfig:
    model_id: str
    onnx_path: Path
    batch: int
    image_size: int
    opset: int
    device: str
    seed: int
    export_for_triton: bool
    triton_model_repository: Path
    triton_model_name: str
    triton_model_version: int


class ViTEmbed32Wrapper(nn.Module):
    """
    Wrapper around HF ViTModel that returns a (B, 32) embedding.

    Forward signature is intentionally simple and stable for ONNX:
      forward(PIXEL_VALUES: FloatTensor[B,3,H,W]) -> EMBEDDINGS_32: FloatTensor[B,32]
    """

    def __init__(self, vit_model: nn.Module):
        super().__init__()
        self.vit = vit_model
        hidden = int(self.vit.config.hidden_size)
        self.proj_32 = nn.Linear(hidden, 32)

    def forward(self, PIXEL_VALUES: torch.Tensor) -> torch.Tensor:  # noqa: N803 (CAPS are required by HW)
        outputs = self.vit(pixel_values=PIXEL_VALUES, return_dict=True)
        # Use CLS token embedding: (B, seq_len, hidden) -> (B, hidden)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        emb32 = self.proj_32(cls_emb)
        return emb32


def build_synthetic_inputs(cfg: ExportConfig) -> torch.Tensor:
    # ViT expects FP32 pixel_values normalized in a typical pipeline, but for Step-1
    # we only need shape/dtype correctness + deterministic compare.
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    pixel_values = torch.randn(
        cfg.batch,
        3,
        cfg.image_size,
        cfg.image_size,
        dtype=torch.float32,
        generator=g,
    )
    return pixel_values.to(cfg.device)


def export_onnx(model: nn.Module, pixel_values: torch.Tensor, cfg: ExportConfig) -> None:
    cfg.onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (pixel_values,),
            str(cfg.onnx_path),
            dynamo=True,
            opset_version=cfg.opset,
            input_names=["PIXEL_VALUES"],
            output_names=["EMBEDDINGS_32"],
            dynamic_axes={
                "PIXEL_VALUES": {0: "BATCH"},
                "EMBEDDINGS_32": {0: "BATCH"},
            },
        )


def run_torch(model: nn.Module, pixel_values: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = model(pixel_values)
    return out.detach().cpu().numpy()


def run_onnxruntime(onnx_path: Path, pixel_values: torch.Tensor) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    inputs = {"PIXEL_VALUES": pixel_values.detach().cpu().numpy()}
    (out,) = sess.run(["EMBEDDINGS_32"], inputs)
    return out


def compare_outputs(torch_out: np.ndarray, ort_out: np.ndarray) -> dict[str, float]:
    abs_diff = np.abs(torch_out - ort_out)
    denom = np.maximum(np.abs(torch_out), 1e-8)
    rel_diff = abs_diff / denom
    return {
        "mean_abs_diff": float(abs_diff.mean()),
        "max_abs_diff": float(abs_diff.max()),
        "p99_abs_diff": float(np.quantile(abs_diff, 0.99)),
        "mean_rel_diff": float(rel_diff.mean()),
        "max_rel_diff": float(rel_diff.max()),
    }


def parse_args() -> ExportConfig:
    p = argparse.ArgumentParser(
        description=(
            "Step-1: export a pretrained HuggingFace ViT to ONNX (dynamo=True) with dynamic batch axis,\n"
            "and validate numerics vs onnxruntime on the same synthetic inputs."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Export to artifacts/ (default) and compare torch vs onnxruntime\n"
            "  python3 scripts/step1_export_vit_onnx.py --batch 4 --device cpu\n"
            "\n"
            "  # Export directly into Triton model_repository (no prepare script / symlinks needed)\n"
            "  python3 scripts/step1_export_vit_onnx.py --export-for-triton --batch 4 --device cpu\n"
            "\n"
            "  # Export to a custom path\n"
            "  python3 scripts/step1_export_vit_onnx.py --onnx-path artifacts/my_vit.onnx\n"
            "\n"
            "  # Try another HF ViT checkpoint\n"
            "  python3 scripts/step1_export_vit_onnx.py --model-id google/vit-base-patch16-224\n"
            "\n"
            "Notes:\n"
            "  - --batch controls the synthetic input batch used for export and validation.\n"
            "  - The exported ONNX keeps the batch axis dynamic.\n"
            "  - With --export-for-triton the ONNX is written to:\n"
            "      <triton-model-repository>/<triton-model-name>/<triton-model-version>/model.onnx\n"
        ),
    )
    p.add_argument(
        "--model-id",
        default="google/vit-base-patch16-224-in21k",
        help="HuggingFace model id for ViTModel",
    )
    p.add_argument(
        "--onnx-path",
        default="artifacts/vit_embed32.onnx",
        help="Where to write the exported ONNX model (ignored if --export-for-triton is set).",
    )
    p.add_argument(
        "--export-for-triton",
        action="store_true",
        help=(
            "If set, export directly into Triton model_repository as "
            "model_repository/<triton-model-name>/<triton-model-version>/model.onnx "
            "(and model.onnx.data if external weights are used)."
        ),
    )
    p.add_argument(
        "--triton-model-repository",
        default="model_repository",
        help="Triton model_repository root (used with --export-for-triton).",
    )
    p.add_argument(
        "--triton-model-name",
        default="vit_onnx",
        help="Triton model name directory (used with --export-for-triton).",
    )
    p.add_argument(
        "--triton-model-version",
        type=int,
        default=1,
        help="Triton model version directory (used with --export-for-triton).",
    )
    p.add_argument("--batch", type=int, default=4, help="Synthetic batch size used for export/check")
    p.add_argument("--image-size", type=int, default=224, help="Synthetic image H=W")
    # Torch 2.9+ ONNX exporter has best support for newer opsets; avoid version-conversion warnings.
    p.add_argument("--opset", type=int, default=18, help="ONNX opset version")
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for PyTorch forward during export/check (ONNXRuntime check runs on CPU).",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed for synthetic inputs")
    a = p.parse_args()
    return ExportConfig(
        model_id=a.model_id,
        onnx_path=Path(a.onnx_path),
        batch=a.batch,
        image_size=a.image_size,
        opset=a.opset,
        device=a.device,
        seed=a.seed,
        export_for_triton=bool(a.export_for_triton),
        triton_model_repository=Path(a.triton_model_repository),
        triton_model_name=str(a.triton_model_name),
        triton_model_version=int(a.triton_model_version),
    )


def main() -> None:
    cfg = parse_args()

    # Some environments have TensorFlow installed; `transformers` may try to import it.
    # If TF is present but incompatible (often due to protobuf version mismatches),
    # it can break the import. We don't need TF here, so disable it explicitly.
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("USE_TF", "0")

    from transformers import AutoModel

    vit = AutoModel.from_pretrained(cfg.model_id)
    model = ViTEmbed32Wrapper(vit).to(cfg.device)

    pixel_values = build_synthetic_inputs(cfg)

    # Optionally export directly into Triton's model repository to avoid external-data filename mismatches.
    if cfg.export_for_triton:
        triton_onnx_path = (
            cfg.triton_model_repository / cfg.triton_model_name / str(cfg.triton_model_version) / "model.onnx"
        )
        cfg = ExportConfig(
            model_id=cfg.model_id,
            onnx_path=triton_onnx_path,
            batch=cfg.batch,
            image_size=cfg.image_size,
            opset=cfg.opset,
            device=cfg.device,
            seed=cfg.seed,
            export_for_triton=cfg.export_for_triton,
            triton_model_repository=cfg.triton_model_repository,
            triton_model_name=cfg.triton_model_name,
            triton_model_version=cfg.triton_model_version,
        )

    export_onnx(model, pixel_values, cfg)

    torch_out = run_torch(model, pixel_values)
    ort_out = run_onnxruntime(cfg.onnx_path, pixel_values)

    metrics = compare_outputs(torch_out, ort_out)

    print(f"ONNX saved to: {cfg.onnx_path}")
    print(f"torch_out shape: {torch_out.shape}, dtype: {torch_out.dtype}")
    print(f"ort_out   shape: {ort_out.shape}, dtype: {ort_out.dtype}")
    for k, v in metrics.items():
        print(f"{k}: {v:.6e}")


if __name__ == "__main__":
    main()


