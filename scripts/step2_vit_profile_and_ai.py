#!/usr/bin/env python3
"""
Step-2 (ViT only):
- FLOPs/params via thop for ViT wrapper
- Arithmetic intensity table for ONE ViT-Base transformer block for batch 4/32/128/512
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from pathlib import Path

# Allow running as `python scripts/step2_vit_profile_and_ai.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Disable TF path inside transformers (some envs have broken TF/protobuf).
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import argparse
import numpy as np
import torch

FP32_BYTES = 4


@dataclass(frozen=True)
class BatchSweep:
    batches: tuple[int, ...] = (4, 32, 128, 512)


def _bytes_fp32(numel: float) -> float:
    return float(numel) * FP32_BYTES


def ai_linear(batch: int, in_features: int, out_features: int) -> dict[str, float]:
    """
    GEMM: [B, in] x [out, in]^T -> [B, out]
    FLOPs: 2 * B * in * out
    Bytes: read X + read W + write Y
    """
    flops = 2.0 * batch * in_features * out_features
    bytes_moved = _bytes_fp32(batch * in_features + in_features * out_features + batch * out_features)
    return {"FLOPs": flops, "Bytes": bytes_moved, "AI_FLOPs_per_byte": flops / bytes_moved}


def ai_matmul(batch: int, m: int, k: int, n: int) -> dict[str, float]:
    """
    Batched matmul: [B, m, k] x [B, k, n] -> [B, m, n]
    FLOPs: 2 * B * m * k * n
    Bytes: read A + read B + write C
    """
    flops = 2.0 * batch * m * k * n
    bytes_moved = _bytes_fp32(batch * m * k + batch * k * n + batch * m * n)
    return {"FLOPs": flops, "Bytes": bytes_moved, "AI_FLOPs_per_byte": flops / bytes_moved}


def vit_block_ai_table(batches: tuple[int, ...], image_size: int = 224, patch: int = 16) -> list[dict[str, object]]:
    """
    Arithmetic intensity for ONE ViT-Base transformer block (approx), using:
      - hidden=768, heads=12, head_dim=64, mlp_dim=3072
      - sequence length N = (H/patch)*(W/patch) + 1 (CLS)

    We focus on dominant FLOPs:
      - QKV projection: 3 * Linear(hidden->hidden)
      - attention score matmul: Q x K^T
      - attention apply matmul: Attn x V
      - output projection: Linear(hidden->hidden)
      - MLP: Linear(hidden->mlp) + Linear(mlp->hidden)
    """
    hidden = 768
    heads = 12
    head_dim = hidden // heads
    mlp = 3072
    n = (image_size // patch) * (image_size // patch) + 1

    rows: list[dict[str, object]] = []
    for b in batches:
        qkv = ai_linear(batch=b * n, in_features=hidden, out_features=3 * hidden)
        out_proj = ai_linear(batch=b * n, in_features=hidden, out_features=hidden)

        attn_scores = ai_matmul(batch=b * heads, m=n, k=head_dim, n=n)
        attn_apply = ai_matmul(batch=b * heads, m=n, k=n, n=head_dim)

        mlp_fc1 = ai_linear(batch=b * n, in_features=hidden, out_features=mlp)
        mlp_fc2 = ai_linear(batch=b * n, in_features=mlp, out_features=hidden)

        def _row(name: str, d: dict[str, float]) -> dict[str, object]:
            return {
                "layer": name,
                "batch": b,
                "AI_FLOPs_per_byte": d["AI_FLOPs_per_byte"],
                "FLOPs_G": d["FLOPs"] / 1e9,
                "Bytes_GB": d["Bytes"] / 1e9,
                "N_tokens": n,
            }

        rows.extend(
            [
                _row("vit_block_qkv_linear(hidden->3*hidden)", qkv),
                _row("vit_block_attn_scores(QK^T)", attn_scores),
                _row("vit_block_attn_apply(AttnV)", attn_apply),
                _row("vit_block_out_linear(hidden->hidden)", out_proj),
                _row("vit_block_mlp_fc1(hidden->mlp)", mlp_fc1),
                _row("vit_block_mlp_fc2(mlp->hidden)", mlp_fc2),
            ]
        )
    return rows


def thop_profile_vit(device: str = "cpu", batch: int = 1, image_size: int = 224) -> tuple[float, float]:
    from thop import profile
    from transformers import AutoModel
    from scripts.step1_export_vit_onnx import ViTEmbed32Wrapper

    base = AutoModel.from_pretrained("google/vit-base-patch16-224-in21k").to(device)
    model = ViTEmbed32Wrapper(base).to(device).eval()
    x = torch.randn(batch, 3, image_size, image_size, device=device, dtype=torch.float32)
    macs, params = profile(model, inputs=(x,), verbose=False)
    return float(macs), float(params)


def print_table(rows: list[dict[str, object]], float_cols: tuple[str, ...] = ("AI_FLOPs_per_byte", "FLOPs_G", "Bytes_GB")) -> None:
    # Minimal pretty-print without external deps.
    cols = list(rows[0].keys()) if rows else []
    widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    for c in float_cols:
        if c in widths:
            widths[c] = max(widths[c], 14)

    def fmt(v: object, c: str) -> str:
        if c in float_cols and isinstance(v, (float, np.floating)):
            return f"{float(v):.3f}"
        return str(v)

    header = " | ".join(c.ljust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    print(header)
    print(sep)
    for r in rows:
        print(" | ".join(fmt(r.get(c, ""), c).ljust(widths[c]) for c in cols))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args()

    sweep = BatchSweep()

    vit_macs, vit_params = thop_profile_vit(device=args.device, batch=1, image_size=args.image_size)
    print("=== thop (ViT, batch=1) ===")
    print(f"vit: MACs={vit_macs:.3e}  FLOPs~={2*vit_macs:.3e}  params={vit_params:.3e}")
    print()

    # FLOPs/MACs scale ~linearly with batch for a fixed-shape model.
    # We report the requested batch sizes explicitly by scaling from the batch=1 profile.
    print("=== thop (ViT, scaled from batch=1) ===")
    print("batch | MACs        | FLOPs~")
    print("------+-------------+-------------")
    for b in sweep.batches:
        macs_b = vit_macs * b
        flops_b = 2 * macs_b
        print(f"{str(b).rjust(5)} | {macs_b:11.3e} | {flops_b:11.3e}")
    print()

    print("=== Arithmetic intensity: ViT-Base one transformer block (approx) ===")
    vit_rows = vit_block_ai_table(sweep.batches, image_size=args.image_size, patch=16)
    print_table(vit_rows)


if __name__ == "__main__":
    main()



