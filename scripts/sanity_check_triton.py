#!/usr/bin/env python3
"""
Sanity-check Triton (Step-3):
- checks server readiness
- calls ensemble model with a synthetic uint8 image batch (BHWC)
- prints output shape and a few numbers

We use Triton's HTTP/JSON v2 API via `requests` to avoid extra client deps.
"""

from __future__ import annotations

import argparse

import numpy as np
import requests


def check_ready(base_url: str) -> None:
    r = requests.get(f"{base_url}/v2/health/ready", timeout=5)
    r.raise_for_status()


def infer_ensemble(base_url: str, model_name: str, raw_image: np.ndarray) -> np.ndarray:
    if raw_image.dtype != np.uint8:
        raise ValueError("raw_image must be uint8")
    if raw_image.ndim != 4 or raw_image.shape[-1] != 3:
        raise ValueError(f"expected raw_image shape [B,H,W,3], got {raw_image.shape}")

    b, h, w, c = raw_image.shape
    payload = {
        "inputs": [
            {
                "name": "RAW_IMAGE",
                "shape": [b, h, w, c],
                "datatype": "UINT8",
                "data": raw_image.reshape(-1).tolist(),
            }
        ],
        "outputs": [{"name": "EMBEDDINGS_32"}],
    }
    r = requests.post(f"{base_url}/v2/models/{model_name}/infer", json=payload, timeout=60)
    r.raise_for_status()
    out0 = r.json()["outputs"][0]
    data = np.asarray(out0["data"], dtype=np.float32)
    return data.reshape(b, 32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000", help="Triton HTTP endpoint base URL")
    p.add_argument("--model", default="ensemble_vit", help="Ensemble model name in Triton")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--h", type=int, default=64)
    p.add_argument("--w", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    raw = rng.integers(0, 256, size=(args.batch, args.h, args.w, 3), dtype=np.uint8)

    check_ready(args.url)
    out = infer_ensemble(args.url, args.model, raw)

    print(f"Triton URL: {args.url}")
    print(f"Model: {args.model}")
    print(f"Input RAW_IMAGE: shape={raw.shape}, dtype={raw.dtype}")
    print(f"Output EMBEDDINGS_32: shape={out.shape}, dtype={out.dtype}")
    print("First row (first 8 vals):", out[0, :8].tolist())


if __name__ == "__main__":
    main()


