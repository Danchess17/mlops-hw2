#!/usr/bin/env python3
"""
Prepare Triton `model_repository` binaries from Step-1 artifacts.

Why this exists:
- torch.onnx.export may write external weights into `*.onnx.data` and store that filename INSIDE the .onnx.
- Triton expects the model file to be named `model.onnx` inside `<model_name>/<version>/`.
- Therefore we copy/rename the files AND create a symlink with the original external-data filename.

This script makes Step-3 reproducible for a reviewer: they run Step-1 export, then run this script,
then Triton can start without manual file fiddling.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _safe_symlink(link_path: Path, target_rel: str) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(target_rel)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

def _get_onnx_external_locations(onnx_path: Path) -> set[str]:
    """
    Returns a set of external data 'location' filenames referenced by the ONNX.
    If the model is not using external data, returns an empty set.
    """
    import onnx

    # Important: do NOT load external data here. At preparation time we may have copied
    # the weights to `model.onnx.data` but not yet created symlinks for the original
    # referenced filenames, so `onnx.load()` would fail. We only need the metadata.
    try:
        model = onnx.load_model(str(onnx_path), load_external_data=False)
    except TypeError:
        # Fallback for older onnx versions (should be rare in this HW environment).
        model = onnx.load_model(str(onnx_path))
    locations: set[str] = set()
    for init in model.graph.initializer:
        # data_location: DEFAULT=0, EXTERNAL=1
        if getattr(init, "data_location", 0) != 1:
            continue
        for kv in init.external_data:
            if kv.key == "location" and kv.value:
                locations.add(kv.value)
    return locations


def prepare_onnx_model(
    *,
    artifacts_dir: Path,
    model_repo_dir: Path,
    repo_model_name: str,
    artifact_stem: str,
    version: int = 1,
) -> None:
    """
    Example:
      repo_model_name="vit_onnx"
      artifact_stem="vit_embed32"
    will copy:
      artifacts/vit_embed32.onnx      -> model_repository/vit_onnx/1/model.onnx
      artifacts/vit_embed32.onnx.data -> model_repository/vit_onnx/1/model.onnx.data (if exists)
    and create:
      model_repository/vit_onnx/1/vit_embed32.onnx.data -> model.onnx.data
    """
    src_onnx = artifacts_dir / f"{artifact_stem}.onnx"
    if not src_onnx.exists():
        raise FileNotFoundError(f"Missing ONNX artifact: {src_onnx}. Run Step-1 export first.")

    dst_dir = model_repo_dir / repo_model_name / str(version)
    dst_onnx = dst_dir / "model.onnx"
    _copy(src_onnx, dst_onnx)

    src_data = artifacts_dir / f"{artifact_stem}.onnx.data"
    if src_data.exists():
        dst_data = dst_dir / "model.onnx.data"
        _copy(src_data, dst_data)
        # Create symlinks for any external-data filenames referenced inside the ONNX.
        # This makes the preparation robust even if the ONNX was exported with a different base filename.
        for loc in _get_onnx_external_locations(dst_onnx):
            if loc == "model.onnx.data":
                continue
            _safe_symlink(dst_dir / loc, "model.onnx.data")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", default="artifacts", help="Directory with Step-1 exported ONNX files")
    p.add_argument("--model-repository", default="model_repository", help="Triton model repository directory")
    args = p.parse_args()

    artifacts = Path(args.artifacts)
    model_repo = Path(args.model_repository)

    prepare_onnx_model(
        artifacts_dir=artifacts,
        model_repo_dir=model_repo,
        repo_model_name="vit_onnx",
        artifact_stem="vit_embed32",
        version=1,
    )

    print("Prepared Triton model_repository binaries:")
    print(f"- {model_repo}/vit_onnx/1/model.onnx (+ optional .data)")


if __name__ == "__main__":
    main()


