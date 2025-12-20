This directory is a Triton `--model-repository`.

Models included (Step-3, **ViT only**):
- `preprocess_vit`: Python backend preprocessing (`RAW_IMAGE` uint8 BHWC -> `PIXEL_VALUES` fp32 BCHW, resized to 224x224, rescaled, normalized)
- `vit_onnx`: ONNXRuntime backend model (`PIXEL_VALUES` -> `EMBEDDINGS_32`)
- `ensemble_vit`: Ensemble chaining preprocess_vit -> vit_onnx



