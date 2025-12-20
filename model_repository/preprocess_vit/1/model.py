import numpy as np
import triton_python_backend_utils as pb_utils


def _resize_bilinear_hwc_fp32(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """
    Bilinear resize for float32 HWC image using pure numpy.
    """
    in_h, in_w, c = img.shape
    if c != 3:
        raise ValueError(f"Expected HWC with 3 channels, got {img.shape}")
    if in_h == out_h and in_w == out_w:
        return img

    y = np.linspace(0, in_h - 1, out_h, dtype=np.float32)
    x = np.linspace(0, in_w - 1, out_w, dtype=np.float32)

    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y - y0).reshape(out_h, 1, 1)  # (H,1,1)
    wx = (x - x0).reshape(1, out_w, 1)  # (1,W,1)

    Ia = img[y0][:, x0]  # (H,W,3)
    Ib = img[y0][:, x1]
    Ic = img[y1][:, x0]
    Id = img[y1][:, x1]

    wa = (1.0 - wy) * (1.0 - wx)
    wb = (1.0 - wy) * wx
    wc = wy * (1.0 - wx)
    wd = wy * wx

    return Ia * wa + Ib * wb + Ic * wc + Id * wd


class TritonPythonModel:
    """
    RAW_IMAGE (UINT8): [B, H, W, 3] in 0..255
      -> PIXEL_VALUES (FP32): [B, 3, 224, 224] normalized to 0..1

    For ViT we fix the model input resolution (224x224). This preprocessor
    accepts any H/W and resizes to 224x224.

    HuggingFace-compatible defaults for ViTImageProcessor:
    - resize: 224x224 (bilinear)
    - rescale: 1/255
    - normalize: mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]
    """

    def initialize(self, args):
        self.out_h = 224
        self.out_w = 224
        self.mean = np.asarray([0.5, 0.5, 0.5], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray([0.5, 0.5, 0.5], dtype=np.float32).reshape(1, 1, 3)

    def execute(self, requests):
        responses = []
        for request in requests:
            raw = pb_utils.get_input_tensor_by_name(request, "RAW_IMAGE").as_numpy()

            # Ensure batched input
            if raw.ndim == 3:
                raw = raw[None, ...]

            if raw.ndim != 4 or raw.shape[-1] != 3:
                raise ValueError(f"Expected RAW_IMAGE with shape [B,H,W,3], got {raw.shape}")

            b = raw.shape[0]
            out = np.empty((b, 3, self.out_h, self.out_w), dtype=np.float32)
            for i in range(b):
                img = raw[i]
                x = img.astype(np.float32) / 255.0  # rescale to [0,1]
                x = _resize_bilinear_hwc_fp32(x, self.out_h, self.out_w)
                x = (x - self.mean) / self.std  # normalize to roughly [-1,1]
                x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
                out[i] = x

            out_t = pb_utils.Tensor("PIXEL_VALUES", out)
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_t]))
        return responses


