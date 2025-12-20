# mlops-hw2

## Reproducibility / prerequisites (for the grader)

This repo intentionally does **not** commit large binary artifacts (`artifacts/`, `model_repository/*/1/model.onnx*`, `reports/`). The grader can reproduce everything by running the scripts below.

Prereqs:
- **Internet access**: HuggingFace model weights are downloaded on first run of Step‑1/2.
- **Python 3 + pip**.
- **PyTorch**: not pinned in `requirements.txt` (CPU/GPU installs differ). Install a compatible `torch` (and `torchvision` if your environment requires it for some models).
- **Docker**: required for Step‑3/4 (Triton + perf_analyzer).
- **Ports free**: default Triton ports `8000/8001/8002` must be available.
- **NGC / nvcr.io access**: pulling `nvcr.io/nvidia/tritonserver:*` images may require `docker login nvcr.io` (NGC). If images are already present locally, scripts can run without pulling (see `SKIP_PULL=1` in Step‑4).

Optional: pre-pull images once (recommended for the grader):

```bash
chmod +x scripts/pull_triton_images.sh
./scripts/pull_triton_images.sh
```

Minimal “run all steps on CPU” outline:

```bash
# Step-0: deps
python3 -m pip install -r requirements.txt

# Step-1: export ONNX for Triton (writes model_repository/vit_onnx/1/model.onnx*)
python3 scripts/step1_export_vit_onnx.py --batch 4 --device cpu --export-for-triton

# Step-3: start Triton
chmod +x scripts/run_triton_server.sh
./scripts/run_triton_server.sh

# Step-3: sanity check (in another terminal)
python3 scripts/sanity_check_triton.py --url http://localhost:8000 --model ensemble_vit --batch 2 --h 64 --w 96

# Step-4: perf_analyzer (in another terminal)
chmod +x scripts/run_step4_perf_analyzer.sh
./scripts/run_step4_perf_analyzer.sh
```

Step-by-step quick commands:

```bash
# Step-1: export + validate ONNX (PyTorch vs ONNXRuntime)
python3 scripts/step1_export_vit_onnx.py --batch 4 --device cpu

# Step-2: FLOPs + arithmetic intensity (ViT)
python3 scripts/step2_vit_profile_and_ai.py --device cpu --image-size 224

# Step-3: Triton (start server + sanity-check)
python3 scripts/step1_export_vit_onnx.py --batch 4 --device cpu --export-for-triton
./scripts/run_triton_server.sh
python3 scripts/sanity_check_triton.py --url http://localhost:8000 --model ensemble_vit --batch 2 --h 64 --w 96

# Step-4: perf_analyzer load test (writes reports/*.txt, *.csv, *_system.txt)
./scripts/run_step4_perf_analyzer.sh
```

## Step-1 (ViT -> ONNX)

Install deps:

```bash
python3 -m pip install -r requirements.txt
```

Export HF ViT to ONNX (with **dynamic batch axis**) and compare PyTorch vs ONNXRuntime outputs:

```bash
python3 scripts/step1_export_vit_onnx.py --batch 4 --device cpu
```

Result:
- ONNX artifact: `artifacts/vit_embed32.onnx`
- Input name: `PIXEL_VALUES` (FP32, shape `(B, 3, H, W)`)
- Output name: `EMBEDDINGS_32` (FP32, shape `(B, 32)`)

## Step-2 (Analysis: FLOPs + Arithmetic Intensity)

### 2.1 FLOPs (thop)

Run (ViT):

```bash
python3 scripts/step2_vit_profile_and_ai.py --device cpu --image-size 224
```

thop results (reported for **batch=1**; for other batch sizes FLOPs scale approximately linearly):

- **ViT wrapper** (`google/vit-base-patch16-224-in21k` + proj32):  
  MACs \(= 1.686 \cdot 10^{10}\) → **FLOPs \(\approx 2 \cdot MACs = 3.373 \cdot 10^{10}\)**, params \(= 8.626 \cdot 10^{7}\)
> Примечание: `thop` в большинстве случаев считает MACs. В отчёте я использую стандартное приближение **FLOPs ≈ 2×MACs** (умножение+сложение).

FLOPs scaling for the required batch sizes (scaled from the `batch=1` profile):

| Batch | MACs | FLOPs~ |
|---:|---:|---:|
| 4 | \(6.745 \cdot 10^{10}\) | \(1.349 \cdot 10^{11}\) |
| 32 | \(5.396 \cdot 10^{11}\) | \(1.079 \cdot 10^{12}\) |
| 128 | \(2.159 \cdot 10^{12}\) | \(4.317 \cdot 10^{12}\) |
| 512 | \(8.634 \cdot 10^{12}\) | \(1.727 \cdot 10^{13}\) |

### 2.2 Арифметическая интенсивность (FP32)

Определение: **AI = FLOPs / Bytes**, где Bytes — оценка объёма данных, “прогнанных через память” (упрощённо: чтение входов + чтение весов + запись выходов), FP32 ⇒ 4 байта на число.

#### ViT-Base: один Transformer block (N=197 токенов при 224×224 и patch16)

Ключевые операции, которые оценивались:
- QKV linear (hidden→3·hidden)
- attention score matmul \(QK^T\)
- attention apply matmul \(Attn·V\)
- output projection
- MLP (fc1 + fc2)

AI (FLOPs/byte) по batch:

| layer | B=4 | B=32 | B=128 | B=512 |
|---|---:|---:|---:|---:|
| qkv linear | 166.381 | 263.888 | 281.568 | 286.365 |
| attn scores (QK^T) | 19.397 | 19.397 | 19.397 | 19.397 |
| attn apply (AttnV) | 19.397 | 19.397 | 19.397 | 19.397 |
| out linear | 129.092 | 180.976 | 189.120 | 191.272 |
| mlp fc1 | 172.614 | 279.919 | 299.893 | 305.340 |
| mlp fc2 | 172.614 | 279.919 | 299.893 | 305.340 |

### 2.3 Roofline-оценка для Nvidia A10 (FP32)

Для грубой roofline-границы используем:
\[
AI_{threshold} = \\frac{Peak\\_FLOPs}{Memory\\_Bandwidth}
\]

Для **Nvidia A10** (FP32) ориентировочно:
- Peak FP32: **~31.2 TFLOPs**
- Memory bandwidth: **~600 GB/s**

Source (A10 specs):
- [NVIDIA A10 Tensor Core GPU product page](https://www.nvidia.com/en-us/data-center/products/a10-gpu/) (see “A10 Technical Specifications and Features” table)
- [NVIDIA A10 datasheet (PDF)](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf)

Тогда:
\[
AI_{threshold} \\approx \\frac{31.2\\cdot10^{12}}{600\\cdot10^{9}} \\approx 52\\ \\text{FLOPs/byte}
\]

Вывод:
- **Memory-bound** (AI < 52): в ViT блоке матмулы внимания **QK^T / AttnV** (AI ~ 19.4).
- **Compute-bound** (AI > 52): в ViT блоке основные `Linear` (QKV/out/MLP).
- Пограничные случаи: маленькие операции вне matmul/linear (нормализации, активации) часто оказываются “launch/overhead bound” на практике.

## Step-3 (Triton model_repository + preprocessing + ensemble + sanity-check)

We use Triton docker image: `nvcr.io/nvidia/tritonserver:25.08-py3`.

### 3.1 Model repository layout

`model_repository/` contains models for **ViT**:

- `preprocess_vit` (python backend): `RAW_IMAGE` (uint8 BHWC) → `PIXEL_VALUES` (fp32 BCHW, resized to 224×224, rescale 1/255, normalize mean/std=0.5)
- `vit_onnx` (onnxruntime backend): `PIXEL_VALUES` → `EMBEDDINGS_32`
- `ensemble_vit` (ensemble): chains preprocess → onnx model

### 3.2 Run Triton server (CPU is enough)

From repo root:

```bash
# 1) Export ONNX (Step-1), then prepare Triton repo files (copies ONNX + creates required symlinks for *.onnx.data)
python3 scripts/step1_export_vit_onnx.py --batch 4 --device cpu
python3 scripts/prepare_triton_repo.py
```

Alternatively, you can export **directly** into Triton model_repository (no prepare script needed):

```bash
python3 scripts/step1_export_vit_onnx.py --batch 4 --device cpu --export-for-triton
```

Start Triton (helper script):

```bash
chmod +x scripts/run_triton_server.sh
./scripts/run_triton_server.sh
```

Start Triton (manual command):

```bash
docker run --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:25.08-py3 \
  tritonserver --model-repository=/models
```

### 3.3 Sanity-check (Python)

In another terminal:

```bash
python3 scripts/sanity_check_triton.py --url http://localhost:8000 --model ensemble_vit --batch 2 --h 64 --w 96
```

## Step-4 (perf_analyzer load test)

We run `perf_analyzer` from the Triton SDK docker image against the running Triton server.

Quick run (script):

```bash
chmod +x scripts/run_step4_perf_analyzer.sh
./scripts/run_step4_perf_analyzer.sh
```

The script also saves **host CPU environment info** (CPU model/cores, RAM, OS, Docker) next to the perf results in `reports/*_system.txt`.

CPU note: `perf_analyzer` tries to *stabilize* metrics and may fail on noisy systems. The script defaults are tuned for CPU:
- `MEASUREMENT_INTERVAL_MS=30000`
- `STABILITY_PERCENTAGE=100`
- `MAX_TRIALS=20`
- `WARMUP_REQUEST_COUNT=50` (only when running a single concurrency value, or with `RUN_PER_CONCURRENCY=1`)

If stabilization still fails on your machine, the script retries once with more tolerant settings (and writes `_retry` report files).

Important: `perf_analyzer` does **not** support `--warmup-request-count` when running **multiple concurrency values in one run** (e.g. `--concurrency-range 1:4:1`).  
Our script will auto-disable warmup in that case, or you can run each concurrency separately:

```bash
RUN_PER_CONCURRENCY=1 ./scripts/run_step4_perf_analyzer.sh
```

If you have TLS/proxy issues pulling `nvcr.io` images, you can skip pulling (use local image):

```bash
SKIP_PULL=1 ./scripts/run_step4_perf_analyzer.sh
```

Command (batch=1, RAW_IMAGE=64×96×3, concurrency 1..4):

```bash
mkdir -p reports
docker run --rm --network host nvcr.io/nvidia/tritonserver:25.08-py3-sdk \
  perf_analyzer -m ensemble_vit -u localhost:8000 -i http \
  -b 1 --shape RAW_IMAGE:64,96,3 --input-data random \
  --measurement-interval 30000 --concurrency-range 1:4:1 --percentile 95 \
  -f reports/perf_analyzer_ensemble_vit_b1_c1-4.csv \
  | tee reports/perf_analyzer_ensemble_vit_b1_c1-4.txt
```

Results (example from `reports/perf_analyzer_ensemble_vit_b1_c1-4-1_20251220_203848.txt`):

| Concurrency | Throughput (infer/sec) | ~Images/sec | Client p95 latency (ms) |
|---:|---:|---:|---:|
| 1 | 5.509 | 5.509 | 211.412 |
| 2 | 6.518 | 6.518 | 328.813 |
| 3 | 6.453 | 6.453 | 600.985 |
| 4 | 6.601 | 6.601 | 659.115 |

Notes:
- `perf_analyzer` reports throughput as `infer/sec` (effectively **requests/sec**). For batch > 1, the effective **images/sec ≈ infer/sec × batch**.

Results (batch=2, example from `reports/perf_analyzer_ensemble_vit_b2_c1-4-1_20251220_231143.txt`):

| Concurrency | Throughput (infer/sec) | ~Images/sec | Client p95 latency (ms) |
|---:|---:|---:|---:|
| 1 | 5.703 | 11.407 | 410.842 |
| 2 | 6.333 | 12.666 | 666.292 |
| 3 | 6.463 | 12.925 | 1180.336 |
| 4 | 6.370 | 12.740 | 1333.606 |

Results (batch=4, example from `reports/perf_analyzer_ensemble_vit_b4_c1-4-1_20251220_220931.txt`):

| Concurrency | Throughput (infer/sec) | ~Images/sec | Client p95 latency (ms) |
|---:|---:|---:|---:|
| 1 | 4.815 | 19.258 | 1169.420 |
| 2 | 5.963 | 23.851 | 1524.385 |
| 3 | 6.148 | 24.591 | 2472.855 |
| 4 | 6.222 | 24.888 | 2714.139 |

Results (batch=8, example from `reports/perf_analyzer_ensemble_vit_b8_c1-4-1_20251220_221701.txt`):

| Concurrency | Throughput (infer/sec) | ~Images/sec | Client p95 latency (ms) |
|---:|---:|---:|---:|
| 1 | 5.259 | 42.072 | 1750.186 |
| 2 | 5.926 | 47.406 | 2949.447 |
| 3 | 5.852 | 46.813 | 4953.425 |
| 4 | 6.148 | 49.183 | 5472.030 |