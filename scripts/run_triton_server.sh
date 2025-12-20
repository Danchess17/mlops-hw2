#!/usr/bin/env bash
set -euo pipefail

# Step-3 helper: start Triton server with our model_repository mounted.
#
# Defaults:
# - CPU mode (no --gpus)
# - foreground + auto-remove (--rm)
# - maps ports 8000/8001/8002
#
# Environment overrides:
#   IMAGE=nvcr.io/nvidia/tritonserver:25.08-py3
#   MODEL_REPOSITORY=/abs/path/to/model_repository
#   HTTP_PORT=8000 GRPC_PORT=8001 METRICS_PORT=8002
#   NAME=hw2-triton
#   GPU=0|1               # if 1 -> add --gpus all
#   DETACH=0|1            # if 1 -> run -d (keeps container after exit)
#   STOP_EXISTING=0|1     # if 1 and container NAME exists -> stop+remove it first
#   RUN_AS_USER=0|1       # if 1 -> run container as current uid:gid (avoids root-owned __pycache__)
#
# Examples:
#   ./scripts/run_triton_server.sh
#   GPU=1 ./scripts/run_triton_server.sh
#   DETACH=1 ./scripts/run_triton_server.sh

IMAGE="${IMAGE:-nvcr.io/nvidia/tritonserver:25.08-py3}"
MODEL_REPOSITORY="${MODEL_REPOSITORY:-$(pwd)/model_repository}"
HTTP_PORT="${HTTP_PORT:-8000}"
GRPC_PORT="${GRPC_PORT:-8001}"
METRICS_PORT="${METRICS_PORT:-8002}"
NAME="${NAME:-hw2-triton}"
GPU="${GPU:-0}"
DETACH="${DETACH:-0}"
STOP_EXISTING="${STOP_EXISTING:-0}"
RUN_AS_USER="${RUN_AS_USER:-1}"
SKIP_PULL="${SKIP_PULL:-0}"

if [[ ! -d "${MODEL_REPOSITORY}" ]]; then
  echo "ERROR: MODEL_REPOSITORY does not exist: ${MODEL_REPOSITORY}" >&2
  exit 1
fi

if [[ "${SKIP_PULL}" == "1" ]]; then
  echo "Skipping docker pull (SKIP_PULL=1). Using local image if present: ${IMAGE}"
else
  if docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "Triton image already present locally: ${IMAGE} (skipping pull)"
  else
    echo "Pulling Triton image: ${IMAGE}"
    docker pull "${IMAGE}"
  fi
fi

existing_id="$(docker ps -aq --filter "name=^${NAME}$" | head -n 1 || true)"
if [[ -n "${existing_id}" ]]; then
  if [[ "${STOP_EXISTING}" == "1" ]]; then
    echo "Stopping existing container ${NAME} (${existing_id})..."
    docker stop "${existing_id}" >/dev/null || true
    docker rm "${existing_id}" >/dev/null || true
  else
    echo "ERROR: container named '${NAME}' already exists (${existing_id})." >&2
    echo "Set STOP_EXISTING=1 to stop+remove it automatically." >&2
    exit 1
  fi
fi

args=(docker run)

if [[ "${DETACH}" == "1" ]]; then
  args+=(-d --name "${NAME}")
else
  args+=(--rm --name "${NAME}")
fi

args+=(
  -p "${HTTP_PORT}:8000"
  -p "${GRPC_PORT}:8001"
  -p "${METRICS_PORT}:8002"
  -v "${MODEL_REPOSITORY}:/models"
)

if [[ "${RUN_AS_USER}" == "1" ]]; then
  args+=(--user "$(id -u):$(id -g)")
fi

if [[ "${GPU}" == "1" ]]; then
  args+=(--gpus all)
fi

args+=(
  "${IMAGE}"
  tritonserver --model-repository=/models
)

echo "Running: ${args[*]}"
exec "${args[@]}"


