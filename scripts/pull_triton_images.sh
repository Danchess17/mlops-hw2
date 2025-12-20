#!/usr/bin/env bash
set -euo pipefail

# Convenience script: pre-pull Triton images used in Step-3 and Step-4.
#
# Usage:
#   ./scripts/pull_triton_images.sh
#
# Environment overrides:
#   SERVER_IMAGE=nvcr.io/nvidia/tritonserver:25.08-py3
#   SDK_IMAGE=nvcr.io/nvidia/tritonserver:25.08-py3-sdk
#
# Notes:
# - Some environments require: docker login nvcr.io

SERVER_IMAGE="${SERVER_IMAGE:-nvcr.io/nvidia/tritonserver:25.08-py3}"
SDK_IMAGE="${SDK_IMAGE:-nvcr.io/nvidia/tritonserver:25.08-py3-sdk}"

echo "Pulling Triton server image: ${SERVER_IMAGE}"
docker pull "${SERVER_IMAGE}"

echo
echo "Pulling Triton SDK image (perf_analyzer): ${SDK_IMAGE}"
docker pull "${SDK_IMAGE}"

echo
echo "Done. Images are now available locally."


