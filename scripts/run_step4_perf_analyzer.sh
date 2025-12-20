#!/usr/bin/env bash
set -euo pipefail

# Step-4 helper: run perf_analyzer against a running Triton server.
#
# Defaults are chosen to match the README example and our current model contract:
# - model: ensemble_vit
# - input: RAW_IMAGE uint8 with shape [B,H,W,3], so perf_analyzer shape excludes batch: H,W,3
#
# Usage examples:
#   ./scripts/run_step4_perf_analyzer.sh
#   MODEL=ensemble_vit URL=localhost:8000 ./scripts/run_step4_perf_analyzer.sh
#   BATCH=1 CONCURRENCY_RANGE=1:8:1 ./scripts/run_step4_perf_analyzer.sh
#
# Requirements:
# - Triton server must already be running and reachable at http://$URL
# - Docker must be installed

MODEL="${MODEL:-ensemble_vit}"
URL="${URL:-localhost:8000}"
PROTOCOL="${PROTOCOL:-http}"
BATCH="${BATCH:-1}"
SHAPE="${SHAPE:-RAW_IMAGE:64,96,3}"
CONCURRENCY_RANGE="${CONCURRENCY_RANGE:-1:4:1}"
MEASUREMENT_INTERVAL_MS="${MEASUREMENT_INTERVAL_MS:-30000}"
STABILITY_PERCENTAGE="${STABILITY_PERCENTAGE:-100}"
MAX_TRIALS="${MAX_TRIALS:-20}"
WARMUP_REQUEST_COUNT="${WARMUP_REQUEST_COUNT:-50}"
PERCENTILE="${PERCENTILE:-95}"
MEASUREMENT_MODE="${MEASUREMENT_MODE:-time_windows}" # or: count_windows
MEASUREMENT_REQUEST_COUNT="${MEASUREMENT_REQUEST_COUNT:-0}" # used only for count_windows mode
RUN_PER_CONCURRENCY="${RUN_PER_CONCURRENCY:-0}" # if 1 and range is start:end:step -> run each concurrency separately (allows warmup)

# If perf_analyzer can't stabilize, we retry once with more tolerant settings.
FALLBACK_STABILITY_PERCENTAGE="${FALLBACK_STABILITY_PERCENTAGE:-300}"
FALLBACK_MAX_TRIALS="${FALLBACK_MAX_TRIALS:-30}"
FALLBACK_MEASUREMENT_MODE="${FALLBACK_MEASUREMENT_MODE:-count_windows}"
FALLBACK_MEASUREMENT_REQUEST_COUNT="${FALLBACK_MEASUREMENT_REQUEST_COUNT:-200}"

SDK_IMAGE="${SDK_IMAGE:-nvcr.io/nvidia/tritonserver:25.08-py3-sdk}"
REPORTS_DIR="${REPORTS_DIR:-reports}"
SKIP_PULL="${SKIP_PULL:-0}"

mkdir -p "${REPORTS_DIR}"

ts="$(date +%Y%m%d_%H%M%S)"
base="${REPORTS_DIR}/perf_analyzer_${MODEL}_b${BATCH}_c${CONCURRENCY_RANGE//:/-}_${ts}"
csv="${base}.csv"
txt="${base}.txt"
sysinfo="${base}_system.txt"

# Capture host environment (CPU, memory, OS, docker) next to the perf reports
if [[ -f "$(dirname "$0")/collect_system_info.sh" ]]; then
  bash "$(dirname "$0")/collect_system_info.sh" "${sysinfo}" >/dev/null || true
fi

if command -v curl >/dev/null 2>&1; then
  echo "Checking Triton readiness at http://${URL}/v2/health/ready ..."
  curl -sf "http://${URL}/v2/health/ready" >/dev/null
  echo "OK"
else
  echo "WARN: curl not found; skipping readiness check"
fi

if [[ "${SKIP_PULL}" == "1" ]]; then
  echo "Skipping docker pull (SKIP_PULL=1). Using local image if present: ${SDK_IMAGE}"
else
  if docker image inspect "${SDK_IMAGE}" >/dev/null 2>&1; then
    echo "SDK image already present locally: ${SDK_IMAGE} (skipping pull)"
  else
    echo "Pulling SDK image: ${SDK_IMAGE}"
    docker pull "${SDK_IMAGE}" >/dev/null
  fi
fi

echo "Running perf_analyzer..."
set -x

run_one() {
  local concurrency_range="$1"
  local out_csv="$2"
  local out_txt="$3"

  docker run --rm --network host "${SDK_IMAGE}" \
    perf_analyzer -m "${MODEL}" -u "${URL}" -i "${PROTOCOL}" \
    -b "${BATCH}" --shape "${SHAPE}" --input-data random \
    --measurement-mode "${MEASUREMENT_MODE}" \
    $( [[ "${MEASUREMENT_MODE}" == "count_windows" && "${MEASUREMENT_REQUEST_COUNT}" != "0" ]] && echo "--measurement-request-count ${MEASUREMENT_REQUEST_COUNT}" ) \
    --measurement-interval "${MEASUREMENT_INTERVAL_MS}" \
    --concurrency-range "${concurrency_range}" \
    --stability-percentage "${STABILITY_PERCENTAGE}" \
    --max-trials "${MAX_TRIALS}" \
    $( [[ "${WARMUP_REQUEST_COUNT}" != "0" ]] && echo "--warmup-request-count ${WARMUP_REQUEST_COUNT}" ) \
    --percentile "${PERCENTILE}" \
    -f "${out_csv}" \
    | tee "${out_txt}"
}

run_with_fallback() {
  local concurrency_range="$1"
  local out_csv="$2"
  local out_txt="$3"

  set +e
  run_one "${concurrency_range}" "${out_csv}" "${out_txt}"
  local rc=$?
  set -e

  if [[ "${rc}" -eq 0 ]]; then
    return 0
  fi

  echo "WARN: perf_analyzer failed (rc=${rc}). Retrying with more tolerant stabilization settings..." >&2

  local prev_stability="${STABILITY_PERCENTAGE}"
  local prev_trials="${MAX_TRIALS}"
  local prev_mode="${MEASUREMENT_MODE}"
  local prev_reqcount="${MEASUREMENT_REQUEST_COUNT}"

  STABILITY_PERCENTAGE="${FALLBACK_STABILITY_PERCENTAGE}"
  MAX_TRIALS="${FALLBACK_MAX_TRIALS}"
  MEASUREMENT_MODE="${FALLBACK_MEASUREMENT_MODE}"
  MEASUREMENT_REQUEST_COUNT="${FALLBACK_MEASUREMENT_REQUEST_COUNT}"

  local retry_csv="${out_csv%.csv}_retry.csv"
  local retry_txt="${out_txt%.txt}_retry.txt"

  set +e
  run_one "${concurrency_range}" "${retry_csv}" "${retry_txt}"
  rc=$?
  set -e

  # Restore originals for any later calls
  STABILITY_PERCENTAGE="${prev_stability}"
  MAX_TRIALS="${prev_trials}"
  MEASUREMENT_MODE="${prev_mode}"
  MEASUREMENT_REQUEST_COUNT="${prev_reqcount}"

  return "${rc}"
}

# Parse concurrency range start:end:step (end/step may be omitted)
IFS=':' read -r cr_start cr_end cr_step <<<"${CONCURRENCY_RANGE}"
cr_end="${cr_end:-}"
cr_step="${cr_step:-1}"
is_single="0"
if [[ -z "${cr_end}" ]] || [[ "${cr_end}" == "${cr_start}" ]]; then
  is_single="1"
fi

if [[ "${RUN_PER_CONCURRENCY}" == "1" && "${is_single}" == "0" ]]; then
  c="${cr_start}"
  while [[ "${c}" -le "${cr_end}" ]]; do
    base_c="${REPORTS_DIR}/perf_analyzer_${MODEL}_b${BATCH}_c${c}_${ts}"
    csv_c="${base_c}.csv"
    txt_c="${base_c}.txt"
    sysinfo_c="${base_c}_system.txt"

    if [[ -f "$(dirname "$0")/collect_system_info.sh" ]]; then
      bash "$(dirname "$0")/collect_system_info.sh" "${sysinfo_c}" >/dev/null || true
    fi

    run_with_fallback "${c}" "${csv_c}" "${txt_c}"
    c=$((c + cr_step))
  done
else
  # perf_analyzer limitation: warmup-request-count doesn't work with multiple concurrency values in one run
  if [[ "${is_single}" == "0" && "${WARMUP_REQUEST_COUNT}" != "0" ]]; then
    echo "NOTE: perf_analyzer does not support --warmup-request-count with multiple concurrency values in one run." >&2
    echo "      Disabling warmup (set RUN_PER_CONCURRENCY=1 to run each concurrency separately with warmup)." >&2
    WARMUP_REQUEST_COUNT="0"
  fi
  run_with_fallback "${CONCURRENCY_RANGE}" "${csv}" "${txt}"
fi
set +x

echo
echo "Saved reports:"
if [[ "${RUN_PER_CONCURRENCY}" == "1" && "${is_single}" == "0" ]]; then
  echo "  - ${REPORTS_DIR}/perf_analyzer_${MODEL}_b${BATCH}_c*_${ts}.txt"
  echo "  - ${REPORTS_DIR}/perf_analyzer_${MODEL}_b${BATCH}_c*_${ts}.csv"
  echo "  - ${REPORTS_DIR}/perf_analyzer_${MODEL}_b${BATCH}_c*_${ts}_system.txt"
else
  echo "  - ${txt}"
  echo "  - ${csv}"
  if [[ -f "${sysinfo}" ]]; then
    echo "  - ${sysinfo}"
  fi
fi



