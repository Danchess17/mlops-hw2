#!/usr/bin/env bash
set -euo pipefail

# Collect host system info to make perf_analyzer results reproducible.
#
# Usage:
#   ./scripts/collect_system_info.sh [OUT_FILE]
#
# If OUT_FILE is omitted, writes to: reports/system_info_<timestamp>.txt

OUT_FILE="${1:-}"
if [[ -z "${OUT_FILE}" ]]; then
  mkdir -p reports
  OUT_FILE="reports/system_info_$(date +%Y%m%d_%H%M%S).txt"
else
  mkdir -p "$(dirname "${OUT_FILE}")"
fi

{
  echo "timestamp: $(date -Is)"
  echo "cwd: $(pwd)"
  echo

  echo "## OS / kernel"
  echo "uname: $(uname -a)"
  if command -v lsb_release >/dev/null 2>&1; then
    echo "lsb_release: $(lsb_release -ds)"
  elif [[ -f /etc/os-release ]]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    echo "os-release: ${PRETTY_NAME:-unknown}"
  fi
  echo

  echo "## CPU"
  if command -v lscpu >/dev/null 2>&1; then
    lscpu
  else
    echo "lscpu: not found"
    grep -m 1 -E 'model name|Hardware' /proc/cpuinfo || true
  fi
  echo

  echo "## Memory"
  if command -v free >/dev/null 2>&1; then
    free -h
  else
    echo "free: not found"
  fi
  echo

  echo "## Docker"
  if command -v docker >/dev/null 2>&1; then
    docker --version || true
    docker info 2>/dev/null | sed -n '1,80p' || true
  else
    echo "docker: not found"
  fi
  echo

  echo "## Python (host)"
  if command -v python3 >/dev/null 2>&1; then
    python3 --version || true
  else
    echo "python3: not found"
  fi
} >"${OUT_FILE}"

echo "Saved system info: ${OUT_FILE}"


