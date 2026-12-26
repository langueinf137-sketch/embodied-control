#!/usr/bin/env bash
# Serial build for Phase 1 Side Track Container: emb-jepa-lewm:cu124
# Strictly enforces HC-4: docker build -> docker builder prune -af
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEWM_REPO="/scratch/embodied/repos/le-wm"

echo "[build_jepa] Verifying lucas-maes/le-wm repository..."
if [ ! -d "${LEWM_REPO}/.git" ]; then
  echo "[build_jepa] ERROR: ${LEWM_REPO} not found. Clone lucas-maes/le-wm first." >&2
  exit 1
fi
echo "[build_jepa] le-wm HEAD: $(git -C "${LEWM_REPO}" rev-parse HEAD)"

echo "[build_jepa] Building emb-jepa-lewm:cu124..."
BUILD_ARGS=()
if [[ -n "${BASE_IMAGE:-}" ]]; then BUILD_ARGS+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}"); fi
if [[ -n "${PIP_INDEX_URL:-}" ]]; then BUILD_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}"); fi
if [[ -n "${HF_ENDPOINT:-}" ]]; then BUILD_ARGS+=(--build-arg "HF_ENDPOINT=${HF_ENDPOINT}"); fi
if [[ -n "${APT_MIRROR:-}" ]]; then BUILD_ARGS+=(--build-arg "APT_MIRROR=${APT_MIRROR}"); fi
docker build --network=host "${BUILD_ARGS[@]}" -f "${SCRIPT_DIR}/Dockerfile" -t emb-jepa-lewm:cu124 "${SCRIPT_DIR}"

echo "[build_jepa] HC-4 mandatory prune..."
docker builder prune -af
docker image prune -f

docker images emb-jepa-lewm:cu124 --format "table {{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}"
docker history --no-trunc=false emb-jepa-lewm:cu124 --format "{{.Size}}\t{{.CreatedBy}}" | head -n 6
