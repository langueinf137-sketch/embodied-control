#!/usr/bin/env bash
# Serial build of emb-sim-mjlab:cu124 with P1-06 layer-bloat elimination,
# mandatory HC-4 `docker builder prune -af`, and old untagged image cleanup.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_TAG="emb-sim-mjlab:cu124"

OLD_ID="$(docker images -q "${IMAGE_TAG}" | head -n 1 || true)"
OLD_SIZE="$(docker images --format '{{.Size}}' "${IMAGE_TAG}" | head -n 1 || echo "none")"
echo "[build_image] Previous ${IMAGE_TAG}: id=${OLD_ID:-none}, size=${OLD_SIZE}"

echo "[build_image] Building ${IMAGE_TAG} (umask 0022, zero cross-layer chmod copy-up)..."
BUILD_ARGS=()
if [[ -n "${BASE_IMAGE:-}" ]]; then BUILD_ARGS+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}"); fi
if [[ -n "${PIP_INDEX_URL:-}" ]]; then BUILD_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}"); fi
if [[ -n "${HF_ENDPOINT:-}" ]]; then BUILD_ARGS+=(--build-arg "HF_ENDPOINT=${HF_ENDPOINT}"); fi
if [[ -n "${APT_MIRROR:-}" ]]; then BUILD_ARGS+=(--build-arg "APT_MIRROR=${APT_MIRROR}"); fi
docker build --network=host "${BUILD_ARGS[@]}" -t "${IMAGE_TAG}" -f "${SCRIPT_DIR}/Dockerfile" "${SCRIPT_DIR}"

NEW_ID="$(docker images -q "${IMAGE_TAG}" | head -n 1)"
if [[ -n "${OLD_ID}" && "${OLD_ID}" != "${NEW_ID}" ]]; then
  echo "[build_image] Removing replaced image layer ${OLD_ID}..."
  docker rmi -f "${OLD_ID}" >/dev/null 2>&1 || true
fi

echo "[build_image] HC-4 mandatory docker builder prune -af..."
docker builder prune -af

echo "[build_image] Verifying image size, layer history, Build Cache = 0B, & NVMe headroom..."
docker images "${IMAGE_TAG}"
docker history "${IMAGE_TAG}" --no-trunc=false | awk 'NR<=10'
docker system df
df -h / /scratch 2>/dev/null || df -h /
echo "[build_image] ${IMAGE_TAG} REBUILD + PRUNE PASS!"
