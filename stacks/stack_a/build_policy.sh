#!/usr/bin/env bash
# Serial build for Container 2: emb-policy-a:cu124 (HC-4 compliant: prune after build)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[build_policy] Building emb-policy-a:cu124..."
BUILD_ARGS=()
if [[ -n "${PIP_INDEX_URL:-}" ]]; then BUILD_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}"); fi
if [[ -n "${HF_ENDPOINT:-}" ]]; then BUILD_ARGS+=(--build-arg "HF_ENDPOINT=${HF_ENDPOINT}"); fi
if [[ -n "${APT_MIRROR:-}" ]]; then BUILD_ARGS+=(--build-arg "APT_MIRROR=${APT_MIRROR}"); fi
docker build --network=host "${BUILD_ARGS[@]}" -f "${SCRIPT_DIR}/Dockerfile.policy" -t emb-policy-a:cu124 "${SCRIPT_DIR}"

echo "[build_policy] HC-4 mandatory prune..."
docker builder prune -af
docker image prune -f

docker images emb-policy-a:cu124 --format "table {{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}"
