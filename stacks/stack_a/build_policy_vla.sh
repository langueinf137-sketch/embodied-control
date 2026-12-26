#!/usr/bin/env bash
# Serial thin overlay build for emb-policy-a:vla-cu124 (HC-4 compliant: prune after build)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[build_policy_vla] Building emb-policy-a:vla-cu124 (thin overlay on emb-policy-a:cu124)..."
BUILD_ARGS=()
if [[ -n "${PIP_INDEX_URL:-}" ]]; then BUILD_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}"); fi
docker build --network=host "${BUILD_ARGS[@]}" -f "${SCRIPT_DIR}/Dockerfile.policy_vla" -t emb-policy-a:vla-cu124 "${SCRIPT_DIR}"

echo "[build_policy_vla] HC-4 mandatory prune..."
docker builder prune -af
docker image prune -f

docker images --format "table {{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}" | grep -E "^REPOSITORY|^emb-policy-a"
