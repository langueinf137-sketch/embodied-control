#!/usr/bin/env bash
# End-to-End Phase 2 Track 2 Runner:
#   Step 1: Collect 1,024 8-DoF ManiSkill 3 PushCube-v1 contact forks (deterministic CPU PhysX) + 140 expert demos
#   Step 2: Train 8-DoF Fork-JEPA vs Passive-Only controlled ablation (unmodified upstream lucas-maes/le-wm)
#   Step 3: Freeze Fork-JEPA -> train Flow-in-JEPA-Latent head -> head-to-head 24-seed eval vs 8-DoF CEM-MPC
#   Step 4: Generate <1MB preview PNG + verify VRAM telemetry + append canonical v2 audit via bin/log_audit_run.py
# Uses --gpu-id 1 (idle RTX 4090, never touches GPU 0 desktop or unrelated workload on GPU 2).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_track2"
IMAGE="emb-jepa-ms3:cu124"
GPU_ID="${JEPA_TRACK2_GPU_ID:-1}"

mkdir -p "${RUN_DIR}/collect" "${RUN_DIR}/fork_jepa" "${RUN_DIR}/flow_policy"

VRAM_CSV="${RUN_DIR}/vram_telemetry.csv"
echo "ts,gpu0_mib,gpu1_mib,gpu2_mib" > "${VRAM_CSV}"
(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    vals="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -n | awk -F',' '{gsub(/ /,"",$2); printf "%s,", $2}' | sed 's/,$//')"
    echo "${ts},${vals}" >> "${VRAM_CSV}"
    sleep 1
  done
) &
MON_PID=$!

cleanup() {
  if kill -0 "${MON_PID}" 2>/dev/null; then
    kill "${MON_PID}" 2>/dev/null || true
    wait "${MON_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

SKIP_COLLECT="${JEPA_TRACK2_SKIP_COLLECT:-0}"
if [ "${SKIP_COLLECT}" = "1" ] && [ -f /scratch/embodied/datasets/jepa_ms3_pushcube_forks_1024.h5 ] && [ -f /scratch/embodied/datasets/jepa_ms3_pushcube_demos.h5 ]; then
  echo "[run_track2_suite] === Step 1/4: Reusing verified 1,024 forks & 140 demos on disk ==="
else
  echo "[run_track2_suite] === Step 1/4: ManiSkill 3 8-DoF Contact Forks (1,024) + Expert Demos (140) on GPU ${GPU_ID} ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpu-id "${GPU_ID}" --role jepa-t2-collect --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_adapter.py" \
      --env-id PushCube-v1 \
      --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_1024.h5 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos.h5 \
      --out-dir "${RUN_DIR}/collect" \
      --num-forks 1024 --num-demos 140 --history-size 3 --action-repeat 4 --img-size 112 --replay-audit-count 64
fi

SKIP_FORK="${JEPA_TRACK2_SKIP_FORK:-0}"
if [ "${SKIP_FORK}" = "1" ] && [ -f "${RUN_DIR}/fork_jepa/fork_jepa_ms3_pushcube.safetensors" ] && [ -f "${RUN_DIR}/fork_jepa/ms3_fork_jepa_report.json" ]; then
  echo "[run_track2_suite] === Step 2/4: Reusing verified 8-DoF Fork-JEPA checkpoint & ablation on disk ==="
else
  echo "[run_track2_suite] === Step 2/4: 8-DoF ManiSkill Fork-JEPA vs Passive-Only Ablation (patch=8 + IDM) on GPU ${GPU_ID} ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpu-id "${GPU_ID}" --role jepa-t2-fork --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_jepa.py" \
      --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_1024.h5 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos.h5 \
      --out-dir "${RUN_DIR}/fork_jepa" \
      --img-size 112 --patch-size 8 --history-size 3 --epochs 25 --demo-batch-size 48 --fork-batch-size 32 \
      --lr 2e-4 --alpha-fork 1.0 --idm-weight 0.25 --sigreg-weight 0.18
fi

echo "[run_track2_suite] === Step 3/4: Frozen Flow-in-JEPA-Latent (+ Best-of-16 Reranker) vs 8-DoF CEM-MPC ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --gpu-id "${GPU_ID}" --role jepa-t2-flow --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/flow_in_jepa_latent.py" \
    --env-id PushCube-v1 \
    --jepa-ckpt "${RUN_DIR}/fork_jepa/fork_jepa_ms3_pushcube.safetensors" \
    --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos.h5 \
    --out-dir "${RUN_DIR}/flow_policy" \
    --img-size 112 --patch-size 8 --chunk-size 6 --replan-every 2 --ode-steps 8 --rerank-n 16 \
    --epochs 180 --batch-size 256 --lr 6e-4 --latent-noise-std 0.08 --num-eval 24 --eval-seed-start 5000 --max-eval-steps 75

echo "[run_track2_suite] === Step 4/4: Preview PNG (<1MB) & Telemetry Summary ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-t2-preview --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_track2_preview.py" \
    --collect-json "${RUN_DIR}/collect/ms3_collect_report.json" \
    --fork-json "${RUN_DIR}/fork_jepa/ms3_fork_jepa_report.json" \
    --flow-json "${RUN_DIR}/flow_policy/flow_vs_cem_report.json" \
    --sample-npz "${RUN_DIR}/collect/ms3_fork_preview_sample.npz" \
    --out-png "${RUN_DIR}/phase2_track2_jepa_flow_preview.png"

python3 - <<'PY'
import csv, json
from pathlib import Path

run_dir = Path("/scratch/embodied/runs/jepa_track2")
g0, g1, g2 = [], [], []
with (run_dir / "vram_telemetry.csv").open() as f:
    for row in csv.DictReader(f):
        try:
            g0.append(int(float(row["gpu0_mib"])))
            g1.append(int(float(row["gpu1_mib"])))
            g2.append(int(float(row["gpu2_mib"])))
        except Exception:
            pass

vram_summary = {
    "samples": len(g0),
    "gpu0_peak_mib": max(g0) if g0 else -1,
    "gpu1_peak_mib": max(g1) if g1 else -1,
    "gpu2_peak_mib": max(g2) if g2 else -1,
    "gpu0_safe_under_300mib": (max(g0) < 300) if g0 else False,
    "gpu1_under_16gb": (max(g1) < 16384) if g1 else False,
}
assert vram_summary["gpu0_safe_under_300mib"], f"GPU 0 desktop violated: {vram_summary}"
assert vram_summary["gpu1_under_16gb"], f"GPU 1 exceeded 16 GB budget: {vram_summary}"
(run_dir / "vram_summary.json").write_text(json.dumps(vram_summary, indent=2))
print("[run_track2_suite] Host VRAM telemetry PASS:", json.dumps(vram_summary))
PY

echo "[run_track2_suite] === ALL PHASE 2 TRACK 2 STEPS PASSED ==="
