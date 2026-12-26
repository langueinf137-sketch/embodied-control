#!/usr/bin/env bash
# Phase 3A End-to-End Suite: Frozen Pretrained Backbones (DINOv2-Small Apache-2.0 / ResNet-18)
# x Multi-Step JEPA-v3 + Calibrated Latent Value Critic (Exp C1 + Exp C2, ID & Shared Visual OOD).
#
# Hard Isolation Boundaries:
#   - Uses `embodied_exec.py --gpus 1` (reverse order 2 -> 1, atomic flock + >1024 MiB live-VRAM avoidance,
#     GPU 0 permanently excluded <300 MiB). Override via `JEPA_V3_GPU_ARGS="--gpu-id 2"` if pinning.
#   - 100% immutable isolation from `/scratch/embodied/runs/jepa_v2/` (writes strictly to `/scratch/embodied/runs/jepa_v3_local/`).
#   - 1 Hz host VRAM telemetry recorded throughout and hard-asserted (`gpu0_desktop_peak_mib < 300`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_v3_local"
FORKS_V3_H5="/scratch/embodied/datasets/jepa_ms3_pushcube_forks_v3_224.h5"
DEMOS_224_H5="/scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5"
IMAGE="emb-jepa-ms3:cu124"
GPU_ARGS="${JEPA_V3_GPU_ARGS:---gpus 1}"

mkdir -p "${RUN_DIR}/collect" "${RUN_DIR}/stage1_wm" "${RUN_DIR}/exp_c_eval"

VRAM_CSV="${RUN_DIR}/vram_telemetry.csv"
if [ ! -f "${VRAM_CSV}" ]; then
  echo "ts,gpu0_mib,gpu1_mib,gpu2_mib" > "${VRAM_CSV}"
fi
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

echo "[run_jepa_v3_suite] === Step 0/4: Unit-Test Gate (CPU-only inside ${IMAGE}) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-v3-unit --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/test_jepa_v3.py"

if [ ! -f "${DEMOS_224_H5}" ]; then
  echo "[run_jepa_v3_suite] ERROR: Missing verified 224x224 demos at ${DEMOS_224_H5}" >&2
  exit 1
fi

SKIP_COLLECT="${JEPA_V3_SKIP_COLLECT:-0}"
if [ "${SKIP_COLLECT}" = "1" ] && [ -f "${FORKS_V3_H5}" ]; then
  echo "[run_jepa_v3_suite] === Step 1/4: Reusing verified 224x224 v3 forks (${FORKS_V3_H5}) ==="
else
  echo "[run_jepa_v3_suite] === Step 1/4: Collect 224x224 v3 Counterfactual Forks (1024 forks, ${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-v3-collect --image "${IMAGE}" -- \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_adapter.py" \
      --env-id PushCube-v1 \
      --collect-mode forks \
      --forks-h5 "${FORKS_V3_H5}" \
      --out-dir "${RUN_DIR}/collect" \
      --num-forks 1024 --history-size 3 --action-repeat 2 --goal-mode contact_terminal \
      --img-size 224 --replay-audit-count 64 --fork-seed 3000
fi

SKIP_STAGE1="${JEPA_V3_SKIP_STAGE1:-0}"
if [ "${SKIP_STAGE1}" = "1" ] && [ -f "${RUN_DIR}/stage1_wm/stage1_pretrained_jepa_v3_report.json" ]; then
  echo "[run_jepa_v3_suite] === Step 2/4: Reusing Stage 1 Pretrained JEPA-v3 report ==="
else
  echo "[run_jepa_v3_suite] === Step 2/4: Stage 1 Frozen DINOv2-Small / ResNet-18 x JEPA-v3 (${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-v3-stage1 --image "${IMAGE}" -- \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/pretrained_jepa_v3.py" \
      --forks-h5 "${FORKS_V3_H5}" \
      --demos-h5 "${DEMOS_224_H5}" \
      --out-dir "${RUN_DIR}/stage1_wm" \
      --history-size 3 --rollout-steps 4 --epochs 45 \
      --demo-batch-size 48 --fork-batch-size 32 --lr 2.0e-4 \
      --alpha-fork 0.25 --fork-cos-weight 0.15 --idm-weight 0.50 --sigreg-weight 0.04 --seed 9096
fi

SKIP_EXPC="${JEPA_V3_SKIP_EXPC:-0}"
if [ "${SKIP_EXPC}" = "1" ] && [ -f "${RUN_DIR}/exp_c_eval/exp_c_eval_report.json" ]; then
  echo "[run_jepa_v3_suite] === Step 3/4: Reusing Exp C1+C2 report ==="
else
  echo "[run_jepa_v3_suite] === Step 3/4: Exp C1 (Equal-SNR Flow ID+OOD) & C2 (H=4 Critic-Rerank 4x4 ID+OOD, ${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-v3-expc --image "${IMAGE}" -- \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/exp_c_pretrained_jepa_eval.py" \
      --env-id PushCube-v1 \
      --demos-h5 "${DEMOS_224_H5}" \
      --wm-dir "${RUN_DIR}/stage1_wm" \
      --out-dir "${RUN_DIR}/exp_c_eval" \
      --action-repeat 2 --replan-every 2 --chunk-size 6 --ode-steps 8 --rerank-n 16 \
      --flow-epochs 180 --critic-epochs 60 --latent-noise-std 0.08 \
      --num-eval 48 --eval-seed-start 8000 --max-macro-steps 45 \
      --hm-horizon 4 --cem-samples 256 --cem-iters 12 --cem-topk 32 --seed 9196
fi

echo "[run_jepa_v3_suite] === Step 4/4: Generate <1MB Preview Chart & Validate 1Hz Host VRAM Telemetry ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-v3-plot --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_jepa_v3_preview.py" \
    --stage1-json "${RUN_DIR}/stage1_wm/stage1_pretrained_jepa_v3_report.json" \
    --exp-c-json "${RUN_DIR}/exp_c_eval/exp_c_eval_report.json" \
    --out-png "${RUN_DIR}/jepa_v3_phase3a_preview.png"

cleanup

python3 - <<'PY'
import csv, json
from pathlib import Path

csv_p = Path("/scratch/embodied/runs/jepa_v3_local/vram_telemetry.csv")
g0, g1, g2 = [], [], []
with csv_p.open() as f:
    for row in csv.DictReader(f):
        try:
            g0.append(int(row["gpu0_mib"]))
            g1.append(int(row["gpu1_mib"]))
            g2.append(int(row["gpu2_mib"]))
        except Exception:
            pass
summary = {
    "samples": len(g0),
    "gpu0_desktop_peak_mib": max(g0) if g0 else 0,
    "gpu1_peak_mib": max(g1) if g1 else 0,
    "gpu2_peak_mib": max(g2) if g2 else 0,
    "gpu0_under_300mib_ok": (max(g0) < 300) if g0 else False,
}
out_p = Path("/scratch/embodied/runs/jepa_v3_local/vram_summary.json")
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[run_jepa_v3_suite] Host 1Hz VRAM summary:", json.dumps(summary))
assert summary["gpu0_under_300mib_ok"], f"GPU 0 exceeded 300 MiB! {summary}"
PY

echo "[run_jepa_v3_suite] ALL PHASE 3A STEPS COMPLETED 100% PASS!"
