#!/usr/bin/env bash
# Phase 8A End-to-End Suite (with Dec 2026 Anti-Background-Override Upgrade):
#   StackCube-v1 Pure-Vision Sub-Centimeter Breakthrough via:
#     - MotionJEPA / DISReg Frame-to-Frame DINOv2 Patch Delta (Delta_phi_t = phi(I_t) - phi(I_{t-1}))
#     - 16x16 2D Spatial Soft-Argmax Keypoints (32 app + 16 motion kp/cam) + 80-Token Spatial Cross-Attn Flow
#     - CALI Pure-Delta Auxiliary IDM (training-only, stripped at inference) + Explicit task_token
#     - ACT/RTC-Style Absolute-Joint Temporal Chunk Ensembling (replan=1 + ACT-EMA)
#     - 3-Arm Controlled Experiment (Spatial-Only / +Standalone-v7 / +SplitDistill-v7, REM-P4-3, 100% Zero-Aug)
#     - Controlled Inference Ablation (replan=2 vs replan=1 no EMA vs replan=1+ACT-EMA)
#     - Mandatory Anti-Background-Override Audits (Act-to-BG SNR + Fork-Rank BG-Swap + BG-Swap Stress n=24)
# Strictly GPU 2 (`--gpu-id 2`), neutral-key 1 Hz host VRAM telemetry (`GPU 0 < 300 MiB`),
# ZERO touch to GPU 1 (external cross-tenant workload!), zero Colab (0.00 CU), zero historical edits.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_v8_stackcube"
ARCHIVE_DIR="/scratch/embodied/stacks/jepa_lewm/v8_phase8a"
SC400_H5="/scratch/embodied/datasets/jepa_ms3_stackcube_demos_p7_400_224.h5"
SC_FORKS_H5="/scratch/embodied/datasets/jepa_ms3_stackcube_forks_p6_224.h5"
P7_WM_DIR="/scratch/embodied/runs/jepa_v7_4task/wm_models"
P7A2_REPORT="/scratch/embodied/runs/jepa_v7_4task/phase7a2_stackcube_precision_report.json"
PYDEPS_DIR="/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"
IMAGE="emb-jepa-ms3:cu124"
GPU_ARGS="${JEPA_P8A_GPU_ARGS:---gpu-id 2}"

mkdir -p "${RUN_DIR}" "${ARCHIVE_DIR}"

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

echo "[run_phase8a_suite] === Step 0/2: CPU-Only Unit-Test Gate (test_phase8a.py, 13 tests) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p8a-unit --image "${IMAGE}" -- \
  env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/test_phase8a.py"

EXTRA_FLAGS=""
if [ "${JEPA_P8A_REUSE_CKPTS:-0}" = "1" ]; then
  EXTRA_FLAGS="--reuse-trained-ckpts"
fi

echo "[run_phase8a_suite] === Step 1/2: Phase 8A Train + Anti-BG Fork Audit + 3-Arm Eval (432) + Ablation (192) + BG-Swap Stress (24) (${GPU_ARGS}) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  ${GPU_ARGS} --role jepa-p8a-spatial --image "${IMAGE}" -- \
  env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/phase8a_spatial_stackcube.py" \
    --stackcube-h5 "${SC400_H5}" \
    --stackcube-forks-h5 "${SC_FORKS_H5}" \
    --wm-dir "${P7_WM_DIR}" \
    --phase7a2-report "${P7A2_REPORT}" \
    --out-dir "${RUN_DIR}" \
    --flow-epochs 200 --batch-size 256 --lr 3e-4 \
    --chunk-size 8 --ode-steps 10 --replan-every 1 \
    --k-ema 0.05 --k-grip 0.50 --grip-window 2 --ema-decay 0.995 \
    --lambda-cali-idm 0.15 \
    --num-keypoints 32 --num-motion-keypoints 16 \
    --d-model 256 --num-heads 8 --num-blocks 3 \
    --max-macro-steps 100 --latent-noise-std 0.08 --view-dropout-p 0.20 \
    --seed 8200 ${EXTRA_FLAGS}

cleanup

echo "[run_phase8a_suite] === Step 2/2: Host 1Hz VRAM Summary + <1MB Preview Chart + Dual Archive ==="
python3 - <<'PY'
import csv, json
from pathlib import Path

csv_p = Path("/scratch/embodied/runs/jepa_v8_stackcube/vram_telemetry.csv")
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
out_p = Path("/scratch/embodied/runs/jepa_v8_stackcube/vram_summary.json")
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[run_phase8a_suite] Host 1Hz VRAM summary:", json.dumps(summary))
assert summary["gpu0_under_300mib_ok"], "GPU 0 exceeded 300 MiB! %s" % (summary,)
PY

python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p8a-plot --image "${IMAGE}" -- \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_phase8a_preview.py" \
    --report-8a "${RUN_DIR}/phase8a_spatial_stackcube_report.json" \
    --vram-summary "${RUN_DIR}/vram_summary.json" \
    --vram-csv "${RUN_DIR}/vram_telemetry.csv" \
    --out-png "${RUN_DIR}/jepa_v8_phase8a_preview.png"

cp -f "${RUN_DIR}/jepa_v8_phase8a_preview.png" "${ARCHIVE_DIR}/jepa_v8_phase8a_preview.png"
cp -f "${RUN_DIR}/phase8a_spatial_stackcube_report.json" "${ARCHIVE_DIR}/phase8a_spatial_stackcube_report.json"
cp -f "${RUN_DIR}/vram_summary.json" "${ARCHIVE_DIR}/vram_summary.json"
cp -f "${RUN_DIR}/vram_telemetry.csv" "${ARCHIVE_DIR}/vram_telemetry.csv"

echo "[run_phase8a_suite] ALL PHASE 8A STEPS COMPLETED 100% PASS!"
