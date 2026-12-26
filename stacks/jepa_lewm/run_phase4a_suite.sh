#!/usr/bin/env bash
# Phase 4A End-to-End Suite on PickCube-v1 (3D Grasp/Lift + Shared 3-Domain Zero-Shot Eval).
# Strictly GPU 2 (`--gpu-id 2`), neutral-key 1 Hz host VRAM telemetry (`GPU 0 < 300 MiB`),
# zero modification to jepa_v2 / jepa_v3_local / jepa_v3_vjepa2 / visual_ood.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_v4_local"
DEMOS_H5="/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5"
FORKS_H5="/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5"
IMAGE="emb-jepa-ms3:cu124"
GPU_ARGS="${JEPA_P4_GPU_ARGS:---gpu-id 2}"

mkdir -p "${RUN_DIR}/collect" "${RUN_DIR}/stage1_wm" "${RUN_DIR}/closed_loop"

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

echo "[run_phase4a_suite] === Step 0/4: CPU-Only Unit-Test Gate (test_phase4a.py) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p4-unit --image "${IMAGE}" -- \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/test_phase4a.py"

SKIP_COLLECT="${JEPA_P4_SKIP_COLLECT:-0}"
if [ "${SKIP_COLLECT}" = "1" ] && [ -f "${DEMOS_H5}" ] && [ -f "${FORKS_H5}" ] && [ -f "${RUN_DIR}/collect/pickcube_p4_collect_report.json" ]; then
  echo "[run_phase4a_suite] === Step 1/4: Reusing verified PickCube-v1 demos & forks HDF5 ==="
else
  echo "[run_phase4a_suite] === Step 1/4: Collect PickCube-v1 Demos (G1-0 >=95%) & 1,024 Forks (${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p4-collect --image "${IMAGE}" -- \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/collect_pickcube_phase4.py" \
      --demos-h5 "${DEMOS_H5}" \
      --forks-h5 "${FORKS_H5}" \
      --out-report "${RUN_DIR}/collect/pickcube_p4_collect_report.json" \
      --skip-demos-if-exists
fi

SKIP_STAGE1="${JEPA_P4_SKIP_STAGE1:-0}"
if [ "${SKIP_STAGE1}" = "1" ] && [ -f "${RUN_DIR}/stage1_wm/phase4a_stage1_report.json" ]; then
  echo "[run_phase4a_suite] === Step 2/4: Reusing Stage 1 JEPA-v4 report ==="
else
  echo "[run_phase4a_suite] === Step 2/4: Stage 1 Frozen Backbones x Multi-Step JEPA-v4 on PickCube-v1 (${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p4-stage1 --image "${IMAGE}" -- \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/phase4a_stage1_wm.py" \
      --demos-h5 "${DEMOS_H5}" \
      --forks-h5 "${FORKS_H5}" \
      --out-dir "${RUN_DIR}/stage1_wm" \
      --history-size 3 --rollout-steps 4 --epochs 35 \
      --demo-batch-size 48 --fork-batch-size 32 --lr 2.0e-4 \
      --alpha-fork 0.25 --fork-cos-weight 0.15 --idm-weight 0.50 --sigreg-weight 0.04 --seed 9400
fi

SKIP_EVAL="${JEPA_P4_SKIP_EVAL:-0}"
if [ "${SKIP_EVAL}" = "1" ] && [ -f "${RUN_DIR}/closed_loop/phase4a_closed_loop_report.json" ]; then
  echo "[run_phase4a_suite] === Step 3/4: Reusing Closed-Loop 3-Domain report ==="
else
  echo "[run_phase4a_suite] === Step 3/4: Closed-Loop Equal-SNR Flow 3-Domain Blind Eval 8000..8047 (${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p4-eval --image "${IMAGE}" -- \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/phase4a_closed_loop_flow.py" \
      --demos-h5 "${DEMOS_H5}" \
      --wm-dir "${RUN_DIR}/stage1_wm" \
      --out-dir "${RUN_DIR}/closed_loop" \
      --chunk-size 6 --replan-every 2 --ode-steps 8 \
      --flow-epochs 200 --flow-batch-size 256 --flow-lr 6e-4 --latent-noise-std 0.08 \
      --max-macro-steps 70 --seed 9450
fi

echo "[run_phase4a_suite] === Step 4/4: Generate <1MB Preview Chart & Neutral-Key 1Hz Host VRAM Summary ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p4-plot --image "${IMAGE}" -- \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_phase4a_preview.py" \
    --stage1-json "${RUN_DIR}/stage1_wm/phase4a_stage1_report.json" \
    --closed-loop-json "${RUN_DIR}/closed_loop/phase4a_closed_loop_report.json" \
    --demos-h5 "${DEMOS_H5}" \
    --out-png "${RUN_DIR}/jepa_v4_phase4a_preview.png"

cleanup

python3 - <<'PY'
import csv, json
from pathlib import Path

csv_p = Path("/scratch/embodied/runs/jepa_v4_local/vram_telemetry.csv")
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
out_p = Path("/scratch/embodied/runs/jepa_v4_local/vram_summary.json")
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[run_phase4a_suite] Host 1Hz VRAM summary:", json.dumps(summary))
assert summary["gpu0_under_300mib_ok"], f"GPU 0 exceeded 300 MiB! {summary}"
PY

echo "[run_phase4a_suite] ALL PHASE 4A STEPS COMPLETED 100% PASS!"
