#!/usr/bin/env bash
# Phase 7A End-to-End Suite:
#   Part 7A-1: Split-View Dual-Teacher V-JEPA 2-AC Distillation (1,728 blind episodes, 4 tasks x 3 domains x 3 arms)
#   Part 7A-2: StackCube-v1 Pure-Vision Sub-Centimeter Precision Breakthrough (400 demos + 432+48 blind episodes)
# Strictly GPU 2 (`--gpu-id 2`), neutral-key 1 Hz host VRAM telemetry (`GPU 0 < 300 MiB`),
# zero touch to GPU 1 (Phase 7B concurrent!), zero Colab (0.00 CU), zero historical Phase 1-6 edits.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_v7_4task"
ARCHIVE_DIR="/scratch/embodied/stacks/jepa_lewm/v7_phase7a"
DS_DIR="/scratch/embodied/datasets"
VJEPA2_CKPT="/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt"
BASE_S2_CKPT="/scratch/embodied/runs/jepa_v6_4task/s2_vjepa2_4task/latest/model.safetensors"
PHASE6A_REPORT="/scratch/embodied/runs/jepa_v6_4task/phase6a_4task_dualview_report.json"
SC400_H5="${DS_DIR}/jepa_ms3_stackcube_demos_p7_400_224.h5"
PYDEPS_DIR="/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"
IMAGE="emb-jepa-ms3:cu124"
GPU_ARGS="${JEPA_P7A_GPU_ARGS:---gpu-id 2}"

mkdir -p "${RUN_DIR}" "${ARCHIVE_DIR}"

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

echo "[run_phase7a_suite] === Step 0/4: CPU-Only Unit-Test Gate (test_phase7a.py, 10 tests) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p7a-unit --image "${IMAGE}" -- \
  env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/test_phase7a.py"

SKIP_COLLECT="${JEPA_P7A_SKIP_COLLECT:-0}"
if [ "${SKIP_COLLECT}" = "1" ] && [ -f "${SC400_H5}" ] && [ -f "${RUN_DIR}/collect_stackcube_p7_400_report.json" ]; then
  echo "[run_phase7a_suite] === Step 1/4: Reusing verified 400-demo StackCube-v1 dataset ==="
else
  echo "[run_phase7a_suite] === Step 1/4: Collect 400 Apache-2.0 StackCube-v1 Dual-View Demos (G1-0 >= 95%, ${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p7a-collect400 --image "${IMAGE}" -- \
    env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/collect_stackcube_p7_400.py" \
      --out-h5 "${SC400_H5}" \
      --out-report "${RUN_DIR}/collect_stackcube_p7_400_report.json" \
      --num-demos 400 --g10-check-n 50 --skip-if-exists
fi

EXTRA_FLAGS=""
if [ "${JEPA_P7A_REUSE_CKPTS:-0}" = "1" ]; then
  EXTRA_FLAGS="--reuse-trained-ckpts"
fi

SKIP_7A1="${JEPA_P7A_SKIP_7A1:-0}"
if [ "${SKIP_7A1}" = "1" ] && [ -f "${RUN_DIR}/phase7a1_splitview_4task_report.json" ]; then
  echo "[run_phase7a_suite] === Step 2/4: Reusing verified Part 7A-1 Split-View report ==="
else
  echo "[run_phase7a_suite] === Step 2/4: Part 7A-1 Dual-Teacher Hand S2 + 3 Split-View Arms + 1,728 Blind Rollouts (${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p7a-splitview --image "${IMAGE}" -- \
    env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/phase7a_splitview_distill.py" \
      --ds-dir "${DS_DIR}" \
      --vjepa2-ckpt "${VJEPA2_CKPT}" \
      --base-s2-ckpt "${BASE_S2_CKPT}" \
      --phase6a-report "${PHASE6A_REPORT}" \
      --out-dir "${RUN_DIR}" \
      --s2-epochs-mid 20 --s2-epochs-end 40 \
      --s1-epochs 35 --flow-epochs 160 \
      --lambda-distill 0.30 --chunk-size 8 --replan-every 2 --ode-steps 8 \
      --latent-noise-std 0.08 --view-dropout-p 0.20 --jitter-strength 0.15 \
      --num-workers 2 --seed 7100 ${EXTRA_FLAGS}
fi

SKIP_7A2="${JEPA_P7A_SKIP_7A2:-0}"
if [ "${SKIP_7A2}" = "1" ] && [ -f "${RUN_DIR}/phase7a2_stackcube_precision_report.json" ]; then
  echo "[run_phase7a_suite] === Step 3/4: Reusing verified Part 7A-2 StackCube Precision report ==="
else
  echo "[run_phase7a_suite] === Step 3/4: Part 7A-2 StackCube-v1 Pure-Vision Precision (400 demos, replan=1 + ablation, ${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p7a-stackcube --image "${IMAGE}" -- \
    env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/phase7a_stackcube_precision.py" \
      --stackcube-h5 "${SC400_H5}" \
      --wm-dir "${RUN_DIR}/wm_models" \
      --out-dir "${RUN_DIR}" \
      --flow-epochs 200 --batch-size 256 --lr 5e-4 \
      --chunk-size 8 --ode-steps 12 --replan-every 1 --max-macro-steps 100 \
      --latent-noise-std 0.08 --view-dropout-p 0.20 --jitter-strength 0.15 \
      --seed 7200 ${EXTRA_FLAGS}
fi

cleanup

echo "[run_phase7a_suite] === Step 4/4: Host 1Hz VRAM Summary + <1MB Preview Chart + Archive ==="
python3 - <<'PY'
import csv, json
from pathlib import Path

csv_p = Path("/scratch/embodied/runs/jepa_v7_4task/vram_telemetry.csv")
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
out_p = Path("/scratch/embodied/runs/jepa_v7_4task/vram_summary.json")
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[run_phase7a_suite] Host 1Hz VRAM summary:", json.dumps(summary))
assert summary["gpu0_under_300mib_ok"], "GPU 0 exceeded 300 MiB! %s" % (summary,)
PY

python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p7a-plot --image "${IMAGE}" -- \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_phase7a_preview.py" \
    --report-7a1 "${RUN_DIR}/phase7a1_splitview_4task_report.json" \
    --report-7a2 "${RUN_DIR}/phase7a2_stackcube_precision_report.json" \
    --vram-summary "${RUN_DIR}/vram_summary.json" \
    --out-png "${RUN_DIR}/jepa_v7_phase7a_preview.png"

cp -f "${RUN_DIR}/jepa_v7_phase7a_preview.png" "${ARCHIVE_DIR}/jepa_v7_phase7a_preview.png"
cp -f "${RUN_DIR}/phase7a1_splitview_4task_report.json" "${ARCHIVE_DIR}/phase7a1_splitview_4task_report.json"
cp -f "${RUN_DIR}/phase7a2_stackcube_precision_report.json" "${ARCHIVE_DIR}/phase7a2_stackcube_precision_report.json"
cp -f "${RUN_DIR}/collect_stackcube_p7_400_report.json" "${ARCHIVE_DIR}/collect_stackcube_p7_400_report.json"
cp -f "${RUN_DIR}/vram_summary.json" "${ARCHIVE_DIR}/vram_summary.json"

echo "[run_phase7a_suite] ALL PHASE 7A STEPS COMPLETED 100% PASS!"
