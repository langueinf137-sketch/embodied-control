#!/usr/bin/env bash
# Phase 6A End-to-End Suite: Single 22M 4-Task Dual-View Generalist (Push + Pull + Pick + Stack).
# Strictly GPU 2 (`--gpu-id 2`), neutral-key 1 Hz host VRAM telemetry (`GPU 0 < 300 MiB`),
# zero modification to historical jepa_v2..v5 / visual_ood.py / Rows #1-#16.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_v6_4task"
DS_DIR="/scratch/embodied/datasets"
VJEPA2_CKPT="/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt"
PYDEPS_DIR="/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"
IMAGE="emb-jepa-ms3:cu124"
GPU_ARGS="${JEPA_P6A_GPU_ARGS:---gpu-id 2}"

mkdir -p "${RUN_DIR}"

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

echo "[run_phase6a_suite] === Step 0/3: CPU-Only Unit-Test Gate (test_phase6a.py, 8 tests) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p6a-unit --image "${IMAGE}" -- \
  env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/test_phase6a.py"

SKIP_COLLECT="${JEPA_P6A_SKIP_COLLECT:-0}"
if [ "${SKIP_COLLECT}" = "1" ] && [ -f "${RUN_DIR}/collect_4task_report.json" ]; then
  echo "[run_phase6a_suite] === Step 1/3: Reusing verified 4-task Dual-View datasets ==="
else
  echo "[run_phase6a_suite] === Step 1/3: Collect 4-Task Dual-View Demos (G1-0 >=95%) & Forks (${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p6a-collect --image "${IMAGE}" -- \
    env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/collect_4task_dualview_phase6.py" \
      --ds-dir "${DS_DIR}" \
      --out-report "${RUN_DIR}/collect_4task_report.json" \
      --num-demos 200 --num-forks 512 --skip-if-exists
fi

SKIP_TRAIN="${JEPA_P6A_SKIP_TRAIN:-0}"
if [ "${SKIP_TRAIN}" = "1" ] && [ -f "${RUN_DIR}/phase6a_4task_dualview_report.json" ]; then
  echo "[run_phase6a_suite] === Step 2/3: Reusing verified Phase 6A 4-task report ==="
else
  EXTRA_FLAGS=""
  if [ "${JEPA_P6A_REUSE_CKPTS:-0}" = "1" ]; then
    EXTRA_FLAGS="--reuse-trained-ckpts"
  fi
  echo "[run_phase6a_suite] === Step 2/3: Train V-JEPA2-S2-4Task + 3 Dual-View Arms + 1,728 Blind Rollouts (${GPU_ARGS} ${EXTRA_FLAGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p6a-run --image "${IMAGE}" -- \
    env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/phase6a_4task_dualview.py" \
      --ds-dir "${DS_DIR}" \
      --vjepa2-ckpt "${VJEPA2_CKPT}" \
      --out-dir "${RUN_DIR}" \
      --s2-epochs-mid 20 --s2-epochs-end 40 \
      --s1-epochs 35 --flow-epochs 160 \
      --chunk-size 8 --replan-every 2 --ode-steps 8 \
      --latent-noise-std 0.08 --view-dropout-p 0.20 --jitter-strength 0.15 --seed 6100 ${EXTRA_FLAGS}
fi

echo "[run_phase6a_suite] === Step 3/3: Generate <1MB Preview Chart & Neutral-Key 1Hz Host VRAM Summary ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p6a-plot --image "${IMAGE}" -- \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_phase6a_preview.py" \
    --report-json "${RUN_DIR}/phase6a_4task_dualview_report.json" \
    --out-png "${RUN_DIR}/jepa_v6_phase6a_preview.png"

cleanup

python3 - <<'PY'
import csv, json
from pathlib import Path

csv_p = Path("/scratch/embodied/runs/jepa_v6_4task/vram_telemetry.csv")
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
out_p = Path("/scratch/embodied/runs/jepa_v6_4task/vram_summary.json")
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[run_phase6a_suite] Host 1Hz VRAM summary:", json.dumps(summary))
assert summary["gpu0_under_300mib_ok"], "GPU 0 exceeded 300 MiB! %s" % (summary,)
PY

echo "[run_phase6a_suite] ALL PHASE 6A STEPS COMPLETED 100% PASS!"
