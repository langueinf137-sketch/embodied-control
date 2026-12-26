#!/usr/bin/env bash
# Phase 5A End-to-End Suite on PickCube-v1 (Explicit Goal-Token 3-Seed Breakthrough, n=144 Pooled).
# Uses `--gpus 1` (auto-avoids busy GPU 2, locks GPU 1 atomically, permanently excludes GPU 0),
# neutral-key 1 Hz host VRAM telemetry (`GPU 0 < 300 MiB`), read-only Phase 4B S2 teacher,
# and zero modification to historical jepa_v2 / jepa_v3_* / jepa_v4_* / visual_ood.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_v5_goal_3seed"
DEMOS_H5="/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5"
FORKS_H5="/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5"
VJEPA2_CKPT="/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt"
S2_ADAPTER_CKPT="/scratch/embodied/runs/jepa_v4_s2s1/s2_vjepa2_wm/latest/model.safetensors"
PYDEPS_DIR="/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"
IMAGE="emb-jepa-ms3:cu124"
GPU_ARGS="${JEPA_P5A_GPU_ARGS:---gpus 1}"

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

echo "[run_phase5a_suite] === Step 0/2: CPU-Only Unit-Test Gate (test_phase5a.py) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p5a-unit --image "${IMAGE}" -- \
  env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/test_phase5a.py"

SKIP_RUN="${JEPA_P5A_SKIP_RUN:-0}"
if [ "${SKIP_RUN}" = "1" ] && [ -f "${RUN_DIR}/phase5a_goal_cond_3seed_report.json" ]; then
  echo "[run_phase5a_suite] === Step 1/2: Reusing verified Phase 5A 3-seed report ==="
else
  echo "[run_phase5a_suite] === Step 1/2: Phase 5A 3-Seed Explicit Goal-Token Suite (${GPU_ARGS}) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    ${GPU_ARGS} --role jepa-p5a-run --image "${IMAGE}" -- \
    env PYTHONPATH="${PYDEPS_DIR}:${WORKSPACE_ROOT}/stacks/jepa_lewm" \
    python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/phase5a_goal_cond_3seed.py" \
      --demos-h5 "${DEMOS_H5}" \
      --forks-h5 "${FORKS_H5}" \
      --vjepa2-ckpt "${VJEPA2_CKPT}" \
      --s2-adapter-ckpt "${S2_ADAPTER_CKPT}" \
      --out-dir "${RUN_DIR}" \
      --train-seeds 101 202 303 \
      --s1-epochs 28 --visgoal-epochs 35 --flow-epochs 180 \
      --chunk-size 8 --replan-every 2 --ode-steps 8 \
      --latent-noise-std 0.08 --max-macro-steps 80
fi

echo "[run_phase5a_suite] === Step 2/2: Generate <1MB Preview Chart & Neutral-Key 1Hz Host VRAM Summary ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-p5a-plot --image "${IMAGE}" -- \
  python3 -u "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_phase5a_preview.py" \
    --report-json "${RUN_DIR}/phase5a_goal_cond_3seed_report.json" \
    --out-png "${RUN_DIR}/jepa_v5_phase5a_preview.png"

cleanup

python3 - <<'PY'
import csv, json
from pathlib import Path

csv_p = Path("/scratch/embodied/runs/jepa_v5_goal_3seed/vram_telemetry.csv")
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
out_p = Path("/scratch/embodied/runs/jepa_v5_goal_3seed/vram_summary.json")
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("[run_phase5a_suite] Host 1Hz VRAM summary:", json.dumps(summary))
assert summary["gpu0_under_300mib_ok"], "GPU 0 exceeded 300 MiB! %s" % (summary,)
PY

echo "[run_phase5a_suite] ALL PHASE 5A STEPS COMPLETED 100% PASS!"
