#!/usr/bin/env bash
# Phase 6B GPU 1 End-to-End Pipeline (Step 6B-1 Training + Step 6B-2 Real TCP ZMQ Dual Closed-Loop Eval)
# Strictly locks GPU 1 via embodied_exec.py --gpu-id 1 (GPU 0 desktop < 300 MiB, GPU 2 untouched for 6A!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/stack_b_phase6b"
CODE_DIR="${SCRIPT_DIR}"
VRAM_CSV="${RUN_DIR}/host_vram_p6b.csv"
VRAM_JSON="${RUN_DIR}/host_vram_telemetry_p6b.json"

mkdir -p "${RUN_DIR}"
echo "ts,gpu0_mib,gpu1_mib,gpu2_mib" > "${VRAM_CSV}"

VRAM_PID=""
cleanup() {
  local rc=$?
  set +e
  if [[ -n "${VRAM_PID}" ]] && kill -0 "${VRAM_PID}" 2>/dev/null; then
    kill "${VRAM_PID}" 2>/dev/null || true
    wait "${VRAM_PID}" 2>/dev/null || true
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# 1 Hz Neutral-Key Host VRAM Logger
(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    vals="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F',' '
      {gsub(/ /, "", $1); gsub(/ /, "", $2); m[$1]=$2}
      END {print m[0] "," m[1] "," m[2]}
    ')"
    echo "${ts},${vals}" >> "${VRAM_CSV}"
    sleep 1
  done
) &
VRAM_PID=$!

cd "${WORKSPACE_ROOT}"

echo "[phase6b_pipe] Step 6B-1: Training JEPA-v6 World Model + REM-P4-3 Equal-SNR Policies + Surprise Calibration on GPU 1..."
python3 bin/embodied_exec.py \
  --gpu-id 1 \
  --role stackb-p6b-train \
  --image emb-sim-mjlab:cu124 \
  -- python3 "${CODE_DIR}/phase6b_train_jepa_and_policy.py" \
     --run-dir "${RUN_DIR}" \
     --wm-epochs 55 \
     --policy-epochs 85

echo "[phase6b_pipe] Step 6B-2: Real TCP ZMQ Dual Closed-Loop Blind Eval (Suite A n=24x3 + Suite B n=12 Faults) on GPU 1..."
python3 bin/embodied_exec.py \
  --gpu-id 1 \
  --role stackb-p6b-eval \
  --image emb-sim-mjlab:cu124 \
  -- python3 "${CODE_DIR}/phase6b_closed_loop_eval.py" \
     --run-dir "${RUN_DIR}" \
     --ckpt-dir /scratch/embodied/runs/stack_b/s0_ckpt_w1 \
     --code-dir "${CODE_DIR}"

kill "${VRAM_PID}" 2>/dev/null || true
wait "${VRAM_PID}" 2>/dev/null || true
VRAM_PID=""

python3 - "${VRAM_CSV}" "${VRAM_JSON}" "${RUN_DIR}/phase6b_closed_loop_eval.json" <<'PYEOF'
import csv, json, sys
from pathlib import Path

csv_p, out_p, eval_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
g0, g1, g2 = [], [], []
with csv_p.open("r", encoding="utf-8") as f:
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
    "series_mib": {"gpu0": g0, "gpu1": g1, "gpu2": g2},
}
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
assert summary["gpu0_under_300mib_ok"], f"GPU 0 exceeded 300 MiB: {summary['gpu0_desktop_peak_mib']}"
if eval_p.exists():
    doc = json.loads(eval_p.read_text(encoding="utf-8"))
    doc["host_vram_telemetry"] = {k: v for k, v in summary.items() if k != "series_mib"}
    eval_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
print("[phase6b_pipe] Neutral VRAM summary:", {k: v for k, v in summary.items() if k != "series_mib"})
PYEOF

echo "[phase6b_pipe] COMPLETED CLEANLY!"
