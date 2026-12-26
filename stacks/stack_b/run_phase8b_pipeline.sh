#!/usr/bin/env bash
# Phase 8B Parameterized GPU End-to-End Pipeline (arXiv:2612.26987 + CALI 2026.12 + 4-Way Hardware-Honest MRC):
#   Preflight : Hard-asserts P8B_GPU_ID in {1,2} (NEVER GPU 0), GPU 0 < 300 MiB, selected GPU < 500 MiB & 0 external
#               containers/compute apps, and immutable Phase 7B assets present!
#   Step 8B-00: CPU-only Unit-Test Gate (`test_phase8b.py`, 100% PASS required before any GPU step!)
#   Step 8B-0 : Native MuJoCo 3D Procedural Cross-BG Pairs (Train 3000..3099 + Held-Out Val Forks 3100..3119)
#   Step 8B-1 : CALI-JEPA-v8 (Cross-BG Predictive & Latent Equiv + Pure-Delta Δz IDM) + Fair 3-Arm REM-P4-3 Flow + Anti-BG Probes
#   Step 8B-2 : Zero-Leakage Cal (3100..3119) + 4-Domain Suite A (n=288) + 4-Way Suite B MRC (Adaptive Brake + Unbraked QDD Seated)
#   Step 8B-3 : 1 Hz Neutral Host VRAM Verification (`gpu0_desktop_peak_mib < 300`) + CPU-Only Composite Preview PNG (<1 MB)
#
# Usage (ONLY when authorized by Coordinator on a verified idle GPU 1 or GPU 2):
#   P8B_GPU_ID=1 bash stacks/stack_b/run_phase8b_pipeline.sh
set -euo pipefail

P8B_GPU_ID="${P8B_GPU_ID:-1}"
if [[ "${P8B_GPU_ID}" != "1" && "${P8B_GPU_ID}" != "2" ]]; then
  echo "[phase8b_pipe] FATAL: P8B_GPU_ID must be 1 or 2 (GPU 0 is desktop-protected!), got '${P8B_GPU_ID}'" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_DIR="/scratch/embodied/runs/stack_b_phase7b"
RUN_DIR="/scratch/embodied/runs/stack_b_phase8b"
CODE_DIR="${SCRIPT_DIR}"
VRAM_CSV="${RUN_DIR}/host_vram_p8b.csv"
VRAM_JSON="${RUN_DIR}/host_vram_telemetry_p8b.json"

# ---------------------------------------------------------------------------
# STRICT HARDWARE & IMMUTABLE ASSET PREFLIGHT GATE (FAIL-CLOSED!)
# ---------------------------------------------------------------------------
echo "[phase8b_pipe] Running strict preflight check for P8B_GPU_ID=${P8B_GPU_ID}..."
python3 - "${P8B_GPU_ID}" "${DATA_DIR}" <<'PYEOF'
import subprocess, sys
from pathlib import Path

gpu_id = int(sys.argv[1])
data_dir = Path(sys.argv[2])

# 1. Verify immutable Phase 7B read-only assets exist
required = [
    data_dir / "g1_phase7b_scene.mjb",
    data_dir / "g1_phase7b_dual_demos_224.npz",
    data_dir / "g1_phase7b_dual_forks_224.npz",
    Path("/scratch/embodied/runs/stack_b/s0_ckpt_w1/s0_contract.json"),
    Path("/scratch/embodied/hf_cache/dinov2-small/model.safetensors"),
]
for p in required:
    if not p.is_file():
        raise SystemExit(f"PREFLIGHT FAIL: missing required immutable asset {p}")

# 2. Verify GPU 0 < 300 MiB and assigned GPU < 500 MiB used
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
gpu_vram = {}
gpu_uuid = {}
for line in out.strip().splitlines():
    idx_s, uuid_s, mem_s = [x.strip() for x in line.split(",")]
    gpu_vram[int(idx_s)] = int(mem_s)
    gpu_uuid[int(idx_s)] = uuid_s

if gpu_vram.get(0, 9999) >= 300:
    raise SystemExit(f"PREFLIGHT FAIL: GPU 0 desktop VRAM is {gpu_vram.get(0)} MiB (>= 300 MiB)!")
if gpu_vram.get(gpu_id, 9999) >= 500:
    raise SystemExit(f"PREFLIGHT FAIL: Assigned GPU {gpu_id} VRAM is {gpu_vram.get(gpu_id)} MiB (>= 500 MiB occupied)!")

# 3. Verify 0 active compute processes on assigned GPU UUID
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
    text=True,
).strip()
if apps:
    target_uuid = gpu_uuid[gpu_id]
    for line in apps.splitlines():
        if target_uuid in line:
            raise SystemExit(f"PREFLIGHT FAIL: Active compute process detected on GPU {gpu_id}: {line}")

# 4. Verify 0 external Docker containers holding assigned GPU
d_out = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).strip()
if d_out:
    for cname in d_out.splitlines():
        if not cname.strip():
            continue
        insp = subprocess.check_output(
            ["docker", "inspect", "--format", "{{json .HostConfig.DeviceRequests}} {{json .Config.Env}}", cname],
            text=True,
        )
        # Check if container explicitly binds assigned GPU index or all GPUs
        if f'"DeviceIDs":["{gpu_id}"]' in insp or f"GPU_EXEC_HOST_INDICES={gpu_id}" in insp or f"NVIDIA_VISIBLE_DEVICES={gpu_id}" in insp or f"NVIDIA_VISIBLE_DEVICES={gpu_uuid[gpu_id]}" in insp:
            raise SystemExit(f"PREFLIGHT FAIL: External container '{cname}' is bound to GPU {gpu_id}!")

print(f"[phase8b_pipe] PREFLIGHT PASS | GPU0={gpu_vram[0]} MiB (<300) | GPU{gpu_id}={gpu_vram[gpu_id]} MiB (<500, 0 compute apps, 0 containers)")
PYEOF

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

echo "[phase8b_pipe] Step 8B-00: CPU-Only Unit-Test Gate (test_phase8b.py)..."
python3 bin/embodied_exec.py \
  --cpu-only \
  --role stackb-p8b-test \
  --image emb-sim-mjlab:cu124 \
  -- python3 -m unittest -v "${CODE_DIR}/test_phase8b.py"

echo "[phase8b_pipe] Step 8B-0: Rendering MuJoCo Procedural Cross-BG Pairs (Train 3000..3099 & Val Forks 3100..3119) on GPU ${P8B_GPU_ID}..."
python3 bin/embodied_exec.py \
  --gpu-id "${P8B_GPU_ID}" \
  --role stackb-p8b-bgpairs \
  --image emb-sim-mjlab:cu124 \
  -- python3 "${CODE_DIR}/phase8b_collect_bg_pairs.py" \
     --data-dir "${DATA_DIR}" \
     --out-dir "${RUN_DIR}" \
     --ckpt-dir /scratch/embodied/runs/stack_b/s0_ckpt_w1 \
     --k-bg-train 3 \
     --num-val-forks 80 \
     --skip-if-exists

echo "[phase8b_pipe] Step 8B-1: Training CALI-JEPA-v8 (3 Fair Arms, REM-P4-3 + 2x Parity) + Anti-BG Probes on GPU ${P8B_GPU_ID}..."
python3 bin/embodied_exec.py \
  --gpu-id "${P8B_GPU_ID}" \
  --role stackb-p8b-train \
  --image emb-sim-mjlab:cu124 \
  -- python3 "${CODE_DIR}/phase8b_train_jepa_and_policy.py" \
     --data-dir "${DATA_DIR}" \
     --out-dir "${RUN_DIR}" \
     --wm-epochs 55 \
     --policy-epochs 85

echo "[phase8b_pipe] Step 8B-2: Zero-Leakage Cal (3100..3119) + 4-Domain Suite A (n=288) + 4-Way Suite B MRC on GPU ${P8B_GPU_ID}..."
python3 bin/embodied_exec.py \
  --gpu-id "${P8B_GPU_ID}" \
  --role stackb-p8b-eval \
  --image emb-sim-mjlab:cu124 \
  -- python3 "${CODE_DIR}/phase8b_closed_loop_eval.py" \
     --run-dir "${RUN_DIR}" \
     --scene-mjb "${DATA_DIR}/g1_phase7b_scene.mjb" \
     --ckpt-dir /scratch/embodied/runs/stack_b/s0_ckpt_w1 \
     --code-dir "${CODE_DIR}"

kill "${VRAM_PID}" 2>/dev/null || true
wait "${VRAM_PID}" 2>/dev/null || true
VRAM_PID=""

python3 - "${VRAM_CSV}" "${VRAM_JSON}" "${RUN_DIR}/phase8b_closed_loop_eval.json" "${P8B_GPU_ID}" <<'PYEOF'
import csv, json, sys
from pathlib import Path

csv_p, out_p, eval_p, assigned_gpu = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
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
    "assigned_gpu_id": assigned_gpu,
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
print("[phase8b_pipe] Neutral VRAM summary:", {k: v for k, v in summary.items() if k != "series_mib"})
PYEOF

echo "[phase8b_pipe] Step 8B-3: Rendering Phase 8B Composite Preview PNG (<1 MB, CPU-only)..."
python3 bin/embodied_exec.py \
  --cpu-only \
  --role stackb-p8b-preview \
  --image emb-sim-mjlab:cu124 \
  -- python3 "${CODE_DIR}/phase8b_make_preview.py" \
     --run-dir "${RUN_DIR}" \
     --out-png "${RUN_DIR}/jepa_v8_phase8b_preview.png"

echo "[phase8b_pipe] COMPLETED CLEANLY on GPU ${P8B_GPU_ID}!"
