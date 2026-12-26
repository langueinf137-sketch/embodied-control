#!/usr/bin/env bash
# Dual-GPU Decoupled RPC Closed-Loop MVP Orchestrator:
#   - GPU 1: emb-policy-a:cu124 (real neural policy server, network alias `policy` on `emb-net`)
#   - GPU 2: emb-sim-ms3:cu124  (ManiSkill 3 PickCube-v1 RPC client, >=20 continuous episodes)
#   - GPU 0: UNTOUCHED desktop guard (monitored continuously via nvidia-smi)
# All containers launched strictly via bin/embodied_exec.py (no -d/--detach, no /tmp mount),
# guaranteed lock & container cleanup via trap.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/stack_a"
LOG_DIR="/scratch/embodied/stacks/stack_a/logs"
CKPT_DIR="${RUN_DIR}/policy_ckpt"
READY_FILE="${RUN_DIR}/policy_ready.json"
SRV_SUMMARY="${RUN_DIR}/policy_server_summary.json"
EVAL_JSON="${RUN_DIR}/phase1_stack_a_eval.json"
VRAM_LOG="${RUN_DIR}/vram_telemetry.jsonl"
PREVIEW_PNG="${RUN_DIR}/phase1_stack_a_preview.png"

mkdir -p "${RUN_DIR}" "${LOG_DIR}"
rm -f "${READY_FILE}" "${SRV_SUMMARY}" "${VRAM_LOG}"

POLICY_PID=""
VRAM_PID=""

cleanup() {
  local rc=$?
  set +e
  if [[ -n "${VRAM_PID}" ]] && kill -0 "${VRAM_PID}" 2>/dev/null; then
    kill "${VRAM_PID}" 2>/dev/null || true
    wait "${VRAM_PID}" 2>/dev/null || true
  fi
  if [[ -n "${POLICY_PID}" ]] && kill -0 "${POLICY_PID}" 2>/dev/null; then
    echo "[run_rpc_mvp] Stopping policy server (PID=${POLICY_PID})..."
    kill -TERM "${POLICY_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "${POLICY_PID}" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "${POLICY_PID}" 2>/dev/null || true
    wait "${POLICY_PID}" 2>/dev/null || true
  fi
  docker rm -f emb_job_stacka_policy emb_job_stacka_sim >/dev/null 2>&1 || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# 1. Start isolated policy server on GPU 1 via embodied_exec.py (foreground child inside this script)
echo "[run_rpc_mvp] Launching emb-policy-a:cu124 on GPU 1 (alias=policy, net=emb-net)..."
cd "${WORKSPACE_ROOT}"
python3 bin/embodied_exec.py \
  --gpu-id 1 \
  --role stacka-policy \
  --name emb_job_stacka_policy \
  --image emb-policy-a:cu124 \
  --network emb-net \
  --network-alias policy \
  -- python3 stacks/stack_a/policy_server.py \
     --checkpoint-dir "${CKPT_DIR}" \
     --host 0.0.0.0 \
     --ws-port 8000 \
     --zmq-port 5555 \
     --ready-file "${READY_FILE}" \
     --summary-file "${SRV_SUMMARY}" \
  > "${LOG_DIR}/policy_server.log" 2>&1 &
POLICY_PID=$!

# 2. Wait for policy server readiness file (max 60s)
echo "[run_rpc_mvp] Waiting for policy server readiness..."
READY_OK=0
for _ in $(seq 1 120); do
  if [[ -f "${READY_FILE}" ]]; then
    READY_OK=1
    break
  fi
  if ! kill -0 "${POLICY_PID}" 2>/dev/null; then
    echo "[run_rpc_mvp] ERROR: policy server exited prematurely!" >&2
    cat "${LOG_DIR}/policy_server.log" >&2
    exit 1
  fi
  sleep 0.5
done
if [[ "${READY_OK}" != "1" ]]; then
  echo "[run_rpc_mvp] ERROR: timed out waiting for policy server readiness." >&2
  cat "${LOG_DIR}/policy_server.log" >&2
  exit 1
fi
echo "[run_rpc_mvp] Policy server ready on GPU 1!"

# 3. Start lightweight nvidia-smi VRAM telemetry sampler (GPU 0, 1, 2 every 1s)
(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    line="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';' | sed 's/;$//')"
    echo "{\"ts\":\"${ts}\",\"raw\":\"${line}\"}" >> "${VRAM_LOG}"
    sleep 1
  done
) &
VRAM_PID=$!

# 4. Run ManiSkill 3 RPC evaluation client on GPU 2 via embodied_exec.py (>= 20 continuous episodes)
echo "[run_rpc_mvp] Launching emb-sim-ms3:cu124 RPC client on GPU 2 (20 continuous episodes)..."
python3 bin/embodied_exec.py \
  --gpu-id 2 \
  --role stacka-sim \
  --name emb_job_stacka_sim \
  --image emb-sim-ms3:cu124 \
  --network emb-net \
  -- python3 stacks/stack_a/rpc_eval_client.py \
     --ws-url ws://policy:8000 \
     --zmq-url tcp://policy:5555 \
     --num-episodes 20 \
     --max-steps 110 \
     --replan-every 2 \
     --ensemble-k 0.03 \
     --seed-start 5000 \
     --eval-dataset-dir "${RUN_DIR}/eval_lerobot_v3" \
     --preview-png "${PREVIEW_PNG}" \
     --out-json "${EVAL_JSON}"

# 5. Stop VRAM sampler & gracefully shut down policy server so policy_server_summary.json flushes
kill "${VRAM_PID}" 2>/dev/null || true
wait "${VRAM_PID}" 2>/dev/null || true
VRAM_PID=""

kill -TERM "${POLICY_PID}" 2>/dev/null || true
wait "${POLICY_PID}" 2>/dev/null || true
POLICY_PID=""

# 6. Merge host nvidia-smi VRAM peaks (GPU 2, GPU 1, GPU 0) + server summary into EVAL_JSON & embodied_runs.jsonl
python3 - <<'PYEOF'
import json, time
from pathlib import Path

run_dir = Path("/scratch/embodied/runs/stack_a")
eval_path = run_dir / "phase1_stack_a_eval.json"
srv_path = run_dir / "policy_server_summary.json"
vram_path = run_dir / "vram_telemetry.jsonl"
runs_jsonl = Path("/scratch/embodied/runs/embodied_runs.jsonl")

eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
srv_doc = json.loads(srv_path.read_text(encoding="utf-8")) if srv_path.exists() else {}

peaks = {0: 0, 1: 0, 2: 0}
samples = 0
if vram_path.exists():
    for line in vram_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        samples += 1
        for entry in row["raw"].split(";"):
            parts = [p.strip() for p in entry.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                gid = int(parts[0])
                mem = int(float(parts[1]))
                if gid in peaks and mem > peaks[gid]:
                    peaks[gid] = mem

eval_doc["policy_server_summary"] = srv_doc
eval_doc["gpu_vram_telemetry"] = {
    "samples": samples,
    "gpu2_vram_peak_mib": peaks[2],
    "gpu1_vram_peak_mib": peaks[1],
    "gpu0_vram_peak_mib": peaks[0],
    "gpu0_desktop_safe_under_300mib": peaks[0] < 300,
}
eval_path.write_text(json.dumps(eval_doc, indent=2, ensure_ascii=False), encoding="utf-8")

# Append audit record per THIRD_PARTY_NOTICES.md Section 3
audit_row = {
    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "phase": "phase1_stack_a_mvp",
    "task_id": eval_doc["task_id"],
    "license_tier": eval_doc["license_tier"],
    "upstream_commits": {
        "mani_skill": "3.0.1",
        "lerobot": "0.4.4",
        "policy_weights_sha256": eval_doc["policy_handshake"].get("weights_sha256", ""),
    },
    "metrics": eval_doc["metrics"],
    "gpu_vram_telemetry": eval_doc["gpu_vram_telemetry"],
    "status": eval_doc["status"],
}
with open(runs_jsonl, "a", encoding="utf-8") as f:
    f.write(json.dumps(audit_row, ensure_ascii=False) + "\n")

print("[run_rpc_mvp] Final merged telemetry:", json.dumps(eval_doc["gpu_vram_telemetry"]))
PYEOF

echo "[run_rpc_mvp] COMPLETED CLEANLY!"
