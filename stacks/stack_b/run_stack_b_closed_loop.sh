#!/usr/bin/env bash
# Dual-GPU Multi-Frequency Humanoid Closed-Loop & n=12 STO Stress Orchestrator (Wave 1):
#   - GPU 1: emb-sim-mjlab:cu124 (Deterministic S2/S1 RPC Interface Stub, alias `s2s1` on `emb-net`)
#   - GPU 2: emb-sim-mjlab:cu124 (S0 50 Hz RL -> 200 Hz PD + S0-Local <50ms STO FSM, 24 loco + 12 E-Stop eps)
#   - GPU 0: UNTOUCHED desktop guard (monitored at 1 Hz via nvidia-smi, hard check < 300 MiB)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/stack_b"
LOG_DIR="/scratch/embodied/stacks/stack_b/logs"
CKPT_DIR="${1:-${RUN_DIR}/s0_ckpt_w1}"
EVAL_JSON="${2:-${RUN_DIR}/closed_loop_eval_w1.json}"
FRAMES_DIR="${RUN_DIR}/frames_wave1"
READY_FILE="${RUN_DIR}/s2s1_ready_w1.json"
SRV_SUMMARY="${RUN_DIR}/s2s1_server_summary_w1.json"
VRAM_LOG="${RUN_DIR}/vram_telemetry_w1.jsonl"

mkdir -p "${RUN_DIR}" "${LOG_DIR}" "${FRAMES_DIR}"
rm -f "${READY_FILE}" "${SRV_SUMMARY}" "${VRAM_LOG}"

S2S1_PID=""
VRAM_PID=""

cleanup() {
  local rc=$?
  set +e
  if [[ -n "${VRAM_PID}" ]] && kill -0 "${VRAM_PID}" 2>/dev/null; then
    kill "${VRAM_PID}" 2>/dev/null || true
    wait "${VRAM_PID}" 2>/dev/null || true
  fi
  if [[ -n "${S2S1_PID}" ]] && kill -0 "${S2S1_PID}" 2>/dev/null; then
    echo "[run_stack_b_closed_loop] Stopping GPU 1 S2/S1 RPC stub (PID=${S2S1_PID})..."
    kill -TERM "${S2S1_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "${S2S1_PID}" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "${S2S1_PID}" 2>/dev/null || true
    wait "${S2S1_PID}" 2>/dev/null || true
  fi
  docker rm -f emb_job_stackb_s2s1 emb_job_stackb_s0 >/dev/null 2>&1 || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# 1. Launch GPU 1 S2/S1 Deterministic RPC Stub via Wave 0 hardened embodied_exec.py
echo "[run_stack_b_closed_loop] Launching GPU 1 S2/S1 RPC stub (alias=s2s1, net=emb-net)..."
cd "${WORKSPACE_ROOT}"
python3 bin/embodied_exec.py \
  --gpu-id 1 \
  --role stackb-s2s1 \
  --name emb_job_stackb_s2s1 \
  --image emb-sim-mjlab:cu124 \
  --network emb-net \
  --network-alias s2s1 \
  -- python3 stacks/stack_b/s2_s1_server.py \
     --host 0.0.0.0 \
     --ws-port 8010 \
     --zmq-port 5565 \
     --ready-file "${READY_FILE}" \
     --summary-file "${SRV_SUMMARY}" \
  > "${LOG_DIR}/s2_s1_server_w1.log" 2>&1 &
S2S1_PID=$!

READY_OK=0
for _ in $(seq 1 120); do
  if [[ -f "${READY_FILE}" ]]; then
    READY_OK=1
    break
  fi
  if ! kill -0 "${S2S1_PID}" 2>/dev/null; then
    echo "[run_stack_b_closed_loop] ERROR: S2/S1 stub exited prematurely!" >&2
    cat "${LOG_DIR}/s2_s1_server_w1.log" >&2
    exit 1
  fi
  sleep 0.5
done
if [[ "${READY_OK}" != "1" ]]; then
  echo "[run_stack_b_closed_loop] ERROR: timed out waiting for S2/S1 stub." >&2
  cat "${LOG_DIR}/s2_s1_server_w1.log" >&2
  exit 1
fi
echo "[run_stack_b_closed_loop] S2/S1 RPC stub READY on GPU 1!"

# 2. Start 1 Hz 3-GPU nvidia-smi VRAM telemetry sampler
(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    line="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';' | sed 's/;$//')"
    echo "{\"ts\":\"${ts}\",\"raw\":\"${line}\"}" >> "${VRAM_LOG}"
    sleep 1
  done
) &
VRAM_PID=$!

# 3. Run GPU 2 S0 closed-loop client (24 loco + 12 multi-condition E-Stop stress episodes)
echo "[run_stack_b_closed_loop] Launching GPU 2 S0 client (ckpt=${CKPT_DIR}, 24 loco + 12 E-Stop)..."
python3 bin/embodied_exec.py \
  --gpu-id 2 \
  --role stackb-s0 \
  --name emb_job_stackb_s0 \
  --image emb-sim-mjlab:cu124 \
  --network emb-net \
  -- python3 stacks/stack_b/s0_closed_loop_client.py \
     --ckpt-dir "${CKPT_DIR}" \
     --zmq-url tcp://s2s1:5565 \
     --ws-url ws://s2s1:8010 \
     --num-loco-episodes 24 \
     --ep-duration-s 6.0 \
     --frames-dir "${FRAMES_DIR}" \
     --out-json "${EVAL_JSON}"

# 4. Stop VRAM sampler & shut down S2/S1 stub cleanly
kill "${VRAM_PID}" 2>/dev/null || true
wait "${VRAM_PID}" 2>/dev/null || true
VRAM_PID=""

kill -TERM "${S2S1_PID}" 2>/dev/null || true
wait "${S2S1_PID}" 2>/dev/null || true
S2S1_PID=""

# 5. Merge 1 Hz VRAM telemetry & ensure non-empty server summary into EVAL_JSON
python3 - "${EVAL_JSON}" "${SRV_SUMMARY}" "${VRAM_LOG}" <<'PYEOF'
import json, sys
from pathlib import Path

eval_path = Path(sys.argv[1])
srv_path = Path(sys.argv[2])
vram_path = Path(sys.argv[3])

eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
if (not eval_doc.get("s2s1_server_summary")) and srv_path.exists():
    eval_doc["s2s1_server_summary"] = json.loads(srv_path.read_text(encoding="utf-8"))

peaks = {0: 0, 1: 0, 2: 0}
series = {0: [], 1: [], 2: []}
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
                if gid in peaks:
                    series[gid].append(mem)
                    if mem > peaks[gid]:
                        peaks[gid] = mem

eval_doc["gpu_vram_telemetry"] = {
    "samples": samples,
    "gpu2_vram_peak_mib": peaks[2],
    "gpu1_vram_peak_mib": peaks[1],
    "gpu0_vram_peak_mib": peaks[0],
    "gpu0_desktop_safe_under_300mib": peaks[0] < 300,
    "series_mib": {"gpu0": series[0], "gpu1": series[1], "gpu2": series[2]},
}
eval_path.write_text(json.dumps(eval_doc, indent=2, ensure_ascii=False), encoding="utf-8")
print("[run_stack_b_closed_loop] Merged VRAM telemetry:", {k: v for k, v in eval_doc["gpu_vram_telemetry"].items() if k != "series_mib"})
print("[run_stack_b_closed_loop] Non-empty s2s1_server_summary:", bool(eval_doc.get("s2s1_server_summary")))
PYEOF

echo "[run_stack_b_closed_loop] COMPLETED CLEANLY!"
