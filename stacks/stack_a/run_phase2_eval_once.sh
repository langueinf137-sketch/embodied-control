#!/usr/bin/env bash
# Dual-GPU Decoupled OOD Evaluation Orchestrator for Phase 2 Track 1:
#   Usage: run_phase2_eval_once.sh <label> <ckpt_dir> <out_json> [keyframes_npz]
set -euo pipefail

LABEL="${1:?Usage: run_phase2_eval_once.sh <label> <ckpt_dir> <out_json> [keyframes_npz]}"
CKPT_DIR="${2:?Missing ckpt_dir}"
OUT_JSON="${3:?Missing out_json}"
KEYFRAMES_NPZ="${4:-}"
NUM_EPISODES="${NUM_EPISODES:-64}"
SEED_START="${SEED_START:-7000}"
SIM_VRAM_THRESH="${SIM_VRAM_THRESH:-14000}"
MERGE_FLAGS="${MERGE_FLAGS:---merge-lora --fast-bf16 --compile-denoise}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/stack_a"
LOG_DIR="/scratch/embodied/stacks/stack_a/logs"
READY_FILE="${RUN_DIR}/p2_eval_${LABEL}_ready.json"
SRV_SUMMARY="${RUN_DIR}/p2_eval_${LABEL}_srv.json"
VRAM_LOG="${RUN_DIR}/p2_eval_${LABEL}_vram.jsonl"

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
    kill -TERM "${POLICY_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "${POLICY_PID}" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "${POLICY_PID}" 2>/dev/null || true
    wait "${POLICY_PID}" 2>/dev/null || true
  fi
  docker rm -f "emb_job_p2_policy_${LABEL}" "emb_job_p2_sim_${LABEL}" >/dev/null 2>&1 || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

cd "${WORKSPACE_ROOT}"
echo "[p2_eval:${LABEL}] Launching emb-policy-a:vla-cu124 on GPU 1 (ckpt=${CKPT_DIR})..."
python3 bin/embodied_exec.py \
  --gpu-id 1 \
  --role "p2-policy-${LABEL}" \
  --name "emb_job_p2_policy_${LABEL}" \
  --image emb-policy-a:vla-cu124 \
  --network emb-net \
  --network-alias policy \
  -- python3 stacks/stack_a/vla_policy_server.py \
     --checkpoint-dir "${CKPT_DIR}" \
     --host 0.0.0.0 \
     --ws-port 8000 \
     --zmq-port 5555 \
     --ready-file "${READY_FILE}" \
     --summary-file "${SRV_SUMMARY}" \
     --num-flow-steps 5 \
     ${MERGE_FLAGS} \
  > "${LOG_DIR}/p2_policy_${LABEL}.log" 2>&1 &
POLICY_PID=$!

READY_OK=0
for _ in $(seq 1 480); do
  if [[ -f "${READY_FILE}" ]]; then
    READY_OK=1
    break
  fi
  if ! kill -0 "${POLICY_PID}" 2>/dev/null; then
    echo "[p2_eval:${LABEL}] ERROR: policy server exited early!" >&2
    cat "${LOG_DIR}/p2_policy_${LABEL}.log" >&2
    exit 1
  fi
  sleep 0.5
done
if [[ "${READY_OK}" != "1" ]]; then
  echo "[p2_eval:${LABEL}] ERROR: policy server readiness timeout!" >&2
  cat "${LOG_DIR}/p2_policy_${LABEL}.log" >&2
  exit 1
fi
echo "[p2_eval:${LABEL}] Policy server ready on GPU 1!"

(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    line="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';' | sed 's/;$//')"
    echo "{\"ts\":\"${ts}\",\"raw\":\"${line}\"}" >> "${VRAM_LOG}"
    sleep 1
  done
) &
VRAM_PID=$!

EXTRA_KF=()
if [[ -n "${KEYFRAMES_NPZ}" ]]; then
  EXTRA_KF=(--save-keyframes-npz "${KEYFRAMES_NPZ}")
fi

echo "[p2_eval:${LABEL}] Launching emb-sim-ms3:cu124 OOD eval client on GPU 2 (${NUM_EPISODES} eps, seeds ${SEED_START}..)..."
python3 bin/embodied_exec.py \
  --gpu-id 2 \
  --vram-busy-threshold-mib "${SIM_VRAM_THRESH}" \
  --role "p2-sim-${LABEL}" \
  --name "emb_job_p2_sim_${LABEL}" \
  --image emb-sim-ms3:cu124 \
  --network emb-net \
  -- python3 stacks/stack_a/vla_rpc_eval.py \
     --label "${LABEL}" \
     --ws-url ws://policy:8000 \
     --zmq-url tcp://policy:5555 \
     --num-episodes "${NUM_EPISODES}" \
     --max-steps 104 \
     --replan-every 4 \
     --ensemble-k 0.03 \
     --seed-start "${SEED_START}" \
     "${EXTRA_KF[@]}" \
     --out-json "${OUT_JSON}"

kill "${VRAM_PID}" 2>/dev/null || true
wait "${VRAM_PID}" 2>/dev/null || true
VRAM_PID=""

kill -TERM "${POLICY_PID}" 2>/dev/null || true
wait "${POLICY_PID}" 2>/dev/null || true
POLICY_PID=""

python3 - "${OUT_JSON}" "${SRV_SUMMARY}" "${VRAM_LOG}" <<'PYEOF'
import json, sys
from pathlib import Path

eval_path, srv_path, vram_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
doc = json.loads(eval_path.read_text(encoding="utf-8"))
srv = json.loads(srv_path.read_text(encoding="utf-8")) if srv_path.exists() else {}
peaks = {0: 0, 1: 0, 2: 0}
samples = 0
if vram_path.exists():
    for line in vram_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        samples += 1
        row = json.loads(line)
        for entry in row["raw"].split(";"):
            parts = [p.strip() for p in entry.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                gid, mem = int(parts[0]), int(float(parts[1]))
                if gid in peaks and mem > peaks[gid]:
                    peaks[gid] = mem

doc["policy_server_summary"] = srv
doc["gpu_vram_telemetry"] = {
    "samples": samples,
    "gpu2_vram_peak_mib": peaks[2],
    "gpu1_vram_peak_mib": peaks[1],
    "gpu0_vram_peak_mib": peaks[0],
    "gpu0_desktop_safe_under_300mib": peaks[0] < 300,
}
eval_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
print("[p2_eval] Merged VRAM telemetry:", json.dumps(doc["gpu_vram_telemetry"]))
PYEOF
