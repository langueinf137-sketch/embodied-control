#!/usr/bin/env bash
# Stage B Dual-GPU Online Simulation RL Orchestrator:
#   - GPU 1: emb-policy-a:vla-cu124 (SmolVLA-450M LoRA + RLinf-aligned PPO/GRPO + AWR Learner, alias=policy)
#   - GPU 2: emb-sim-ms3:cu124      (8-parallel OOD PickCube-v1 online rollout worker, seeds 2000..2999)
#   - GPU 0: UNTOUCHED desktop guard (<300 MiB, monitored at 1 Hz)
set -euo pipefail

SFT_CKPT_DIR="${1:-/scratch/embodied/runs/stack_a/phase2_sft_ckpt}"
RL_CKPT_DIR="${2:-/scratch/embodied/runs/stack_a/phase2_rl_ckpt}"
RL_LOG_JSON="${3:-/scratch/embodied/runs/stack_a/phase2_online_rl_log.json}"
ROUNDS="${ROUNDS:-8}"
WAVES_PER_ROUND="${WAVES_PER_ROUND:-3}"
NUM_ENVS="${NUM_ENVS:-8}"
AWR_LORA_STEPS="${AWR_LORA_STEPS:-20}"
SIM_VRAM_THRESH="${SIM_VRAM_THRESH:-14000}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/stack_a"
LOG_DIR="/scratch/embodied/stacks/stack_a/logs"
READY_FILE="${RUN_DIR}/p2_rl_ready.json"
SRV_SUMMARY="${RUN_DIR}/p2_rl_srv.json"
VRAM_LOG="${RUN_DIR}/p2_rl_vram.jsonl"

mkdir -p "${RUN_DIR}" "${LOG_DIR}" "${RL_CKPT_DIR}"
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
  docker rm -f emb_job_p2_rl_learner emb_job_p2_rl_rollout >/dev/null 2>&1 || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

cd "${WORKSPACE_ROOT}"
echo "[p2_rl] Launching SmolVLA-450M Online RL Learner on GPU 1 (init=${SFT_CKPT_DIR})..."
python3 bin/embodied_exec.py \
  --gpu-id 1 \
  --role p2-rl-learner \
  --name emb_job_p2_rl_learner \
  --image emb-policy-a:vla-cu124 \
  --network emb-net \
  --network-alias policy \
  -- python3 stacks/stack_a/vla_policy_server.py \
     --checkpoint-dir "${SFT_CKPT_DIR}" \
     --host 0.0.0.0 \
     --ws-port 8000 \
     --zmq-port 5555 \
     --ready-file "${READY_FILE}" \
     --summary-file "${SRV_SUMMARY}" \
     --enable-rl-learner \
     --sft-anchor-dataset /scratch/embodied/datasets/stack_a_pickcube_v1 \
     --sft-anchor-episodes 40 \
     --ppo-lr 3e-5 \
     --lora-rl-lr 1e-4 \
     --awr-lora-steps "${AWR_LORA_STEPS}" \
     --num-flow-steps 5 \
  > "${LOG_DIR}/p2_rl_learner.log" 2>&1 &
POLICY_PID=$!

READY_OK=0
for _ in $(seq 1 180); do
  if [[ -f "${READY_FILE}" ]]; then
    READY_OK=1
    break
  fi
  if ! kill -0 "${POLICY_PID}" 2>/dev/null; then
    echo "[p2_rl] ERROR: RL learner server exited prematurely!" >&2
    cat "${LOG_DIR}/p2_rl_learner.log" >&2
    exit 1
  fi
  sleep 0.5
done
if [[ "${READY_OK}" != "1" ]]; then
  echo "[p2_rl] ERROR: timed out waiting for RL learner readiness!" >&2
  cat "${LOG_DIR}/p2_rl_learner.log" >&2
  exit 1
fi
echo "[p2_rl] RL Learner ready on GPU 1!"

(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    line="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';' | sed 's/;$//')"
    echo "{\"ts\":\"${ts}\",\"raw\":\"${line}\"}" >> "${VRAM_LOG}"
    sleep 1
  done
) &
VRAM_PID=$!

echo "[p2_rl] Launching ManiSkill 3 Online RL Rollout Worker on GPU 2 (${ROUNDS} rounds x $((WAVES_PER_ROUND * NUM_ENVS)) eps)..."
python3 bin/embodied_exec.py \
  --gpu-id 2 \
  --vram-busy-threshold-mib "${SIM_VRAM_THRESH}" \
  --role p2-rl-rollout \
  --name emb_job_p2_rl_rollout \
  --image emb-sim-ms3:cu124 \
  --network emb-net \
  -- python3 stacks/stack_a/online_rl_rollout.py \
     --ws-url ws://policy:8000 \
     --rounds "${ROUNDS}" \
     --waves-per-round "${WAVES_PER_ROUND}" \
     --num-envs "${NUM_ENVS}" \
     --group-size 4 \
     --max-steps 96 \
     --replan-every 4 \
     --rl-seed-start 2000 \
     --rl-seed-end 2999 \
     --out-ckpt-dir "${RL_CKPT_DIR}" \
     --out-log-json "${RL_LOG_JSON}"

kill "${VRAM_PID}" 2>/dev/null || true
wait "${VRAM_PID}" 2>/dev/null || true
VRAM_PID=""

kill -TERM "${POLICY_PID}" 2>/dev/null || true
wait "${POLICY_PID}" 2>/dev/null || true
POLICY_PID=""

python3 - "${RL_LOG_JSON}" "${SRV_SUMMARY}" "${VRAM_LOG}" <<'PYEOF'
import json, sys
from pathlib import Path

rl_path, srv_path, vram_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
doc = json.loads(rl_path.read_text(encoding="utf-8"))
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

doc["learner_server_summary"] = srv
doc["gpu_vram_telemetry"] = {
    "samples": samples,
    "gpu2_vram_peak_mib": peaks[2],
    "gpu1_vram_peak_mib": peaks[1],
    "gpu0_vram_peak_mib": peaks[0],
    "gpu0_desktop_safe_under_300mib": peaks[0] < 300,
}
rl_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
print("[p2_rl] Merged VRAM telemetry:", json.dumps(doc["gpu_vram_telemetry"]))
PYEOF
echo "[p2_rl] STAGE B ONLINE RL COMPLETED CLEANLY!"
