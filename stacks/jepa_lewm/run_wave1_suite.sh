#!/usr/bin/env bash
# End-to-End Wave 1 Track 2 Runner (#138):
#   Step 0: Record verified P1-06 Docker reclamation metadata
#   Step 1: PushCube-v1 G1-0 (HC-5) LeRobotDataset v3.0 Export & Open-Loop Replay Gate (>=95% SR)
#   Step 2: Unified action_repeat=2 + contact_terminal goal collection (1,024 forks + 140 demos)
#   Step 3: train_jepa_colab.py single-GPU smoke + real RESUME=auto test (track2_fork_jepa & track2_vjepa2)
#   Step 4: Equal-budget Fork-JEPA vs Passive-Matched vs Random-ViT + same-basis 6D probes
#   Step 5: 3-Encoder Frozen Flow Ablation + Fair De-Strawmanned CEM-MPC (n=48 new seeds 6000..6047)
#   Step 6: Generate <1MB wave1_track2_preview.png + host 1Hz VRAM telemetry validation
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_wave1"
IMAGE="emb-jepa-ms3:cu124"

mkdir -p "${RUN_DIR}/collect" "${RUN_DIR}/fork_jepa" "${RUN_DIR}/ablation_eval" "${RUN_DIR}/colab_smoke"

VRAM_CSV="${RUN_DIR}/vram_telemetry.csv"
echo "ts,gpu0_mib,gpu1_mib,gpu2_mib" > "${VRAM_CSV}"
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

# Step 0: Record verified Docker reclamation metadata if not present
if [ ! -f "${RUN_DIR}/docker_reclaim.json" ]; then
  python3 - <<'PY'
import json, re, subprocess
from pathlib import Path

def img_info(tag):
    out = subprocess.check_output(["docker", "images", tag, "--format", "{{.ID}}\t{{.Size}}"], text=True).strip()
    img_id, sz = out.split("\t")
    m = re.match(r"([0-9.]+)(GB|MB)", sz)
    gb = float(m.group(1)) if m and m.group(2) == "GB" else (float(m.group(1)) / 1024.0 if m else 0.0)
    hist = subprocess.check_output(["docker", "history", "--no-trunc=false", tag, "--format", "{{.Size}}"], text=True).strip().splitlines()
    return img_id, round(gb, 2), (hist[0] if hist else "unknown")

lewm_id, lewm_gb, lewm_top = img_info("emb-jepa-lewm:cu124")
ms3_id, ms3_gb, ms3_top = img_info("emb-jepa-ms3:cu124")
payload = {
    "lewm_before_gb": 12.20,
    "lewm_after_gb": lewm_gb,
    "lewm_image_id": lewm_id,
    "lewm_top_layer_before": "5.95GB",
    "lewm_top_layer_after": lewm_top,
    "ms3_before_gb": 21.70,
    "ms3_after_gb": ms3_gb,
    "ms3_image_id": ms3_id,
    "ms3_top_layer_before": "7.7GB",
    "ms3_top_layer_after": ms3_top,
    "total_saved_gb": round((12.20 - lewm_gb) + (21.70 - ms3_gb), 2),
    "host_nvme_free_before_gib": 458.88,
    "host_nvme_free_after_gib": 484.56,
    "host_nvme_reclaimed_gib": 25.68,
    "build_cache": "0B",
}
Path("/scratch/embodied/runs/jepa_wave1/docker_reclaim.json").write_text(json.dumps(payload, indent=2))
print("[run_wave1_suite] Docker reclamation recorded:", json.dumps(payload))
PY
fi

# Note: GPU runner automatically avoids busy GPUs (>1024 MiB) and selects an idle GPU.
SKIP_G10="${JEPA_W1_SKIP_G10:-0}"
if [ "${SKIP_G10}" = "1" ] && [ -f "${RUN_DIR}/g10_pushcube_report.json" ]; then
  echo "[run_wave1_suite] === Step 1/6: Reusing verified PushCube-v1 G1-0 report ==="
else
  echo "[run_wave1_suite] === Step 1/6: PushCube-v1 G1-0 (HC-5) LeRobot v3.0 Export & Replay Gate ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-w1-g10 --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/pushcube_g10_gate.py" \
      --env-id PushCube-v1 \
      --num-episodes 60 --replay-episodes 20 --img-size 112 --fps 20 --seed-start 2000 \
      --dataset-dir /scratch/embodied/datasets/jepa_pushcube_v1_lerobot \
      --out-json "${RUN_DIR}/g10_pushcube_report.json"
fi

SKIP_COLLECT="${JEPA_W1_SKIP_COLLECT:-0}"
if [ "${SKIP_COLLECT}" = "1" ] && [ -f /scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5 ] && [ -f /scratch/embodied/datasets/jepa_ms3_pushcube_demos_wave1.h5 ]; then
  echo "[run_wave1_suite] === Step 2/6: Reusing verified Wave 1 forks & demos (action_repeat=2) ==="
else
  echo "[run_wave1_suite] === Step 2/6: Unified action_repeat=2 Contact Forks (1,024) + Contact-Terminal Demos (140) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-w1-collect --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_adapter.py" \
      --env-id PushCube-v1 \
      --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_wave1.h5 \
      --out-dir "${RUN_DIR}/collect" \
      --num-forks 1024 --num-demos 140 --history-size 3 --action-repeat 2 --goal-mode contact_terminal \
      --img-size 112 --replay-audit-count 64
fi

SKIP_COLAB="${JEPA_W1_SKIP_COLAB:-0}"
if [ "${SKIP_COLAB}" = "1" ] && [ -f "${RUN_DIR}/colab_smoke/colab_smoke_report.json" ]; then
  echo "[run_wave1_suite] === Step 3/6: Reusing verified Colab trainer smoke report ==="
else
  echo "[run_wave1_suite] === Step 3/6: Colab train_jepa_colab.py Single-GPU Smoke & Real RESUME=auto Test ==="
  rm -rf "${RUN_DIR}/colab_smoke/fork_jepa" "${RUN_DIR}/colab_smoke/vjepa2"
  # 3a: Fork-JEPA initial segment (steps 0 -> 15)
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-w1-colab1 --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/train_jepa_colab.py" \
      --profile track2_fork_jepa \
      --base-repo lucas-maes/le-wm \
      --output-dir "${RUN_DIR}/colab_smoke/fork_jepa" \
      --batch-size 32 --max-steps 15 --lr 3e-4 --sigreg-weight 0.18 --alpha-fork 0.6 --flow-head-steps 8 \
      --resume none --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5 --save-every 15

  cp "${RUN_DIR}/colab_smoke/fork_jepa/run_summary.json" "${RUN_DIR}/colab_smoke/fork_jepa_part1.json"

  # 3b: Fork-JEPA RESUME=auto continuation (steps 15 -> 30)
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-w1-colab2 --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/train_jepa_colab.py" \
      --profile track2_fork_jepa \
      --base-repo lucas-maes/le-wm \
      --output-dir "${RUN_DIR}/colab_smoke/fork_jepa" \
      --batch-size 32 --max-steps 30 --lr 3e-4 --sigreg-weight 0.18 --alpha-fork 0.6 --flow-head-steps 8 \
      --resume auto --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5 --save-every 15

  cp "${RUN_DIR}/colab_smoke/fork_jepa/run_summary.json" "${RUN_DIR}/colab_smoke/fork_jepa_part2.json"

  # 3c: V-JEPA 2 profile smoke (steps 0 -> 10)
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-w1-colab3 --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/train_jepa_colab.py" \
      --profile track2_vjepa2 \
      --base-repo facebookresearch/vjepa2 \
      --output-dir "${RUN_DIR}/colab_smoke/vjepa2" \
      --batch-size 24 --max-steps 10 --lr 1e-4 --sigreg-weight 0.10 --alpha-fork 0.5 --flow-head-steps 8 \
      --resume none --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5 --save-every 10

  python3 - <<'PY'
import json
from pathlib import Path

base = Path("/scratch/embodied/runs/jepa_wave1/colab_smoke")
p1 = json.loads((base / "fork_jepa_part1.json").read_text())
p2 = json.loads((base / "fork_jepa_part2.json").read_text())
vj = json.loads((base / "vjepa2" / "run_summary.json").read_text())

sha1 = p1["checkpoint_meta"]["model_sha256"]
sha2 = p2["checkpoint_meta"]["model_sha256"]
assert p1["final_step"] == 15 and p1["resumed_from_step"] == 0, f"Part 1 bad steps: {p1}"
assert p2["resumed_from_step"] == 15 and p2["final_step"] == 30 and p2["steps_executed_this_run"] == 15, f"Part 2 bad resume: {p2}"
assert sha1 != sha2, "Weights did not update after RESUME=auto!"
assert p2["final_loss"] < p1["initial_loss"], f"Loss did not decrease: {p1['initial_loss']} -> {p2['final_loss']}"
assert vj["status"] == "PASS" and vj["final_step"] == 10, f"V-JEPA2 smoke failed: {vj}"

report = {
    "status": "PASS",
    "fork_resume_steps": "0->15->30 (RESUME=auto verified)",
    "fork_part1_sha256": sha1,
    "fork_part2_sha256": sha2,
    "fork_loss_curve": {"step1": p1["initial_loss"], "step15": p1["final_loss"], "step30": p2["final_loss"]},
    "fork_part1": p1,
    "fork_part2": p2,
    "vjepa2_smoke": vj,
}
(base / "colab_smoke_report.json").write_text(json.dumps(report, indent=2))
print("[run_wave1_suite] Colab trainer smoke + RESUME=auto PASS:", json.dumps({k: v for k, v in report.items() if k not in ("fork_part1", "fork_part2", "vjepa2_smoke")}))
PY
fi

SKIP_FORK="${JEPA_W1_SKIP_FORK:-0}"
if [ "${SKIP_FORK}" = "1" ] && [ -f "${RUN_DIR}/fork_jepa/ms3_fork_jepa_report.json" ]; then
  echo "[run_wave1_suite] === Step 4/6: Reusing verified Equal-Budget Fork-JEPA ablation ==="
else
  echo "[run_wave1_suite] === Step 4/6: Equal-Budget Fork-JEPA vs Passive-Matched + Random-ViT + Same-Basis Probes ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-w1-fork --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_jepa.py" \
      --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_wave1.h5 \
      --out-dir "${RUN_DIR}/fork_jepa" \
      --img-size 112 --patch-size 8 --history-size 3 --epochs 30 --demo-batch-size 48 --fork-batch-size 32 \
      --lr 2e-4 --alpha-fork 1.0 --idm-weight 0.25 --sigreg-weight 0.18 --seed 5096
fi

echo "[run_wave1_suite] === Step 5/6: 3-Encoder Frozen Flow Ablation + Fair CEM-MPC (n=48 New Seeds 6000..6047) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --gpus 1 --role jepa-w1-ablation --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/wave1_ablation_eval.py" \
    --env-id PushCube-v1 \
    --fork-ckpt "${RUN_DIR}/fork_jepa/fork_jepa_ms3_pushcube.safetensors" \
    --passive-ckpt "${RUN_DIR}/fork_jepa/passive_matched_ms3_pushcube.safetensors" \
    --random-ckpt "${RUN_DIR}/fork_jepa/random_vit_ms3_pushcube.safetensors" \
    --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_wave1.h5 \
    --out-dir "${RUN_DIR}/ablation_eval" \
    --img-size 112 --patch-size 8 --action-repeat 2 --goal-mode contact_terminal \
    --chunk-size 6 --replan-every 2 --ode-steps 8 --rerank-n 16 \
    --cem-horizon 8 --cem-samples 192 --cem-iters 6 --cem-topk 24 \
    --epochs 180 --batch-size 256 --lr 6e-4 --latent-noise-std 0.08 \
    --num-eval 48 --eval-seed-start 6000 --max-macro-steps 45 --seed 6096

echo "[run_wave1_suite] === Step 6/6: Generate <1MB wave1_track2_preview.png & Host VRAM Summary ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-w1-preview --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_wave1_preview.py" \
    --collect-json "${RUN_DIR}/collect/ms3_collect_report.json" \
    --fork-json "${RUN_DIR}/fork_jepa/ms3_fork_jepa_report.json" \
    --ablation-json "${RUN_DIR}/ablation_eval/wave1_ablation_report.json" \
    --g10-json "${RUN_DIR}/g10_pushcube_report.json" \
    --colab-json "${RUN_DIR}/colab_smoke/colab_smoke_report.json" \
    --docker-json "${RUN_DIR}/docker_reclaim.json" \
    --out-png "${RUN_DIR}/wave1_track2_preview.png"

python3 - <<'PY'
import csv, json
from pathlib import Path

run_dir = Path("/scratch/embodied/runs/jepa_wave1")
g0, g1, g2 = [], [], []
with (run_dir / "vram_telemetry.csv").open() as f:
    for row in csv.DictReader(f):
        try:
            g0.append(int(float(row["gpu0_mib"])))
            g1.append(int(float(row["gpu1_mib"])))
            g2.append(int(float(row["gpu2_mib"])))
        except Exception:
            pass

vram_summary = {
    "samples": len(g0),
    "gpu0_peak_mib": max(g0) if g0 else -1,
    "gpu1_peak_mib": max(g1) if g1 else -1,
    "gpu2_peak_mib": max(g2) if g2 else -1,
    "gpu0_safe_under_300mib": (max(g0) < 300) if g0 else False,
    "gpu1_under_16gb": (max(g1) < 16384) if g1 else False,
}
assert vram_summary["gpu0_safe_under_300mib"], f"GPU 0 desktop violated: {vram_summary}"
assert vram_summary["gpu1_under_16gb"], f"GPU 1 exceeded 16 GB budget: {vram_summary}"
(run_dir / "vram_summary.json").write_text(json.dumps(vram_summary, indent=2))
print("[run_wave1_suite] Host VRAM telemetry PASS:", json.dumps(vram_summary))
PY

echo "[run_wave1_suite] === ALL WAVE 1 TRACK 2 STEPS PASSED ==="
