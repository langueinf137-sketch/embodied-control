#!/usr/bin/env bash
# End-to-End JEPA v2 9-Bug Fix + Exp A (Clean-Room 3-Seed ID+OOD) + Exp B (Equal-SNR Flow + H-Matched WM) Runner (#198)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_v2"
IMAGE="emb-jepa-ms3:cu124"

mkdir -p "${RUN_DIR}/collect" "${RUN_DIR}/exp_a_cleanroom" "${RUN_DIR}/exp_b_wm" "${RUN_DIR}/exp_b_eval"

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

echo "[run_jepa_v2_suite] === Step 0/5: Unit-Test Gate for All 9 Bug Fixes + A1-A4 + Clean-Room Exp A ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --gpus 1 --role jepa-v2-unit --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/test_jepa_v2_fixes.py"

SKIP_COLLECT="${JEPA_V2_SKIP_COLLECT:-0}"
if [ "${SKIP_COLLECT}" = "1" ] \
   && [ -f /scratch/embodied/datasets/jepa_ms3_pushcube_forks_v2.h5 ] \
   && [ -f /scratch/embodied/datasets/jepa_ms3_pushcube_demos_v2.h5 ] \
   && [ -f /scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5 ]; then
  echo "[run_jepa_v2_suite] === Step 1/5: Reusing verified v2 datasets ==="
else
  echo "[run_jepa_v2_suite] === Step 1a/5: Collect v2 112x112 Forks (with ctx_qpos) + Demos (with 16D proprio) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-v2-collect112 --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_adapter.py" \
      --env-id PushCube-v1 \
      --collect-mode both \
      --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_v2.h5 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_v2.h5 \
      --out-dir "${RUN_DIR}/collect/ms3_112" \
      --num-forks 1024 --num-demos 140 --history-size 3 --action-repeat 2 --goal-mode contact_terminal \
      --img-size 112 --replay-audit-count 64 --fork-seed 1000 --demo-seed 2000

  echo "[run_jepa_v2_suite] === Step 1b/5: Collect Exp A 224x224 Demos (200 eps, pure 16D proprio, seeds 3000..3250) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-v2-collect224 --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_adapter.py" \
      --env-id PushCube-v1 \
      --collect-mode demos \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5 \
      --out-dir "${RUN_DIR}/collect/expa_224" \
      --num-demos 200 --action-repeat 2 --goal-mode contact_terminal \
      --img-size 224 --demo-seed 3000
fi

SKIP_EXPA="${JEPA_V2_SKIP_EXPA:-0}"
if [ "${SKIP_EXPA}" = "1" ] && [ -f "${RUN_DIR}/exp_a_cleanroom/exp_a_cleanroom_report.json" ]; then
  echo "[run_jepa_v2_suite] === Step 2/5: Reusing Exp A report ==="
else
  echo "[run_jepa_v2_suite] === Step 2/5: Exp A Clean-Room Pretrained ResNet-18 Spatial BPTT (3 Seeds, ID + Visual OOD) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-v2-expa --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/cleanroom_spatial_bptt.py" \
      --env-id PushCube-v1 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5 \
      --resnet-weights /scratch/embodied/torch_cache/hub/checkpoints/resnet18_tv_in1k.pth \
      --out-dir "${RUN_DIR}/exp_a_cleanroom" \
      --train-seeds 101 202 303 \
      --epochs 45 --unfreeze-epoch 20 --batch-size 64 --lr 1.5e-4 --backbone-lr-scale 0.5 \
      --chunk-size 8 --bptt-steps 4 --lambda-next-action 1.0 --lambda-future 1.0 \
      --action-repeat 2 --replan-every 2 --max-macro-steps 45 \
      --num-eval 48 --eval-seed-start 8000
fi

SKIP_EXPB_WM="${JEPA_V2_SKIP_EXPB_WM:-0}"
if [ "${SKIP_EXPB_WM}" = "1" ] && [ -f "${RUN_DIR}/exp_b_wm/ms3_fork_jepa_v2_report.json" ]; then
  echo "[run_jepa_v2_suite] === Step 3/5: Reusing Exp B Stage 1 WM report ==="
else
  echo "[run_jepa_v2_suite] === Step 3/5: Exp B Stage 1 — 9-Bug Fixed Multi-Step K=4 Fork-JEPA-v2 vs Passive-JEPA-v2 vs Random-ViT ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-v2-expb-wm --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/maniskill_fork_jepa.py" \
      --forks-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_forks_v2.h5 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_v2.h5 \
      --out-dir "${RUN_DIR}/exp_b_wm" \
      --img-size 112 --patch-size 8 --history-size 3 --rollout-steps 4 \
      --epochs 45 --demo-batch-size 48 --fork-batch-size 32 --lr 1.2e-4 \
      --alpha-fork 0.25 --fork-cos-weight 0.15 --idm-weight 0.50 --sigreg-weight 0.04 --seed 7096
fi

SKIP_EXPB_EVAL="${JEPA_V2_SKIP_EXPB_EVAL:-0}"
if [ "${SKIP_EXPB_EVAL}" = "1" ] && [ -f "${RUN_DIR}/exp_b_eval/exp_b_eval_report.json" ]; then
  echo "[run_jepa_v2_suite] === Step 4/5: Reusing Exp B Eval report ==="
else
  echo "[run_jepa_v2_suite] === Step 4/5: Exp B Eval — B1 Equal-SNR Flow (ID+OOD) & B2 Horizon-Matched CEM/Rerank-16 (A3) ==="
  python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
    --gpus 1 --role jepa-v2-expb-ev --image "${IMAGE}" -- \
    python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/exp_b_worldmodel_eval.py" \
      --env-id PushCube-v1 \
      --demos-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_v2.h5 \
      --wm-dir "${RUN_DIR}/exp_b_wm" \
      --out-dir "${RUN_DIR}/exp_b_eval" \
      --img-size 112 --patch-size 8 --action-repeat 2 --replan-every 2 \
      --chunk-size 6 --ode-steps 8 --rerank-n 16 \
      --flow-epochs 180 --flow-batch-size 256 --flow-lr 6e-4 --latent-noise-std 0.08 \
      --num-eval 48 --eval-seed-start 8000 --max-macro-steps 45 \
      --hm-horizon 4 --cem-samples 256 --cem-iters 12 --cem-topk 32 --seed 8096
fi

echo "[run_jepa_v2_suite] === Step 5/5: Generate <1MB Preview Chart & Validate 1Hz Host VRAM Telemetry ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --gpus 1 --role jepa-v2-plot --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_jepa_v2_preview.py" \
    --exp-a-json "${RUN_DIR}/exp_a_cleanroom/exp_a_cleanroom_report.json" \
    --exp-b-wm-json "${RUN_DIR}/exp_b_wm/ms3_fork_jepa_v2_report.json" \
    --exp-b-eval-json "${RUN_DIR}/exp_b_eval/exp_b_eval_report.json" \
    --demos-expa-h5 /scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5 \
    --out-png "${RUN_DIR}/jepa_v2_exp_ab_preview.png"

cleanup

python3 - <<'PY'
import csv, json
from pathlib import Path

csv_p = Path("/scratch/embodied/runs/jepa_v2/vram_telemetry.csv")
g0, g1, g2 = [], [], []
with csv_p.open() as f:
    r = csv.DictReader(f)
    for row in r:
        try:
            g0.append(int(row["gpu0_mib"]))
            g1.append(int(row["gpu1_mib"]))
            g2.append(int(row["gpu2_mib"]))
        except Exception:
            pass
summary = {
    "samples": len(g0),
    "gpu0_desktop_peak_mib": max(g0) if g0 else -1,
    "gpu1_peak_mib": max(g1) if g1 else -1,
    "gpu2_peak_mib": max(g2) if g2 else -1,
    "gpu0_safe_under_300_mib": (max(g0) < 300) if g0 else False,
}
out = Path("/scratch/embodied/runs/jepa_v2/vram_summary.json")
out.write_text(json.dumps(summary, indent=2))
print("[run_jepa_v2_suite] VRAM summary:", json.dumps(summary))
assert summary["gpu0_safe_under_300_mib"], f"GPU 0 desktop exceeded 300 MiB: {summary}"
PY

echo "[run_jepa_v2_suite] ALL STEPS COMPLETE!"
