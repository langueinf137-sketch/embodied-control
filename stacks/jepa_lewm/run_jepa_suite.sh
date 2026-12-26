#!/usr/bin/env bash
# End-to-end Phase 1 P0 Side Track Runner (LeWorldModel baseline + Fork-JEPA counterfactual probe)
# Strictly uses embodied_exec.py --gpus 1 (auto-locks GPU 2, excludes GPU 0, zero /tmp mounts).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_DIR="/scratch/embodied/runs/jepa_lewm"
IMAGE="emb-jepa-lewm:cu124"

mkdir -p "${RUN_DIR}/lewm_baseline" "${RUN_DIR}/fork_jepa"

# Background 1 Hz host nvidia-smi telemetry monitor (cleans up automatically via trap)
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

echo "[run_jepa_suite] === Step 1/3: LeWorldModel (lucas-maes/le-wm) Pure-Soft Smoke Baseline ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --gpus 1 --role jepa-lewm-base --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/lewm_baseline.py" \
    --dataset-h5 /scratch/embodied/datasets/jepa_reacher_v5.h5 \
    --out-dir "${RUN_DIR}/lewm_baseline" \
    --num-episodes 200 --steps-per-episode 32 --action-repeat 2 \
    --img-size 112 --history-size 3 --epochs 45 --batch-size 128 --lr 2e-4 --sigreg-weight 0.09

echo "[run_jepa_suite] === Step 2/3: Fork-JEPA Counterfactual Probe (1,024 Lossless Forks + Ablation) ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --gpus 1 --role jepa-fork-probe --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/fork_jepa_probe.py" \
    --env-id Reacher-v5 \
    --dataset-h5 /scratch/embodied/datasets/fork_jepa_reacher_1024.h5 \
    --out-dir "${RUN_DIR}/fork_jepa" \
    --num-forks 1024 --history-size 3 --action-repeat 3 --img-size 112 \
    --replay-audit-count 64 --epochs 50 --batch-size 64 --lr 2e-4 --alpha-fork 0.6 --sigreg-weight 0.18

echo "[run_jepa_suite] === Step 3/3: Generate Preview PNG (<1MB) & Append Audit Ledger ==="
python3 "${WORKSPACE_ROOT}/bin/embodied_exec.py" \
  --cpu-only --role jepa-preview --image "${IMAGE}" -- \
  python3 "${WORKSPACE_ROOT}/stacks/jepa_lewm/make_preview.py" \
    --lewm-json "${RUN_DIR}/lewm_baseline/lewm_baseline_report.json" \
    --fork-json "${RUN_DIR}/fork_jepa/fork_jepa_report.json" \
    --sample-npz "${RUN_DIR}/fork_jepa/fork_preview_sample.npz" \
    --out-png "${RUN_DIR}/phase1_jepa_preview.png"

# Summarize host nvidia-smi VRAM peaks & append commercial_safe audit entry to embodied_runs.jsonl
python3 - <<'PY'
import csv, json, hashlib
from datetime import datetime, timezone
from pathlib import Path

run_dir = Path("/scratch/embodied/runs/jepa_lewm")
lewm = json.loads((run_dir / "lewm_baseline" / "lewm_baseline_report.json").read_text())
fork = json.loads((run_dir / "fork_jepa" / "fork_jepa_report.json").read_text())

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
    "gpu2_under_12gb": (max(g2) < 12288) if g2 else False,
}
assert vram_summary["gpu0_safe_under_300mib"], f"GPU 0 desktop violated: {vram_summary}"
assert vram_summary["gpu2_under_12gb"], f"GPU 2 exceeded 12 GB: {vram_summary}"

(run_dir / "vram_summary.json").write_text(json.dumps(vram_summary, indent=2))
print("[run_jepa_suite] Host VRAM telemetry:", json.dumps(vram_summary))

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

audit_rec = {
    "ts": datetime.now(timezone.utc).isoformat(),
    "track": "phase1_jepa_lewm_fork",
    "license_tier": "commercial_safe",
    "upstream_commits": {
        "lucas-maes/le-wm": lewm["model"]["upstream_sha"],
    },
    "checkpoints_sha256": {
        "lewm_reacher.safetensors": sha256_file(Path(lewm["checkpoint_path"])),
        "fork_jepa_reacher.safetensors": sha256_file(Path(fork["fork_jepa"]["checkpoint_path"])),
    },
    "lewm_convergence": lewm["convergence"],
    "lewm_probe_r2": lewm["physical_probe"]["r2_mean"],
    "fork_rollback_exact_zero": fork["fork_collection_audit"]["all_rollback_diffs_exact_zero"],
    "fork_ablation": fork["ablation_comparison"],
    "host_vram_summary": vram_summary,
}
with Path("/scratch/embodied/runs/embodied_runs.jsonl").open("a", encoding="utf-8") as out:
    out.write(json.dumps(audit_rec) + "\n")
print("[run_jepa_suite] Appended audit record to /scratch/embodied/runs/embodied_runs.jsonl")
PY

echo "[run_jepa_suite] === ALL PHASE 1 JEPA CHECKS PASSED ==="
