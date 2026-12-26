#!/usr/bin/env python3
"""Single-Command Dual-Tier Cloud Orchestrator for Phase 17 (Wave 1 Smoke & Wave 2 Full).

Pure-additive Phase 17 module (ZERO edits to Phase 0-16 files or frozen `stacks/stack_b/safety_fsm.py`).
Eliminates zsh `$!` history-expansion hazards, accidental double-paste collisions (`fcntl.flock`),
and 2-tier 503 GPU exhaustion (`A100 -> L4 -> T4` 3-tier fallback on Track 17A):
  - Acquires exclusive non-blocking lock `/tmp/p17_wave_orchestrator.lock`; duplicate invocations exit
    cleanly without touching running logs or live Colab sessions.
  - Launches Track 17A with `--gpu A100 --fallback-gpu L4,T4 --high-mem`.
  - Polls Track 17A's log until `"allocated_gpu_arg"` is reported by `embodied_colab_ctl.py up`:
      * If `allocated_gpu_arg` is in `HEAVY_TIERS` (`A100`/`H100`/`G4`), immediately launches Track 17B
        (`--gpu L4 --fallback-gpu T4 --high-mem`) in parallel (`1 Heavy + 1 Light` legal dual-tier).
      * If `allocated_gpu_arg` fell back to `LIGHT_TIERS` (`L4`/`T4`), waits for Track 17A to complete
        and release `quota.lock` before launching Track 17B, preventing `LIGHT_GPU_TIERS` lock collision.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
LAUNCH_17A = ROOT / "stacks" / "jepa_lewm" / "phase17a_colab_launch.py"
LAUNCH_17B = ROOT / "stacks" / "stack_b" / "phase17b_colab_launch.py"

HEAVY_TIERS = frozenset({"A100", "H100", "G4"})
LIGHT_TIERS = frozenset({"L4", "T4"})
ALLOC_RE = re.compile(r'"allocated_gpu_arg"\s*:\s*"([A-Za-z0-9_]+)"')


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_wave_commands(wave: int, py_bin: str) -> Tuple[List[str], Path, List[str], Path]:
    if wave == 1:
        cmd_a = [
            py_bin,
            "-u",
            str(LAUNCH_17A),
            "--session",
            "emb-p17a-w1",
            "--gpu",
            "A100",
            "--fallback-gpu",
            "L4,T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase17_a_smoke",
            "--cu-budget",
            "3.0",
            "--n-per-axis",
            "2",
            "--peg-train-demos",
            "16",
            "--peg-epochs",
            "2",
            "--peg-rl-steps",
            "2048",
            "--peg-blind-n",
            "4",
            "--timeout-s",
            "3600",
            "--max-wall-s",
            "4200",
        ]
        log_a = Path("/tmp/p17a_w1_smoke.log")
        cmd_b = [
            py_bin,
            "-u",
            str(LAUNCH_17B),
            "--session",
            "emb-p17b-w1",
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase17_b_smoke",
            "--cu-budget",
            "3.0",
            "--ppo-steps",
            "31200",
            "--ppo-workers",
            "6",
            "--timeout-s",
            "3600",
            "--max-wall-s",
            "4200",
        ]
        log_b = Path("/tmp/p17b_w1_smoke.log")
        return cmd_a, log_a, cmd_b, log_b

    if wave == 2:
        cmd_a = [
            py_bin,
            "-u",
            str(LAUNCH_17A),
            "--session",
            "emb-p17a-l4",
            "--gpu",
            "A100",
            "--fallback-gpu",
            "L4,T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase17_a",
            "--cu-budget",
            "22.0",
            "--n-per-axis",
            "12",
            "--peg-train-demos",
            "160",
            "--peg-epochs",
            "85",
            "--peg-rl-steps",
            "64000",
            "--peg-blind-n",
            "24",
            "--timeout-s",
            "18000",
            "--max-wall-s",
            "19800",
        ]
        log_a = Path("/tmp/p17a_w2_full.log")
        cmd_b = [
            py_bin,
            "-u",
            str(LAUNCH_17B),
            "--session",
            "emb-p17b-l4",
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase17_b",
            "--cu-budget",
            "28.0",
            "--ppo-steps",
            "10000000",
            "--ppo-workers",
            "12",
            "--timeout-s",
            "25200",
            "--max-wall-s",
            "27000",
        ]
        log_b = Path("/tmp/p17b_w2_full.log")
        return cmd_a, log_a, cmd_b, log_b

    raise ValueError(f"Unsupported wave={wave}; expected 1 or 2")


def detect_allocated_gpu_from_log(log_path: Path) -> Optional[str]:
    if not log_path.is_file():
        return None
    try:
        txt = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    m = ALLOC_RE.search(txt)
    return m.group(1).upper() if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, choices=[1, 2], default=1)
    ap.add_argument("--alloc-wait-s", type=float, default=300.0)
    ap.add_argument("--lock-path", default="/tmp/p17_wave_orchestrator.lock")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cmd_a, log_a, cmd_b, log_b = build_wave_commands(args.wave, sys.executable)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run_ok": True,
                    "wave": args.wave,
                    "track_17a_cmd": cmd_a,
                    "track_17a_log": str(log_a),
                    "track_17b_cmd": cmd_b,
                    "track_17b_log": str(log_b),
                },
                indent=2,
            )
        )
        return 0

    lock_file = Path(args.lock_path)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lf = lock_file.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(
            json.dumps(
                {
                    "status": "ALREADY_RUNNING",
                    "ts_utc": _utc_now(),
                    "lock_path": str(lock_file),
                    "message": "Another Phase 17 orchestrator instance holds the lock; exiting cleanly without touching active sessions.",
                }
            ),
            flush=True,
        )
        return 0

    t0 = time.monotonic()
    print(f"[{_utc_now()}] Phase 17 Wave {args.wave} orchestrator starting (python={sys.executable})", flush=True)

    f_a = log_a.open("w", encoding="utf-8")
    proc_a = subprocess.Popen(cmd_a, cwd=str(ROOT), stdout=f_a, stderr=subprocess.STDOUT)
    print(f"[{_utc_now()}] Launched Track 17A PID={proc_a.pid} -> {log_a}", flush=True)

    alloc_gpu: Optional[str] = None
    deadline = time.monotonic() + max(30.0, float(args.alloc_wait_s))
    while time.monotonic() < deadline:
        alloc_gpu = detect_allocated_gpu_from_log(log_a)
        if alloc_gpu is not None:
            break
        if proc_a.poll() is not None:
            break
        time.sleep(2.0)

    rc_a: Optional[int] = None
    mode_used: str
    if alloc_gpu in HEAVY_TIERS:
        mode_used = f"PARALLEL_DUAL_TIER_17A_{alloc_gpu}_17B_LIGHT"
        print(
            f"[{_utc_now()}] Track 17A acquired HEAVY GPU '{alloc_gpu}'; launching Track 17B (LIGHT L4/T4) concurrently",
            flush=True,
        )
    else:
        mode_used = f"SEQUENTIAL_SAFE_17A_{alloc_gpu or 'PROVISIONING_OR_EXITED'}"
        print(
            f"[{_utc_now()}] Track 17A on LIGHT/non-heavy tier ({alloc_gpu!r}); waiting for PID={proc_a.pid} to finish before 17B",
            flush=True,
        )
        rc_a = proc_a.wait()
        f_a.close()
        print(f"[{_utc_now()}] Track 17A finished with rc={rc_a}; sleeping 3.0s settle before Track 17B", flush=True)
        time.sleep(3.0)

    f_b = log_b.open("w", encoding="utf-8")
    proc_b = subprocess.Popen(cmd_b, cwd=str(ROOT), stdout=f_b, stderr=subprocess.STDOUT)
    print(f"[{_utc_now()}] Launched Track 17B PID={proc_b.pid} -> {log_b}", flush=True)

    if rc_a is None:
        rc_a = proc_a.wait()
        f_a.close()
        print(f"[{_utc_now()}] Track 17A finished with rc={rc_a}", flush=True)

    rc_b = proc_b.wait()
    f_b.close()
    print(f"[{_utc_now()}] Track 17B finished with rc={rc_b}", flush=True)

    summary: Dict[str, object] = {
        "wave": args.wave,
        "completed_utc": _utc_now(),
        "mode_used": mode_used,
        "allocated_gpu_17a": alloc_gpu,
        "rc_17a": int(rc_a),
        "rc_17b": int(rc_b),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "log_17a": str(log_a),
        "log_17b": str(log_b),
    }
    print("WAVE_ORCHESTRATOR_SUMMARY " + json.dumps(summary), flush=True)
    subprocess.run([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], cwd=str(ROOT), check=False)
    return 0 if (rc_a == 0 and rc_b == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
