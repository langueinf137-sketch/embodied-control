#!/usr/bin/env python3
"""Single-Command Dual-Tier Cloud Orchestrator for Phase 18 (Wave 1 Smoke & Wave 2 Full).

Pure-additive Phase 18 module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Supports:
  - Wave 1 Smoke (`<= 3.0 CU` total):
      * Track 18A Smoke (`--n-per-axis 2`, `32` IBVS demos, `8` IBVS epochs, `2048` RL steps, `4` blind)
      * Track 18B Smoke (`2,000,000` GPU MJWarp steps + CPU f64 parity gate + B2/Suite-B smoke)
  - Wave 2 Full (`<= 47.0 CU` total):
      * Track 18A Full (`--n-per-axis 12`, `240` IBVS demos + DAgger, `45` IBVS epochs, `32000` RL steps, `24` blind)
      * Track 18B Full (`100,000,000` GPU MJWarp steps + CPU f64 `12` blind + B2/Suite-B full regression)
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
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
LAUNCH_18A = ROOT / "stacks" / "jepa_lewm" / "phase18a_colab_launch.py"
LAUNCH_18B = ROOT / "stacks" / "stack_b" / "phase18b_colab_launch.py"

HEAVY_TIERS = frozenset({"A100", "H100", "G4"})
ALLOC_RE = re.compile(r'"allocated_gpu_arg"\s*:\s*"([A-Za-z0-9_]+)"')


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_wave_commands_18(wave: int, py_bin: str) -> Tuple[List[str], Path, List[str], Path]:
    if wave == 1:
        cmd_a = [
            py_bin,
            "-u",
            str(LAUNCH_18A),
            "--session",
            "emb-p18a-w1",
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase18_a_smoke",
            "--cu-budget",
            "2.0",
            "--n-per-axis",
            "2",
            "--peg-train-demos",
            "24",
            "--peg-ibvs-epochs",
            "8",
            "--peg-anchor-epochs",
            "4",
            "--peg-rl-steps",
            "2048",
            "--peg-blind-n",
            "4",
            "--timeout-s",
            "3600",
            "--max-wall-s",
            "4200",
        ]
        log_a = Path("/tmp/p18a_w1_smoke.log")
        cmd_b = [
            py_bin,
            "-u",
            str(LAUNCH_18B),
            "--session",
            "emb-p18b-w1",
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase18_b_smoke",
            "--cu-budget",
            "2.0",
            "--ppo-steps",
            "2000000",
            "--n-worlds",
            "0",
            "--rollout-steps",
            "24",
            "--timeout-s",
            "3600",
            "--max-wall-s",
            "4200",
        ]
        log_b = Path("/tmp/p18b_w1_smoke.log")
        return cmd_a, log_a, cmd_b, log_b

    if wave == 2:
        cmd_a = [
            py_bin,
            "-u",
            str(LAUNCH_18A),
            "--session",
            "emb-p18a-full",
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase18_a",
            "--cu-budget",
            "22.0",
            "--n-per-axis",
            "12",
            "--peg-train-demos",
            "240",
            "--peg-ibvs-epochs",
            "45",
            "--peg-anchor-epochs",
            "40",
            "--peg-rl-steps",
            "32000",
            "--peg-blind-n",
            "24",
            "--timeout-s",
            "18000",
            "--max-wall-s",
            "19800",
        ]
        log_a = Path("/tmp/p18a_w2_full.log")
        cmd_b = [
            py_bin,
            "-u",
            str(LAUNCH_18B),
            "--session",
            "emb-p18b-full",
            "--gpu",
            "L4",
            "--fallback-gpu",
            "T4",
            "--high-mem",
            "--drive-base",
            "Embodied_AI_Cloud/runs/phase18_b",
            "--cu-budget",
            "25.0",
            "--ppo-steps",
            "100000000",
            "--n-worlds",
            "0",
            "--rollout-steps",
            "24",
            "--timeout-s",
            "18000",
            "--max-wall-s",
            "19800",
        ]
        log_b = Path("/tmp/p18b_w2_full.log")
        return cmd_a, log_a, cmd_b, log_b

    raise ValueError(f"Unsupported wave={wave}; expected 1 or 2")


def detect_allocated_gpu_from_log(log_path: Path) -> Optional[str]:
    if not log_path.is_file():
        return None
    m = ALLOC_RE.search(log_path.read_text(encoding="utf-8", errors="replace"))
    return m.group(1).upper() if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, choices=[1, 2], default=1)
    ap.add_argument("--track", choices=["both", "18a", "18b"], default="both")
    ap.add_argument("--lock-path", default="/tmp/p18_wave_orchestrator.lock")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cmd_a, log_a, cmd_b, log_b = build_wave_commands_18(args.wave, sys.executable)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run_ok": True,
                    "wave": args.wave,
                    "track": args.track,
                    "track_18a_cmd": cmd_a,
                    "track_18a_log": str(log_a),
                    "track_18b_cmd": cmd_b,
                    "track_18b_log": str(log_b),
                },
                indent=2,
            )
        )
        return 0

    lock_file = Path(args.lock_path)
    lf = lock_file.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"status": "ALREADY_RUNNING", "lock_path": str(lock_file)}), flush=True)
        return 0

    t0 = time.monotonic()
    rc_a: Optional[int] = None
    rc_b: Optional[int] = None

    if args.track in ("both", "18b"):
        # Run 18B first (fastest GPU MJWarp smoke/full validation!)
        print(f"[{_utc_now()}] Launching Track 18B -> {log_b}", flush=True)
        with log_b.open("w", encoding="utf-8") as fb:
            rc_b = subprocess.run(cmd_b, cwd=str(ROOT), stdout=fb, stderr=subprocess.STDOUT).returncode
        print(f"[{_utc_now()}] Track 18B exited rc={rc_b}", flush=True)
        if args.track == "both":
            time.sleep(15.0)

    if args.track in ("both", "18a"):
        print(f"[{_utc_now()}] Launching Track 18A -> {log_a}", flush=True)
        with log_a.open("w", encoding="utf-8") as fa:
            rc_a = subprocess.run(cmd_a, cwd=str(ROOT), stdout=fa, stderr=subprocess.STDOUT).returncode
        print(f"[{_utc_now()}] Track 18A exited rc={rc_a}", flush=True)

    summary = {
        "phase": "18",
        "wave": args.wave,
        "track": args.track,
        "rc_18b": rc_b,
        "rc_18a": rc_a,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    bad = (rc_a is not None and rc_a != 0) or (rc_b is not None and rc_b != 0)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
