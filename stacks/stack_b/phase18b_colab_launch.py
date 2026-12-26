#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 18B on Google Colab (`L4` default, `T4 High-RAM` fallback, `<= 25 CU`).

Pure-additive module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes Phase 17 P2-2 on the launcher side too via Drive manifest fallback verification when a session
cleanly unassigns itself after verified upload.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
STACK_B_DIR = ROOT / "stacks" / "stack_b"
for _p in (str(BIN_DIR), str(STACK_B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase16b_colab_launch import (  # noqa: E402
    POST_STOP_CU_SETTLE_S,
    RCLONE_REFRESH_SHM_JSON,
    _get_fresh_access_token,
    build_remote_shm_write_0600_snippet,
)
from phase17b_colab_launch import (  # noqa: E402
    PHASE17B_TARBALL_REL_PATHS,
    _shred_secret_and_parent_17b,
    _write_temp_secret_after_fetch_17b,
    validate_fallback_gpus_17b,
)

PHASE18B_CU_BUDGET_CAP: float = 25.0
DEFAULT_PPO_STEPS_18B: int = 100_000_000
DEFAULT_TIMEOUT_S_18B: float = 18000.0
DEFAULT_MAX_WALL_S_18B: float = 19800.0

PHASE18B_TARBALL_REL_PATHS: Tuple[str, ...] = (
    *PHASE17B_TARBALL_REL_PATHS,
    "stacks/stack_b/phase18b_standup_rl.py",
    "stacks/stack_b/phase18b_mjwarp_vecenv.py",
    "stacks/stack_b/phase18b_eval.py",
    "stacks/stack_b/phase18b_make_preview.py",
    "stacks/stack_b/phase18b_colab_runner.py",
    "stacks/stack_b/phase18b_colab_launch.py",
    "stacks/stack_b/test_phase18b.py",
)


def verify_drive_manifest_complete_18b(drive_base: str, manifest_name: str = "phase18b_manifest.sha256.json") -> bool:
    """P2-2 fallback: verify remote Drive manifest `all_verified==True` via rclone if VM self-unassigned cleanly."""
    try:
        r = subprocess.run(
            ["rclone", "cat", f"gdrive:{drive_base.strip().lstrip('/')}/{manifest_name}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if r.returncode != 0:
            return False
        doc = json.loads(r.stdout)
        return bool(
            doc.get("all_verified")
            and int(doc.get("expected_count", 0)) > 0
            and int(doc.get("uploaded_count", 0)) == int(doc.get("expected_count", 0))
        )
    except Exception:
        return False


def _refresh_loop_18b(session: str, stop_evt: threading.Event) -> None:
    import embodied_colab_ctl as ctl

    while not stop_evt.wait(60.0):
        try:
            minimal = json.dumps({"access_token": _get_fresh_access_token()})
            b64 = base64.b64encode(minimal.encode("utf-8")).decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(RCLONE_REFRESH_SHM_JSON, b64)
            ctl.run_colab_exec_python(session, snippet, timeout=45)
        except Exception as exc:
            print(f"[p18b_launch:auth] refresh loop warning: {exc}", flush=True)


def build_phase18b_code_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase18b_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tp = Path(tmp_name)
    rels = list(PHASE18B_TARBALL_REL_PATHS)
    with tarfile.open(tp, "w:gz") as tf:
        for rel in rels:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    return tp, rels


def sync_phase18b_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    tp, rels = build_phase18b_code_tarball()
    remote_tar = "/tmp/p18b_code.tar.gz"
    try:
        up = subprocess.run(
            [colab, "upload", "-s", session, str(tp), remote_tar],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        if up.returncode != 0:
            b64 = base64.b64encode(tp.read_bytes()).decode("ascii")
            ctl.run_colab_exec_python(
                session,
                f"import base64, pathlib; pathlib.Path({remote_tar!r}).write_bytes(base64.b64decode({b64!r}))\n",
                timeout=180,
            )
        res = ctl.run_colab_exec_python(
            session,
            f"import pathlib, tarfile; rr=pathlib.Path({remote_root!r}); rr.mkdir(parents=True, exist_ok=True); "
            f"tf=tarfile.open({remote_tar!r},'r:gz'); tf.extractall(rr); tf.close(); "
            f"pathlib.Path({remote_tar!r}).unlink(missing_ok=True); print('SYNC_OK', {len(rels)})\n",
            timeout=90,
        )
        out = res.stdout if hasattr(res, "stdout") else str(res)
        rc = res.returncode if hasattr(res, "returncode") else 0
        assert rc == 0 and "SYNC_OK" in (out or ""), f"Code sync failed: {out}"
    finally:
        tp.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="emb-p18b-l4")
    ap.add_argument("--gpu", default="L4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--fallback-gpu", default="T4", type=validate_fallback_gpus_17b)
    ap.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=DEFAULT_PPO_STEPS_18B)
    ap.add_argument("--n-worlds", type=int, default=0)
    ap.add_argument("--rollout-steps", type=int, default=24)
    ap.add_argument("--drive-base", default="Embodied_AI_Cloud/runs/phase18_b")
    ap.add_argument("--cu-budget", type=float, default=PHASE18B_CU_BUDGET_CAP)
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S_18B)
    ap.add_argument("--max-wall-s", type=float, default=DEFAULT_MAX_WALL_S_18B)
    ap.add_argument("--dry-run", "--dry-run-tarball", dest="dry_run", action="store_true")
    args = ap.parse_args()

    assert 0.0 < args.cu_budget <= PHASE18B_CU_BUDGET_CAP, (
        f"Track 18B CU budget cap is {PHASE18B_CU_BUDGET_CAP}, got {args.cu_budget}"
    )
    if str(BIN_DIR) not in sys.path:
        sys.path.insert(0, str(BIN_DIR))
    import embodied_colab_ctl as ctl  # noqa: E402

    drive_base_clean = str(args.drive_base).strip().lstrip("/")
    ctl.validate_drive_target(f"gdrive:{drive_base_clean}")

    timeout_s = max(300.0, float(args.timeout_s))
    max_wall_s = max(timeout_s + 300.0, float(args.max_wall_s))

    if args.dry_run:
        tp, rels = build_phase18b_code_tarball()
        try:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "tarball_ok": True,
                        "phase": "18B",
                        "file_count": len(rels),
                        "phase18b_files": [r for r in rels if "phase18b" in r or "test_phase18b" in r],
                        "bytes": tp.stat().st_size,
                        "gpu": args.gpu,
                        "fallback_gpu": args.fallback_gpu,
                        "high_mem": bool(args.high_mem),
                        "cu_budget": float(args.cu_budget),
                        "ppo_steps": int(args.ppo_steps),
                        "n_worlds": int(args.n_worlds),
                        "drive_target": f"gdrive:{drive_base_clean}",
                    }
                )
            )
        finally:
            tp.unlink(missing_ok=True)
        return 0

    from colab_detached_exec import run_detached_colab_runner  # noqa: E402

    stop_evt = threading.Event()
    t_ref: Optional[threading.Thread] = None
    conf_p: Optional[Path] = None
    session_owned = False
    try:
        min_conf = (
            f"[gdrive]\ntype = drive\nscope = drive\n"
            f"token = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        )
        conf_p = _write_temp_secret_after_fetch_17b(min_conf, prefix="p18b_min_rclone_", suffix=".conf")
        up_cmd = [
            sys.executable,
            str(BIN_DIR / "embodied_colab_ctl.py"),
            "up",
            "-s",
            args.session,
            "--gpu",
            args.gpu,
            "--fallback-gpu",
            args.fallback_gpu,
            "--high-mem" if args.high_mem else "--no-high-mem",
            "--cu-budget",
            str(args.cu_budget),
            "--rclone-conf",
            str(conf_p),
        ]
        print(f"[p18b_launch] Running: {' '.join(up_cmd)}", flush=True)
        r_up_rc = 1
        for attempt in range(1, 4):
            r_up = subprocess.run(up_cmd, text=True)
            r_up_rc = int(r_up.returncode)
            if r_up_rc == 0:
                break
            if attempt < 3:
                print(f"[p18b_launch] up attempt {attempt}/3 failed rc={r_up_rc}; retrying after 25s...", flush=True)
                time.sleep(25.0)
        if r_up_rc != 0:
            raise RuntimeError(f"embodied_colab_ctl up failed after 3 attempts rc={r_up_rc}")
        session_owned = True
        _shred_secret_and_parent_17b(conf_p)
        conf_p = None

        sync_phase18b_code(args.session)
        job_cfg = {
            "phase": "18B",
            "launched_utc": datetime.now(timezone.utc).isoformat(),
            "vlm_model": args.vlm_model,
            "ppo_steps": int(args.ppo_steps),
            "n_worlds": int(args.n_worlds),
            "rollout_steps": int(args.rollout_steps),
            "drive_base": drive_base_clean,
            "cu_budget": float(args.cu_budget),
            "timeout_s": timeout_s,
        }
        job_b64 = base64.b64encode(json.dumps(job_cfg, indent=2).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(
            args.session,
            f"import base64, pathlib; p=pathlib.Path('/content/embodied-workspace/phase18b_job.json'); "
            f"p.write_bytes(base64.b64decode({job_b64!r})); print('JOB_WRITTEN', p.stat().st_size)\n",
            timeout=60,
        )

        t_ref = threading.Thread(target=_refresh_loop_18b, args=(args.session, stop_evt), daemon=True)
        t_ref.start()
        rc = run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/stack_b/phase18b_colab_runner.py",
            tag="phase18b",
            poll_interval_s=25.0,
            max_wall_s=max_wall_s,
            done_log_marker="UPLOAD RESULT",
        )
        if rc != 0 and verify_drive_manifest_complete_18b(drive_base_clean):
            print("[p18b_launch] P2-2 fallback verified: remote Drive manifest is 100% complete -> rc=0", flush=True)
            rc = 0
        return int(rc)
    finally:
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=5.0)
        if conf_p is not None:
            _shred_secret_and_parent_17b(conf_p)
        if session_owned:
            subprocess.run(
                [sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"],
                check=False,
            )
            time.sleep(float(POST_STOP_CU_SETTLE_S))
            subprocess.run([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
