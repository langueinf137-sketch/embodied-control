#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 17B on Google Colab (`L4` default, `T4 High-RAM` fallback, `<= 28 CU`).

Pure-additive module (ZERO edits to Phase 0-16 files or frozen `stacks/stack_b/safety_fsm.py`).
Hardened security & lifecycle compliance:
  - Inline atomic `/dev/shm/.rclone_refresh.json` writes via `os.open(..., 0o600)` + `os.fchmod(fd, 0o600)` +
    `os.fsync(fd)` + `os.replace(...)` (ZERO `$TMPDIR` daemon-thread token files!).
  - Local initial `rclone.conf` created inside a `0o700` temp dir with `os.open(..., 0o600)` and unconditionally
    zero-shredded (`0x00` + `fsync` + `unlink` + `rmdir`) immediately after `up` and in `finally:`.
  - 60 s OAuth access-token-only refresh loop (never ships `refresh_token` or `client_secret`).
  - Pure-Python Drive v3 REST target `gdrive:Embodied_AI_Cloud/runs/phase17_b/` via `PacedDriveUploader17B`.
  - Defaults: `--gpu L4 --fallback-gpu T4 --high-mem --cu-budget 28.0 --ppo-steps 10000000 --ppo-workers 12`.
  - Supports `--dry-run` / `--dry-run-tarball` (`0.00 CU`).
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
        sys.path.insert(0, str(_p))

from phase16b_colab_launch import (  # noqa: E402
    PHASE16B_TARBALL_REL_PATHS,
    POST_STOP_CU_SETTLE_S,
    RCLONE_REFRESH_SHM_JSON,
    _get_fresh_access_token,
    _zero_shred,
    build_remote_shm_write_0600_snippet,
    write_secret_file_0600,
)

PHASE17B_CU_BUDGET_CAP: float = 28.0
DEFAULT_PPO_STEPS_17B: int = 10_000_000
DEFAULT_PPO_WORKERS_17B: int = 12
DEFAULT_TIMEOUT_S_17B: float = 25200.0
DEFAULT_MAX_WALL_S_17B: float = 27000.0

PHASE17B_TARBALL_REL_PATHS: Tuple[str, ...] = (
    *PHASE16B_TARBALL_REL_PATHS,
    "stacks/stack_b/phase17b_interlock.py",
    "stacks/stack_b/phase17b_standup_rl.py",
    "stacks/stack_b/phase17b_eval.py",
    "stacks/stack_b/phase17b_make_preview.py",
    "stacks/stack_b/phase17b_colab_runner.py",
    "stacks/stack_b/phase17b_colab_launch.py",
    "stacks/stack_b/test_phase17b.py",
)


def _write_temp_secret_after_fetch_17b(payload: str, *, prefix: str, suffix: str) -> Path:
    tmp_dir = Path(tempfile.mkdtemp(prefix="p17b_sec_"))
    os.chmod(tmp_dir, 0o700)
    target = tmp_dir / f"{prefix}secret{suffix}"
    return write_secret_file_0600(target, payload)


def _shred_secret_and_parent_17b(p: Path) -> None:
    parent = p.parent
    _zero_shred(p)
    try:
        if parent.name.startswith("p17b_sec_") and parent.is_dir():
            parent.rmdir()
    except Exception:
        pass


def _refresh_loop_17b(session: str, stop_evt: threading.Event) -> None:
    import embodied_colab_ctl as ctl

    while not stop_evt.wait(60.0):
        try:
            minimal = json.dumps({"access_token": _get_fresh_access_token()})
            b64 = base64.b64encode(minimal.encode("utf-8")).decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(RCLONE_REFRESH_SHM_JSON, b64)
            res = ctl.run_colab_exec_python(session, snippet, timeout=45)
            rc = res.returncode if hasattr(res, "returncode") else 0
            if rc != 0:
                out = res.stdout if hasattr(res, "stdout") else str(res)
                print(f"[p17b_launch:auth] refresh write rc={rc}: {(out or '')[-200:]}", flush=True)
        except Exception as exc:
            print(f"[p17b_launch:auth] refresh loop warning: {exc}", flush=True)


def build_phase17b_code_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase17b_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tp = Path(tmp_name)
    rels = list(PHASE17B_TARBALL_REL_PATHS)
    with tarfile.open(tp, "w:gz") as tf:
        for rel in rels:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    return tp, rels


def sync_phase17b_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    tp, rels = build_phase17b_code_tarball()
    remote_tar = "/tmp/p17b_code.tar.gz"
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


VALID_GPU_CHOICES_17B = frozenset({"H100", "A100", "L4", "T4"})


def validate_fallback_gpus_17b(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    parts = [tok.strip().upper() for tok in cleaned.split(",") if tok.strip()]
    if not parts:
        return ""
    for p in parts:
        if p not in VALID_GPU_CHOICES_17B:
            raise argparse.ArgumentTypeError(
                f"Invalid fallback GPU token '{p}' in '{raw}'; allowed: {sorted(VALID_GPU_CHOICES_17B)}"
            )
    dedup: List[str] = []
    for p in parts:
        if p not in dedup:
            dedup.append(p)
    return ",".join(dedup)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="emb-p17b-l4")
    ap.add_argument("--gpu", default="L4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--fallback-gpu", default="T4", type=validate_fallback_gpus_17b)
    ap.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=DEFAULT_PPO_STEPS_17B)
    ap.add_argument("--ppo-workers", type=int, default=DEFAULT_PPO_WORKERS_17B)
    ap.add_argument("--resume-standup-ckpt", action="store_true", default=False)
    ap.add_argument("--resume-standup-sha256", default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", default="")
    ap.add_argument("--drive-base", default="Embodied_AI_Cloud/runs/phase17_b")
    ap.add_argument("--cu-budget", type=float, default=PHASE17B_CU_BUDGET_CAP)
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S_17B)
    ap.add_argument("--max-wall-s", type=float, default=DEFAULT_MAX_WALL_S_17B)
    ap.add_argument("--dry-run", "--dry-run-tarball", dest="dry_run", action="store_true")
    args = ap.parse_args()

    assert 0.0 < args.cu_budget <= PHASE17B_CU_BUDGET_CAP, (
        f"Track 17B CU budget cap is {PHASE17B_CU_BUDGET_CAP}, got {args.cu_budget}"
    )
    import embodied_colab_ctl as ctl_val  # noqa: E402

    drive_base_clean = str(args.drive_base).strip().lstrip("/")
    ctl_val.validate_drive_target(f"gdrive:{drive_base_clean}")

    timeout_s = max(300.0, float(args.timeout_s))
    max_wall_s = max(timeout_s + 300.0, float(args.max_wall_s))

    if args.dry_run:
        tp, rels = build_phase17b_code_tarball()
        try:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "tarball_ok": True,
                        "phase": "17B",
                        "file_count": len(rels),
                        "phase17b_files": [r for r in rels if "phase17b" in r or "test_phase17b" in r],
                        "bytes": tp.stat().st_size,
                        "gpu": args.gpu,
                        "fallback_gpu": args.fallback_gpu,
                        "high_mem": bool(args.high_mem),
                        "cu_budget": float(args.cu_budget),
                        "ppo_steps": int(args.ppo_steps),
                        "ppo_workers": int(args.ppo_workers),
                        "timeout_s": timeout_s,
                        "max_wall_s": max_wall_s,
                        "drive_target": f"gdrive:{drive_base_clean}",
                    }
                )
            )
        finally:
            tp.unlink(missing_ok=True)
        return 0

    import embodied_colab_ctl as ctl  # noqa: E402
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
        conf_p = _write_temp_secret_after_fetch_17b(min_conf, prefix="p17b_min_rclone_", suffix=".conf")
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
            "--allow-dual-tier",
            "--cu-budget",
            str(args.cu_budget),
            "--rclone-conf",
            str(conf_p),
        ]
        if args.high_mem:
            up_cmd.append("--high-mem")
        try:
            subprocess.run(up_cmd, check=True)
            session_owned = True
        finally:
            _shred_secret_and_parent_17b(conf_p)
            conf_p = None

        sync_phase17b_code(args.session)
        job = {
            "phase": "17B",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "session": args.session,
            "vlm_model": args.vlm_model,
            "ppo_steps": int(args.ppo_steps),
            "ppo_workers": int(args.ppo_workers),
            "resume_standup_ckpt": bool(args.resume_standup_ckpt),
            "resume_standup_sha256": str(args.resume_standup_sha256),
            "resume_standup_steps": int(args.resume_standup_steps),
            "resume_standup_aborted_reason": str(args.resume_standup_aborted_reason),
            "drive_base": drive_base_clean,
            "cu_budget": float(args.cu_budget),
            "timeout_s": timeout_s,
        }
        job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(
            args.session,
            f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase17b_job.json').write_bytes(base64.b64decode({job_b64!r}))\n",
            timeout=60,
        )

        t_ref = threading.Thread(target=_refresh_loop_17b, args=(args.session, stop_evt), daemon=True)
        t_ref.start()

        return run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/stack_b/phase17b_colab_runner.py",
            tag="p17b_runner",
            poll_interval_s=25.0,
            max_wall_s=max_wall_s,
            done_log_marker="UPLOAD RESULT",
        )
    finally:
        if conf_p is not None:
            _shred_secret_and_parent_17b(conf_p)
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=2.0)
        if session_owned:
            subprocess.run(
                [sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"],
                check=False,
            )
            time.sleep(POST_STOP_CU_SETTLE_S)
        print(
            subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True),
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
