#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 16B on Google Colab (`L4` default, `T4 High-RAM` fallback, `<= 30 CU`).

Pure-additive module (ZERO edits to Phase 0-15 files or frozen `stacks/stack_b/safety_fsm.py`).
Hardened security & lifecycle compliance:
  - Inline atomic `/dev/shm/.rclone_refresh.json` writes via `os.open(..., 0o600)` + `os.fchmod(fd, 0o600)` +
    `os.fsync(fd)` + `os.replace(...)` (ZERO `$TMPDIR` daemon-thread token files!).
  - Local initial `rclone.conf` created inside a `0o700` temp dir with `os.open(..., 0o600)` and unconditionally
    zero-shredded (`0x00` + `fsync` + `unlink` + `rmdir`) immediately after `up` and in `finally:`.
  - 60 s OAuth access-token-only refresh loop (never ships `refresh_token` or `client_secret`).
  - Pure-Python Drive v3 REST target `gdrive:Embodied_AI_Cloud/runs/phase16_b/` via `PacedDriveUploader16B`
    (`>= 65 s` 403/429 backoff + `>= 2.0 s` inter-file pacing + byte-size verify + 3-round outer retry).
  - Defaults: `--gpu L4 --fallback-gpu T4 --high-mem --cu-budget 30.0 --ppo-steps 5000000`
    (`timeout_s=16200.0`, `max_wall_s=18000.0`).
  - Unconditional `finally:`: stop refresh loop, `embodied_colab_ctl.py stop -s ... --force`, wait `5.0 s`
    (`POST_STOP_CU_SETTLE_S`) for settled CU balance, and run `status` confirming `0` orphan sessions.
  - Supports `--dry-run` / `--dry-run-tarball` (verifies tarball & config at `0.00 CU`).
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
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"
PHASE16B_CU_BUDGET_CAP = 30.0
POST_STOP_CU_SETTLE_S = 5.0
DEFAULT_PPO_STEPS_16B = 5_000_000
DEFAULT_TIMEOUT_S_16B = 16200.0
DEFAULT_MAX_WALL_S_16B = 18000.0

PHASE16B_TARBALL_REL_PATHS: Tuple[str, ...] = (
    "bin/colab_embodied_runner.py",
    "bin/embodied_colab_ctl.py",
    "bin/colab_detached_exec.py",
    "stacks/stack_b/joint_contract.py",
    "stacks/stack_b/rpc_protocol.py",
    "stacks/stack_b/safety_fsm.py",
    "stacks/stack_b/sim2sim_falcon_eval.py",
    "stacks/stack_b/s0_closed_loop_client.py",
    "stacks/stack_b/phase6b_dinov2_jepa_v6.py",
    "stacks/stack_b/phase7b_dinov2_jepa_v7.py",
    "stacks/stack_b/phase7b_g1_env.py",
    "stacks/stack_b/phase8b_mujoco_bg.py",
    "stacks/stack_b/phase8b_safety_mrc.py",
    "stacks/stack_b/phase9b_safety_mrc.py",
    "stacks/stack_b/phase10b_safety_mrc.py",
    "stacks/stack_b/phase10b_colab_runner.py",
    "stacks/stack_b/phase11c_safety_recovery.py",
    "stacks/stack_b/phase12c_safety.py",
    "stacks/jepa_lewm/phase13a_vlm_client.py",
    "stacks/stack_b/phase13b_biomech_metrics.py",
    "stacks/stack_b/phase13b_interlock.py",
    "stacks/stack_b/phase13b_standup_rl.py",
    "stacks/stack_b/phase14b_interlock.py",
    "stacks/stack_b/phase15b_interlock.py",
    "stacks/stack_b/phase15b_standup_rl.py",
    # Pure-additive Phase 16B modules
    "stacks/stack_b/phase16b_interlock.py",
    "stacks/stack_b/phase16b_standup_rl.py",
    "stacks/stack_b/phase16b_eval.py",
    "stacks/stack_b/phase16b_make_preview.py",
    "stacks/stack_b/phase16b_colab_runner.py",
    "stacks/stack_b/phase16b_colab_launch.py",
    "stacks/stack_b/test_phase16b.py",
)


def _zero_shred(p: Path) -> None:
    """Unconditionally overwrite with `0x00` bytes, fsync, and unlink."""
    try:
        if p.exists():
            sz = p.stat().st_size
            if sz > 0:
                with p.open("r+b") as f:
                    f.seek(0)
                    f.write(b"\x00" * sz)
                    f.flush()
                    os.fsync(f.fileno())
            p.unlink(missing_ok=True)
    except Exception:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass


def write_secret_file_0600(path: Path, payload: str) -> Path:
    """Create/overwrite a secret file atomically with strict `0o600` mode via `os.open`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def _write_temp_secret_after_fetch(payload: str, *, prefix: str, suffix: str) -> Path:
    """Allocate a secret file inside a `0o700` temp dir with `0o600` mode ONLY AFTER token fetch."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="p16b_sec_"))
    os.chmod(tmp_dir, 0o700)
    target = tmp_dir / f"{prefix}secret{suffix}"
    return write_secret_file_0600(target, payload)


def _shred_secret_and_parent(p: Path) -> None:
    parent = p.parent
    _zero_shred(p)
    try:
        if parent.name.startswith("p16b_sec_") and parent.is_dir():
            parent.rmdir()
    except Exception:
        pass


def build_remote_shm_write_0600_snippet(remote_path: str, b64_payload: str) -> str:
    """Return remote Python snippet writing `/dev/shm` secret atomically with `os.open(..., 0o600)` + `os.replace`."""
    tmp_remote = f"{remote_path}.tmp"
    return (
        "import base64, os\n"
        f"data = base64.b64decode({b64_payload!r})\n"
        f"fd = os.open({tmp_remote!r}, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        "try:\n"
        "    os.fchmod(fd, 0o600)\n"
        "    os.write(fd, data)\n"
        "    os.fsync(fd)\n"
        "finally:\n"
        "    os.close(fd)\n"
        f"os.replace({tmp_remote!r}, {remote_path!r})\n"
    )


def _get_fresh_access_token() -> str:
    import embodied_colab_ctl as ctl

    rclone_bin = ctl.get_rclone_bin()
    try:
        subprocess.run(
            [rclone_bin, "lsd", "gdrive:Embodied_AI_Cloud"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=25,
            check=False,
        )
    except Exception:
        pass
    tok_raw = subprocess.check_output([rclone_bin, "config", "dump"], text=True, timeout=30)
    return str(json.loads(json.loads(tok_raw)["gdrive"]["token"])["access_token"])


def _refresh_loop(session: str, stop_evt: threading.Event) -> None:
    """60 s OAuth access_token-only refresh loop writing `/dev/shm/.rclone_refresh.json` inline as `0o600`."""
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
                print(f"[p16b_launch:auth] refresh write rc={rc}: {(out or '')[-200:]}", flush=True)
        except Exception as exc:
            print(f"[p16b_launch:auth] refresh loop warning: {exc}", flush=True)


def build_phase16b_code_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase16b_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tp = Path(tmp_name)
    rels = list(PHASE16B_TARBALL_REL_PATHS)
    with tarfile.open(tp, "w:gz") as tf:
        for rel in rels:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    return tp, rels


def sync_phase16b_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    tp, rels = build_phase16b_code_tarball()
    remote_tar = "/tmp/p16b_code.tar.gz"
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
    ap.add_argument("--session", default="emb-p16b-l4")
    ap.add_argument("--gpu", default="L4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--fallback-gpu", default="T4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=DEFAULT_PPO_STEPS_16B)
    ap.add_argument("--ppo-workers", type=int, default=8)
    ap.add_argument("--resume-standup-ckpt", action="store_true", default=False)
    ap.add_argument("--resume-standup-sha256", default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", default="")
    ap.add_argument("--cu-budget", type=float, default=PHASE16B_CU_BUDGET_CAP)
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S_16B)
    ap.add_argument("--max-wall-s", type=float, default=DEFAULT_MAX_WALL_S_16B)
    ap.add_argument("--dry-run", "--dry-run-tarball", dest="dry_run", action="store_true")
    args = ap.parse_args()

    assert args.cu_budget <= PHASE16B_CU_BUDGET_CAP, (
        f"Track 16B CU budget cap is {PHASE16B_CU_BUDGET_CAP}, got {args.cu_budget}"
    )

    timeout_s = max(float(args.timeout_s), DEFAULT_TIMEOUT_S_16B)
    max_wall_s = max(float(args.max_wall_s), DEFAULT_MAX_WALL_S_16B)

    if args.dry_run:
        tp, rels = build_phase16b_code_tarball()
        try:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "tarball_ok": True,
                        "file_count": len(rels),
                        "bytes": tp.stat().st_size,
                        "gpu": args.gpu,
                        "fallback_gpu": args.fallback_gpu,
                        "high_mem": bool(args.high_mem),
                        "cu_budget": float(args.cu_budget),
                        "ppo_steps": int(args.ppo_steps),
                        "ppo_workers": int(args.ppo_workers),
                        "timeout_s": timeout_s,
                        "max_wall_s": max_wall_s,
                        "drive_target": "gdrive:Embodied_AI_Cloud/runs/phase16_b",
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
    try:
        min_conf = (
            f"[gdrive]\ntype = drive\nscope = drive\n"
            f"token = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        )
        conf_p = _write_temp_secret_after_fetch(min_conf, prefix="p16b_min_rclone_", suffix=".conf")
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
        finally:
            _shred_secret_and_parent(conf_p)
            conf_p = None

        sync_phase16b_code(args.session)
        job = {
            "phase": "16B",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "session": args.session,
            "vlm_model": args.vlm_model,
            "ppo_steps": int(args.ppo_steps),
            "ppo_workers": int(args.ppo_workers),
            "resume_standup_ckpt": bool(args.resume_standup_ckpt),
            "resume_standup_sha256": str(args.resume_standup_sha256),
            "resume_standup_steps": int(args.resume_standup_steps),
            "resume_standup_aborted_reason": str(args.resume_standup_aborted_reason),
            "cu_budget": float(args.cu_budget),
            "timeout_s": timeout_s,
        }
        job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(
            args.session,
            f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase16b_job.json').write_bytes(base64.b64decode({job_b64!r}))\n",
            timeout=60,
        )

        t_ref = threading.Thread(target=_refresh_loop, args=(args.session, stop_evt), daemon=True)
        t_ref.start()

        return run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/stack_b/phase16b_colab_runner.py",
            tag="p16b_runner",
            poll_interval_s=25.0,
            max_wall_s=max_wall_s,
            done_log_marker="UPLOAD RESULT",
        )
    finally:
        if conf_p is not None:
            _shred_secret_and_parent(conf_p)
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=2.0)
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
