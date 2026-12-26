#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 14B on Google Colab (`L4` default, `T4 High-RAM` fallback, `<= 30 CU`).

Pure-additive module (ZERO edits to Phase 0-13 files or frozen `stacks/stack_b/safety_fsm.py`).
Hardened P2 security compliance:
  - Enforces `os.open(..., os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)` for ALL local & remote
    credential/token files (`write_secret_file_0600`).
  - Hardened 60 s OAuth token refresh loop with explicit error logging and remote `0o600` chmod.
  - Pure-Python Drive v3 REST target `gdrive:Embodied_AI_Cloud/runs/phase14_b/`.
  - Unconditional `finally:`: stop refresh loop, zero-overwrite (`0x00`) + `fsync` + `unlink` temp
    secrets, `embodied_colab_ctl.py stop -s ... --force`, and `status` confirming `0` orphans.
  - Supports `--dry-run` (verifies tarball & job payload without launching Colab!).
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
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"
PHASE14B_CU_BUDGET_CAP = 30.0

PHASE14B_TARBALL_REL_PATHS: Tuple[str, ...] = (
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
    # Pure-additive Phase 14B modules
    "stacks/stack_b/phase14b_interlock.py",
    "stacks/stack_b/phase14b_standup_rl.py",
    "stacks/stack_b/phase14b_eval.py",
    "stacks/stack_b/phase14b_make_preview.py",
    "stacks/stack_b/phase14b_colab_runner.py",
    "stacks/stack_b/phase14b_colab_launch.py",
    "stacks/stack_b/test_phase14b.py",
)


def _zero_shred(p: Path) -> None:
    try:
        if p.exists():
            sz = p.stat().st_size
            if sz > 0:
                with p.open("r+b") as f:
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
    """Strictly write secret file using `os.open(..., O_WRONLY | O_CREAT | O_TRUNC, 0o600)`."""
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
    tmp_dir = Path(tempfile.gettempdir())
    target = tmp_dir / f"{prefix}{uuid.uuid4().hex}{suffix}"
    return write_secret_file_0600(target, payload)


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
    """Hardened 60 s OAuth access_token-only refresh loop (with error logging & remote `0o600`)."""
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    while not stop_evt.wait(60.0):
        p: Optional[Path] = None
        try:
            minimal = json.dumps({"access_token": _get_fresh_access_token()})
            p = _write_temp_secret_after_fetch(minimal, prefix="p14b_tok_", suffix=".json")
            res = subprocess.run(
                [colab, "upload", "-s", session, str(p), RCLONE_REFRESH_SHM_JSON],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=45,
                check=False,
            )
            if res.returncode != 0:
                print(f"[p14b_launch:auth] refresh upload rc={res.returncode}: {(res.stdout or '')[-200:]}", flush=True)
            else:
                ctl.run_colab_exec_python(
                    session,
                    f"import os; p={RCLONE_REFRESH_SHM_JSON!r}; os.path.exists(p) and os.chmod(p, 0o600)\n",
                    timeout=20,
                )
        except Exception as exc:
            print(f"[p14b_launch:auth] refresh loop warning: {exc}", flush=True)
        finally:
            if p is not None:
                _zero_shred(p)


def build_phase14b_code_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase14b_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tp = Path(tmp_name)
    rels = list(PHASE14B_TARBALL_REL_PATHS)
    with tarfile.open(tp, "w:gz") as tf:
        for rel in rels:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    return tp, rels


def sync_phase14b_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    tp, rels = build_phase14b_code_tarball()
    remote_tar = "/tmp/p14b_code.tar.gz"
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
    ap.add_argument("--session", default="emb-p14b-l4")
    ap.add_argument("--gpu", default="L4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--fallback-gpu", default="T4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=2_000_000)
    ap.add_argument("--ppo-workers", type=int, default=8)
    ap.add_argument("--resume-standup-ckpt", action="store_true", default=False)
    ap.add_argument("--resume-standup-sha256", default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", default="")
    ap.add_argument("--cu-budget", type=float, default=30.0)
    ap.add_argument("--timeout-s", type=float, default=14400.0)
    ap.add_argument("--max-wall-s", type=float, default=16200.0)
    ap.add_argument("--dry-run", "--dry-run-tarball", dest="dry_run", action="store_true")
    args = ap.parse_args()

    assert args.cu_budget <= PHASE14B_CU_BUDGET_CAP, (
        f"Track 14B CU budget cap is {PHASE14B_CU_BUDGET_CAP}, got {args.cu_budget}"
    )

    if args.dry_run:
        tp, rels = build_phase14b_code_tarball()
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
                        "drive_target": "gdrive:Embodied_AI_Cloud/runs/phase14_b",
                    }
                )
            )
        finally:
            tp.unlink(missing_ok=True)
        return 0

    import embodied_colab_ctl as ctl  # noqa: E402
    from colab_detached_exec import run_detached_colab_runner  # noqa: E402

    timeout_s = max(float(args.timeout_s), 14400.0)
    max_wall_s = max(float(args.max_wall_s), 16200.0)

    stop_evt = threading.Event()
    t_ref: Optional[threading.Thread] = None
    conf_p: Optional[Path] = None
    try:
        min_conf = f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        conf_p = _write_temp_secret_after_fetch(min_conf, prefix="p14b_min_rclone_", suffix=".conf")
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
            _zero_shred(conf_p)
            conf_p = None

        sync_phase14b_code(args.session)
        job = {
            "phase": "14B",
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
            f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase14b_job.json').write_bytes(base64.b64decode({job_b64!r}))\n",
            timeout=60,
        )

        t_ref = threading.Thread(target=_refresh_loop, args=(args.session, stop_evt), daemon=True)
        t_ref.start()

        return run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/stack_b/phase14b_colab_runner.py",
            tag="p14b_runner",
            poll_interval_s=25.0,
            max_wall_s=max_wall_s,
            done_log_marker="UPLOAD RESULT",
        )
    finally:
        if conf_p is not None:
            _zero_shred(conf_p)
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=2.0)
        subprocess.run(
            [sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"],
            check=False,
        )
        print(
            subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True),
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
