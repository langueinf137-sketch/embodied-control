#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 13B on Google Colab (`timeout_s=14400`, `max_wall_s=16200`).

Fixes P0-1 & P0-2 cleanly (mirrors verified `phase12c_colab_launch.py` contract):
  - Calls `embodied_colab_ctl.py up ... --rclone-conf <tmp_conf>` (pushes `/dev/shm/rclone.conf`).
  - Runs 300s `_refresh_loop` updating `/dev/shm/.rclone_refresh.json` (fetch BEFORE `mkstemp`, mode 0600).
  - Calls `run_detached_colab_runner(session, remote_runner_path, tag="p13b_runner", ...)`.
  - Unconditional `finally`: stop refresh loop, zero-shred temp secrets, `stop -s ... --force`, status check.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"

PHASE13B_TARBALL_REL_PATHS: Tuple[str, ...] = (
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
    # Shared Route A VLM client + Pure-new Phase 13B modules
    "stacks/jepa_lewm/phase13a_vlm_client.py",
    "stacks/stack_b/phase13b_biomech_metrics.py",
    "stacks/stack_b/phase13b_interlock.py",
    "stacks/stack_b/phase13b_standup_rl.py",
    "stacks/stack_b/phase13b_eval.py",
    "stacks/stack_b/phase13b_make_preview.py",
    "stacks/stack_b/phase13b_colab_runner.py",
    "stacks/stack_b/phase13b_colab_launch.py",
    "stacks/stack_b/test_phase13b.py",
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


def _write_temp_secret_after_fetch(payload: str, *, prefix: str, suffix: str) -> Path:
    fd, tname = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    try:
        os.chmod(tname, 0o600)
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return Path(tname)


def _get_fresh_access_token() -> str:
    import embodied_colab_ctl as ctl

    rclone_bin = ctl.get_rclone_bin()
    try:
        subprocess.run(
            [rclone_bin, "lsd", "gdrive:Embodied_AI_Cloud"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25, check=False,
        )
    except Exception:
        pass
    tok_raw = subprocess.check_output([rclone_bin, "config", "dump"], text=True, timeout=30)
    return str(json.loads(json.loads(tok_raw)["gdrive"]["token"])["access_token"])


def _refresh_loop(session: str, stop_evt: threading.Event) -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    while not stop_evt.wait(60.0):
        p: Optional[Path] = None
        try:
            minimal = json.dumps({"access_token": _get_fresh_access_token()})
            p = _write_temp_secret_after_fetch(minimal, prefix="p13b_tok_", suffix=".json")
            res = subprocess.run([colab, "upload", "-s", session, str(p), RCLONE_REFRESH_SHM_JSON], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=45, check=False)
            if res.returncode != 0:
                print(f"[p13b_launch:auth] refresh upload rc={res.returncode}: {(res.stdout or '')[-200:]}", flush=True)
        except Exception as exc:
            print(f"[p13b_launch:auth] refresh loop warning: {exc}", flush=True)
        finally:
            if p is not None:
                _zero_shred(p)


def build_phase13b_code_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase13b_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tp = Path(tmp_name)
    rels = list(PHASE13B_TARBALL_REL_PATHS)
    with tarfile.open(tp, "w:gz") as tf:
        for rel in rels:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    return tp, rels


def sync_phase13b_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    tp, rels = build_phase13b_code_tarball()
    remote_tar = "/tmp/p13b_code.tar.gz"
    try:
        up = subprocess.run([colab, "upload", "-s", session, str(tp), remote_tar], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        if up.returncode != 0:
            b64 = base64.b64encode(tp.read_bytes()).decode("ascii")
            ctl.run_colab_exec_python(session, f"import base64, pathlib; pathlib.Path({remote_tar!r}).write_bytes(base64.b64decode({b64!r}))\n", timeout=180)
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
    ap.add_argument("--session", default="emb-p13b-t4")
    ap.add_argument("--gpu", default="T4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--fallback-gpu", default="T4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=1_500_000)
    ap.add_argument("--ppo-workers", type=int, default=8)
    ap.add_argument("--resume-standup-ckpt", action="store_true", default=False)
    ap.add_argument("--resume-standup-sha256", default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", default="")
    ap.add_argument("--cu-budget", type=float, default=28.0)
    ap.add_argument("--timeout-s", type=float, default=14400.0)
    ap.add_argument("--max-wall-s", type=float, default=16200.0)
    ap.add_argument("--dry-run-tarball", action="store_true")
    args = ap.parse_args()

    if args.dry_run_tarball:
        tp, rels = build_phase13b_code_tarball()
        try:
            print(json.dumps({"tarball_ok": True, "file_count": len(rels), "bytes": tp.stat().st_size}))
        finally:
            tp.unlink(missing_ok=True)
        return 0

    import embodied_colab_ctl as ctl  # noqa: E402
    from colab_detached_exec import run_detached_colab_runner  # noqa: E402

    assert args.cu_budget <= 28.0, f"Track 13B CU budget cap is 28.0, got {args.cu_budget}"
    timeout_s = max(float(args.timeout_s), 14400.0)
    max_wall_s = max(float(args.max_wall_s), 16200.0)

    stop_evt = threading.Event()
    t_ref: Optional[threading.Thread] = None
    conf_p: Optional[Path] = None
    try:
        min_conf = f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        conf_p = _write_temp_secret_after_fetch(min_conf, prefix="p13b_min_rclone_", suffix=".conf")
        up_cmd = [
            sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "up",
            "-s", args.session,
            "--gpu", args.gpu,
            "--fallback-gpu", args.fallback_gpu,
            "--allow-dual-tier",
            "--cu-budget", str(args.cu_budget),
            "--rclone-conf", str(conf_p),
        ]
        if args.high_mem:
            up_cmd.append("--high-mem")
        try:
            subprocess.run(up_cmd, check=True)
        finally:
            _zero_shred(conf_p)
            conf_p = None

        sync_phase13b_code(args.session)
        job = {
            "phase": "13B",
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
            f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase13b_job.json').write_bytes(base64.b64decode({job_b64!r}))\n",
            timeout=60,
        )

        t_ref = threading.Thread(target=_refresh_loop, args=(args.session, stop_evt), daemon=True)
        t_ref.start()

        return run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/stack_b/phase13b_colab_runner.py",
            tag="p13b_runner",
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
        print(subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
