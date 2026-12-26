#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 12C on Google Colab Ultra 20x.

Guarantees:
  - 100% Google Colab compute (ZERO silent fallback to local workstation GPUs!).
  - RAM-only `/dev/shm` minimal `access_token` (`chmod 600`, `mkstemp` AFTER token fetch, zero-shred in `finally`).
  - Detached WebSocket-immune execution via `colab_detached_exec.run_detached_colab_runner`
    (25s poll, `max_wall_s=10800s`, `done_log_marker="UPLOAD RESULT"`).
  - Unconditional `finally`: stop session & check `embodied_colab_ctl.py status`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

PHASE12C_TARBALL_REL_PATHS: Tuple[str, ...] = (
    "bin/colab_embodied_runner.py",
    "bin/embodied_colab_ctl.py",
    "stacks/stack_b/joint_contract.py",
    "stacks/stack_b/rpc_protocol.py",
    "stacks/stack_b/safety_fsm.py",
    "stacks/stack_b/sim2sim_falcon_eval.py",
    "stacks/stack_b/s0_closed_loop_client.py",
    "stacks/stack_b/phase6b_dinov2_jepa_v6.py",
    "stacks/stack_b/phase7b_dinov2_jepa_v7.py",
    "stacks/stack_b/phase7b_g1_env.py",
    "stacks/stack_b/phase7b_collect_data.py",
    "stacks/stack_b/phase8b_mujoco_bg.py",
    "stacks/stack_b/phase8b_collect_bg_pairs.py",
    "stacks/stack_b/phase8b_dinov2_jepa_v8.py",
    "stacks/stack_b/phase8b_safety_mrc.py",
    "stacks/stack_b/phase8b_train_jepa_and_policy.py",
    "stacks/stack_b/phase9b_dinov2_jepa_v9.py",
    "stacks/stack_b/phase9b_safety_mrc.py",
    "stacks/stack_b/phase9b_train_jepa_and_policy.py",
    "stacks/stack_b/phase10b_mujoco_bg.py",
    "stacks/stack_b/phase10b_dinov2_jepa_v10.py",
    "stacks/stack_b/phase10b_safety_mrc.py",
    "stacks/stack_b/phase10b_collect_bg_pairs.py",
    "stacks/stack_b/phase10b_train_jepa_and_policy.py",
    "stacks/stack_b/phase10b_s2s1_neural_server.py",
    "stacks/stack_b/phase10b_closed_loop_eval.py",
    "stacks/stack_b/phase10b_make_preview.py",
    "stacks/stack_b/phase10b_colab_runner.py",
    "stacks/stack_b/phase10b_colab_launch.py",
    # Reused Phase 11C read-only modules
    "stacks/stack_b/phase11c_subspace_cali_jepa.py",
    "stacks/stack_b/phase11c_safety_recovery.py",
    "stacks/stack_b/phase11c_train.py",
    "stacks/stack_b/phase11c_s2s1_neural_server.py",
    "stacks/stack_b/phase11c_closed_loop_eval.py",
    "stacks/stack_b/phase11c_make_preview.py",
    # Pure-new Phase 12C modules
    "stacks/stack_b/phase12c_safety.py",
    "stacks/stack_b/phase12c_train.py",
    "stacks/stack_b/phase12c_s2s1_neural_server.py",
    "stacks/stack_b/phase12c_eval.py",
    "stacks/stack_b/phase12c_make_preview.py",
    "stacks/stack_b/phase12c_colab_runner.py",
    "stacks/stack_b/phase12c_colab_launch.py",
    "stacks/stack_b/test_phase12c.py",
)

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"


def _zero_shred_path(p: Path) -> None:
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


def build_phase12c_code_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase12c_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)
    rel_paths = list(PHASE12C_TARBALL_REL_PATHS)
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in rel_paths:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    _ = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, rel_paths


def sync_phase12c_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    tar_path, included = build_phase12c_code_tarball()
    remote_tar = "/tmp/phase12c_colab_code.tar.gz"
    try:
        up = subprocess.run([colab, "upload", "-s", session, str(tar_path), remote_tar], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        if up.returncode != 0:
            b64 = base64.b64encode(tar_path.read_bytes()).decode("ascii")
            ctl.run_colab_exec_python(session, f"import base64, pathlib; pathlib.Path({remote_tar!r}).write_bytes(base64.b64decode({b64!r}))\n", timeout=120)
        unpack = f"""
import pathlib, tarfile
rr = pathlib.Path({remote_root!r})
rr.mkdir(parents=True, exist_ok=True)
with tarfile.open({remote_tar!r}, 'r:gz') as tf:
    tf.extractall(rr)
pathlib.Path({remote_tar!r}).unlink(missing_ok=True)
print('SYNC_OK', len({included!r}))
"""
        res = ctl.run_colab_exec_python(session, unpack, timeout=90)
        res_out = res.stdout if hasattr(res, "stdout") else str(res)
        res_rc = res.returncode if hasattr(res, "returncode") else 0
        assert res_rc == 0 and "SYNC_OK" in (res_out or ""), f"Code sync failed (rc={res_rc}): {res_out}"
    finally:
        tar_path.unlink(missing_ok=True)


def _get_fresh_access_token() -> str:
    import embodied_colab_ctl as ctl

    rclone_bin = ctl.get_rclone_bin()
    try:
        subprocess.run([rclone_bin, "lsd", "gdrive:Embodied_AI_Cloud"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25, check=False)
    except Exception:
        pass
    tok_raw = subprocess.check_output([rclone_bin, "config", "dump"], text=True, timeout=30)
    tok_obj = json.loads(json.loads(tok_raw)["gdrive"]["token"])
    return str(tok_obj["access_token"])


def _write_temp_secret_after_fetch(payload: str, *, prefix: str, suffix: str) -> Path:
    """Create mode-600 temp secret file ONLY AFTER token fetch succeeds (caller shreds in finally)."""
    fd, tname = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    try:
        os.chmod(tname, 0o600)
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return Path(tname)


def _refresh_loop(session: str, stop_evt: threading.Event) -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    while not stop_evt.wait(300.0):
        p: Path | None = None
        try:
            # Fetch fresh access_token BEFORE mkstemp!
            minimal = json.dumps({"access_token": _get_fresh_access_token()})
            p = _write_temp_secret_after_fetch(minimal, prefix="p12c_tok_", suffix=".json")
            subprocess.run([colab, "upload", "-s", session, str(p), RCLONE_REFRESH_SHM_JSON], timeout=45, check=False)
        except Exception:
            pass
        finally:
            if p is not None:
                _zero_shred_path(p)


def main() -> int:
    import embodied_colab_ctl as ctl
    from colab_detached_exec import run_detached_colab_runner
    from phase10b_colab_launch import check_or_stage_inputs_on_gdrive

    parser = argparse.ArgumentParser(description="Launch Phase 12C on Google Colab Ultra 20x")
    parser.add_argument("--session", default="emb-p12c-l4")
    parser.add_argument("--gpu", default="L4", choices=["H100", "A100", "L4", "T4"])
    parser.add_argument("--fallback-gpu", default="T4", choices=["H100", "A100", "L4", "T4"])
    parser.add_argument("--high-mem", action="store_true", default=False)
    parser.add_argument("--cu-budget", type=float, default=25.0)
    parser.add_argument("--wm-epochs", type=int, default=55)
    parser.add_argument("--policy-epochs", type=int, default=120)
    parser.add_argument("--equal-snr-sigma", type=float, default=0.08)
    parser.add_argument("--cha-margin", type=float, default=1.15)
    parser.add_argument("--eval-only", action="store_true", help="Pull Stage-1 artifacts from Drive and run eval+preview only")
    args = parser.parse_args()

    assert args.cu_budget <= 100.0, f"CU budget must be <= 100.0, got {args.cu_budget}"
    check_or_stage_inputs_on_gdrive()

    st_pre = json.loads(subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True))
    assert st_pre["usage"]["active_assignments"] == 0, f"Refusing launch with active assignments: {st_pre}"
    pre_cu = float(st_pre["usage"]["balance_cu"])
    print(f"[p12c_launch] Pre-run balance={pre_cu:.2f} CU, active_assignments=0", flush=True)

    stop_evt = threading.Event()
    t_ref = None
    conf_p: Path | None = None
    try:
        up_cmd = [
            sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "up",
            "-s", args.session,
            "--gpu", args.gpu,
            "--fallback-gpu", args.fallback_gpu,
            "--cu-budget", str(args.cu_budget),
        ]
        if args.high_mem:
            up_cmd.append("--high-mem")

        # Fetch fresh OAuth access_token FIRST, then mkstemp mode-600 minimal conf!
        min_conf = f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        conf_p = _write_temp_secret_after_fetch(min_conf, prefix="p12c_min_rclone_", suffix=".conf")
        try:
            up_cmd.extend(["--rclone-conf", str(conf_p)])
            subprocess.run(up_cmd, check=True)
        finally:
            _zero_shred_path(conf_p)
            conf_p = None

        sync_phase12c_code(args.session)
        job = {
            "phase": "12C",
            "session": args.session,
            "gpu_tier": args.gpu,
            "fallback_gpu": args.fallback_gpu,
            "high_mem": bool(args.high_mem),
            "cu_budget": args.cu_budget,
            "wm_epochs": args.wm_epochs,
            "policy_epochs": args.policy_epochs,
            "equal_snr_sigma": args.equal_snr_sigma,
            "cha_margin": args.cha_margin,
            "eval_only": bool(args.eval_only),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "pre_run_balance_cu": pre_cu,
        }
        job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(
            args.session,
            f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase12c_job.json').write_bytes(base64.b64decode({job_b64!r}))\n",
            timeout=60,
        )

        t_ref = threading.Thread(target=_refresh_loop, args=(args.session, stop_evt), daemon=True)
        t_ref.start()

        print(f"[p12c_launch] Executing phase12c_colab_runner.py detached on {args.session} ({args.gpu})...", flush=True)
        rc = run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/stack_b/phase12c_colab_runner.py",
            tag="p12c_runner",
            poll_interval_s=25.0,
            max_wall_s=10800.0,
            done_log_marker="UPLOAD RESULT",
        )
        print(f"[p12c_launch] Runner exited rc={rc}", flush=True)
        return rc
    finally:
        if conf_p is not None:
            _zero_shred_path(conf_p)
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=2.0)
        subprocess.run([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
        st_post = subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True)
        print(f"[p12c_launch] POST-STOP STATUS: {st_post}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
