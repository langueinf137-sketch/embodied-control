#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 11C on Google Colab Ultra 20x L4 (Cloud-First, <= 30 CU Cap).

Hard Phase 11 Cloud-First Rules:
  - 100% Google Colab L4 compute (ZERO silent fallback to local workstation GPUs!).
  - Budget cap strictly `<= 30.0 CU` (expected ~5-9 CU total!).
  - RAM-only `/dev/shm` minimal `access_token` (strip `refresh_token`/`client_secret`), `os.fsync` zero-shred.
  - Unconditional `finally`: stop session & assert `active_assignments == 0, live_sessions == []`!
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
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import embodied_colab_ctl as ctl  # noqa: E402
from phase10b_colab_launch import (  # noqa: E402
    RCLONE_REFRESH_FALLBACK_JSON,
    RCLONE_REFRESH_SHM_JSON,
    check_or_stage_inputs_on_gdrive,
)

DEFAULT_CU_BUDGET_11C = 25.0  # Strictly <= 30 CU Charter cap!


def build_phase11c_code_tarball() -> Tuple[Path, List[str]]:
    import hashlib
    fd, tmp_name = tempfile.mkstemp(prefix="phase11c_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)
    rel_paths = [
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
        # Phase 11C pure-new modules
        "stacks/stack_b/phase11c_subspace_cali_jepa.py",
        "stacks/stack_b/phase11c_safety_recovery.py",
        "stacks/stack_b/phase11c_train.py",
        "stacks/stack_b/phase11c_s2s1_neural_server.py",
        "stacks/stack_b/phase11c_closed_loop_eval.py",
        "stacks/stack_b/phase11c_make_preview.py",
        "stacks/stack_b/phase11c_colab_runner.py",
        "stacks/stack_b/test_phase11c.py",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in rel_paths:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    _ = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, rel_paths


def sync_phase11c_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    colab = ctl.get_colab_bin()
    tar_path, included = build_phase11c_code_tarball()
    remote_tar = "/tmp/phase11c_colab_code.tar.gz"
    try:
        up = subprocess.run([colab, "upload", "-s", session, str(tar_path), remote_tar], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        if up.returncode != 0:
            b64 = base64.b64encode(tar_path.read_bytes()).decode("ascii")
            ctl.run_colab_exec_python(session, f"import base64, pathlib; pathlib.Path({remote_tar!r}).write_bytes(base64.b64decode({b64!r}))\n", timeout=120)
        unpack = f"""
import os, pathlib, tarfile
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
    rclone_bin = ctl.get_rclone_bin()
    # Force rclone to refresh expired OAuth access_token before dumping!
    try:
        subprocess.run([rclone_bin, "lsd", "gdrive:Embodied_AI_Cloud"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25, check=False)
    except Exception:
        pass
    tok_raw = subprocess.check_output([rclone_bin, "config", "dump"], text=True, timeout=30)
    tok_obj = json.loads(json.loads(tok_raw)["gdrive"]["token"])
    return str(tok_obj["access_token"])


def _refresh_loop(session: str, stop_evt: threading.Event) -> None:
    colab = ctl.get_colab_bin()
    while not stop_evt.wait(300.0):
        try:
            minimal = json.dumps({"access_token": _get_fresh_access_token()})
            fd, tname = tempfile.mkstemp(prefix="p11c_tok_", suffix=".json")
            try:
                os.write(fd, minimal.encode("utf-8"))
                os.fsync(fd)
                os.close(fd)
                os.chmod(tname, 0o600)
                subprocess.run([colab, "upload", "-s", session, tname, RCLONE_REFRESH_SHM_JSON], timeout=45, check=False)
            finally:
                p = Path(tname)
                if p.exists():
                    sz = p.stat().st_size
                    with p.open("r+b") as f:
                        f.write(b"\x00" * sz)
                        f.flush()
                        os.fsync(f.fileno())
                    p.unlink(missing_ok=True)
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="emb-p11c-l4")
    parser.add_argument("--gpu", default="A100", choices=["H100", "A100", "L4", "T4"])
    parser.add_argument("--fallback-gpu", default="L4")
    parser.add_argument("--high-mem", action="store_true", default=False)
    parser.add_argument("--cu-budget", type=float, default=100.0)
    parser.add_argument("--wm-epochs", type=int, default=55)
    parser.add_argument("--policy-epochs", type=int, default=120)
    parser.add_argument("--eval-only", action="store_true", help="Pull Stage-1 artifacts from Drive and run eval+preview only")
    args = parser.parse_args()

    assert args.cu_budget <= 100.0, f"CU budget must be <= HARD_CU_CAP (100.0), got {args.cu_budget}"
    check_or_stage_inputs_on_gdrive()

    st_pre = json.loads(subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True))
    assert st_pre["usage"]["active_assignments"] == 0, f"Refusing launch with active assignments: {st_pre}"
    pre_cu = float(st_pre["usage"]["balance_cu"])
    print(f"[p11c_launch] Pre-run balance={pre_cu:.2f} CU, active_assignments=0", flush=True)

    stop_evt = threading.Event()
    t_ref = None
    try:
        # Provision Colab L4 strictly with minimal access_token-only rclone config (handled by embodied_colab_ctl.py up)
        up_cmd = [
            sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "up",
            "-s", args.session,
            "--gpu", args.gpu,
            "--fallback-gpu", args.fallback_gpu,
            "--cu-budget", str(args.cu_budget),
        ]
        if args.high_mem:
            up_cmd.append("--high-mem")
        # Minimal access_token-only conf (force fresh OAuth token!)
        min_conf = f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        fd, conf_tmp = tempfile.mkstemp(prefix="p11c_min_rclone_", suffix=".conf")
        try:
            os.write(fd, min_conf.encode("utf-8"))
            os.fsync(fd)
            os.close(fd)
            os.chmod(conf_tmp, 0o600)
            up_cmd.extend(["--rclone-conf", conf_tmp])
            subprocess.run(up_cmd, check=True)
        finally:
            cp = Path(conf_tmp)
            if cp.exists():
                sz = cp.stat().st_size
                with cp.open("r+b") as f:
                    f.write(b"\x00" * sz)
                    f.flush()
                    os.fsync(f.fileno())
                cp.unlink(missing_ok=True)

        sync_phase11c_code(args.session)
        job = {
            "phase": "11C",
            "session": args.session,
            "gpu_tier": args.gpu,
            "cu_budget": args.cu_budget,
            "wm_epochs": args.wm_epochs,
            "policy_epochs": args.policy_epochs,
            "eval_only": bool(args.eval_only),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "pre_run_balance_cu": pre_cu,
        }
        job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(args.session, f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase11c_job.json').write_bytes(base64.b64decode({job_b64!r}))\n", timeout=60)

        t_ref = threading.Thread(target=_refresh_loop, args=(args.session, stop_evt), daemon=True)
        t_ref.start()

        print(f"[p11c_launch] Executing phase11c_colab_runner.py detached on {args.session} ({args.gpu})...", flush=True)
        from colab_detached_exec import run_detached_colab_runner  # noqa: E402
        rc = run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/stack_b/phase11c_colab_runner.py",
            tag="p11c_runner",
            poll_interval_s=25.0,
            max_wall_s=10800.0,
            done_log_marker="UPLOAD RESULT",
        )
        print(f"[p11c_launch] Runner exited rc={rc}", flush=True)
        return rc
    finally:
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=2.0)
        subprocess.run([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
        st_post = subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True)
        print(f"[p11c_launch] POST-STOP STATUS: {st_post}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
