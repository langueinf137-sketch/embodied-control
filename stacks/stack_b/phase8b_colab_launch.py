#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 8B Stage M1 on Google Colab Ultra 20x L4.

Strictly reuses immutable `bin/embodied_colab_ctl.py` (NEVER edits `bin/` or historical Phase 1-7 files!):
  1. Streams compact immutable inputs (~73 MB: `g1_phase7b_scene.mjb`, `s0_contract.json`, `g1_s0_policy.safetensors`)
     from remote host -> `gdrive:Embodied_AI_Cloud/phase8b_inputs/` with ZERO local disk staging (`stream-to-gdrive`).
  2. Records exact pre-run Colab CU balance via `embodied_colab_ctl.py status`.
  3. Provisions Colab `L4` (`--fallback-gpu ""` so we fail fast on L4 unavailability without wasting CU on wrong tier!)
     with `--cu-budget 20.0` via `embodied_colab_ctl.py up` (respecting `EMBODIED_STATE_DIR/quota.lock`).
  4. Syncs ONLY clean Python sources (`bin/colab_embodied_runner.py` + `stacks/stack_b/*.py`) to `/content/embodied-workspace/`
     with SHA-256 verification.
  5. Stages `/content/embodied-workspace/phase8b_job.json` and launches `phase8b_colab_runner.py` with live output +
     HTTP REST re-attach if WebSocket drops mid-run.
  6. Unconditional `finally`: ensures `embodied_colab_ctl.py stop` & `status` confirm `0` active sessions / `0` orphans!
"""

from __future__ import annotations

import argparse
import base64
import configparser
import hashlib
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
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import embodied_colab_ctl as ctl  # noqa: E402

IMMUTABLE_INPUTS: Tuple[Tuple[str, str], ...] = (
    ("/scratch/embodied/runs/stack_b_phase7b/g1_phase7b_scene.mjb", "phase8b_inputs/g1_phase7b_scene.mjb"),
    ("/scratch/embodied/runs/stack_b/s0_ckpt_w1/s0_contract.json", "phase8b_inputs/s0_contract.json"),
    ("/scratch/embodied/runs/stack_b/s0_ckpt_w1/g1_s0_policy.safetensors", "phase8b_inputs/g1_s0_policy.safetensors"),
)


def stage_inputs_to_gdrive() -> List[Dict[str, Any]]:
    """Zero-local-disk stream of compact ~73 MB immutable inputs from remote host -> gdrive:Embodied_AI_Cloud/phase8b_inputs/."""
    results = []
    for src_4090, dst_sub in IMMUTABLE_INPUTS:
        print(f"[p8b_launch] Streaming {Path(src_4090).name} -> gdrive:Embodied_AI_Cloud/{dst_sub}...", flush=True)
        out = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "bin" / "embodied_colab_ctl.py"),
                "stream-to-gdrive",
                "--src-4090",
                src_4090,
                "--dst-gdrive",
                dst_sub,
                "--timeout",
                "300",
            ],
            text=True,
        )
        res = json.loads(out)
        print(
            f"[p8b_launch]   OK: {res['mib']} MiB @ {res['throughput_mib_s']} MiB/s (sha={res['src_sha256'][:12]}...)",
            flush=True,
        )
        results.append(res)
    return results


def build_phase8b_code_tarball() -> Tuple[Path, str, List[str]]:
    """Package ONLY clean Python sources needed on Colab (zero datasets/weights/secrets)."""
    fd, tmp_name = tempfile.mkstemp(prefix="phase8b_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)
    included: List[str] = []

    rel_paths = [
        "bin/colab_embodied_runner.py",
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
        "stacks/stack_b/phase8b_s2s1_neural_server.py",
        "stacks/stack_b/phase8b_closed_loop_eval.py",
        "stacks/stack_b/phase8b_make_preview.py",
        "stacks/stack_b/phase8b_colab_runner.py",
        "stacks/stack_b/test_phase8b.py",
        "stacks/stack_b/run_phase8b_pipeline.sh",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in rel_paths:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing required source file: {fp}"
            tf.add(fp, arcname=rel)
            included.append(rel)
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, sha, included


def sync_phase8b_code(session: str, remote_root: str = "/content/embodied-workspace") -> str:
    colab = ctl.get_colab_bin()
    tar_path, tar_sha, included = build_phase8b_code_tarball()
    remote_tar = "/tmp/phase8b_colab_code.tar.gz"
    try:
        up_res = subprocess.run(
            [colab, "upload", "-s", session, str(tar_path), remote_tar],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        if up_res.returncode != 0:
            b64 = base64.b64encode(tar_path.read_bytes()).decode("ascii")
            ctl.run_colab_exec_python(
                session,
                f"import base64, pathlib; pathlib.Path({remote_tar!r}).write_bytes(base64.b64decode({b64!r}))\n",
                check=True,
                timeout=60.0,
            )
        verify_py = (
            "import hashlib, pathlib, tarfile\n"
            f"tp = pathlib.Path({remote_tar!r})\n"
            "got = hashlib.sha256(tp.read_bytes()).hexdigest()\n"
            f"assert got == {tar_sha!r}, f'SHA mismatch: {{got}}'\n"
            f"dst = pathlib.Path({remote_root!r})\n"
            "dst.mkdir(parents=True, exist_ok=True)\n"
            "with tarfile.open(tp, 'r:gz') as tf:\n"
            "    tf.extractall(dst)\n"
            "tp.unlink(missing_ok=True)\n"
            "print('__P8B_SYNC_OK__:' + got)\n"
        )
        res = ctl.run_colab_exec_python(session, verify_py, check=True, timeout=60.0, proc_timeout_s=90.0)
        if "__P8B_SYNC_OK__:" not in (res.stdout or ""):
            raise RuntimeError(f"Code sync verify failed: {(res.stdout or '')[-400:]}")
        print(f"[p8b_launch] Synced {len(included)} clean source files to {remote_root} (sha={tar_sha[:12]}...)", flush=True)
        return tar_sha
    finally:
        tar_path.unlink(missing_ok=True)


def _get_rclone_token_remaining_s(rclone_conf: Path) -> Tuple[float, str]:
    """Return (seconds_until_expiry, sha256_of_access_token) without ever printing secrets."""
    try:
        cfg = configparser.ConfigParser()
        cfg.read(str(rclone_conf), encoding="utf-8")
        tok = json.loads(cfg["gdrive"]["token"])
        at = str(tok.get("access_token") or "")
        exp_s = str(tok.get("expiry") or "")
        exp_dt = datetime.fromisoformat(exp_s.replace("Z", "+00:00"))
        rem = (exp_dt - datetime.now(timezone.utc)).total_seconds()
        return rem, hashlib.sha256(at.encode("utf-8")).hexdigest()[:12]
    except Exception:
        return -1.0, ""


def ensure_fresh_mac_rclone_token(min_remaining_s: float = 2700.0) -> Tuple[float, str]:
    """Ensure local Mac ~/.config/rclone/rclone.conf has a fresh OAuth access_token."""
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    rem, tok_hash = _get_rclone_token_remaining_s(rclone_conf)
    if rem >= min_remaining_s:
        return rem, tok_hash
    rclone_bin = ctl.get_rclone_bin()
    print(f"[p8b_launch:auth] Local Drive token remaining={rem:.0f}s (< {min_remaining_s:.0f}s); refreshing via rclone about...", flush=True)
    try:
        subprocess.run([rclone_bin, "about", "gdrive:", "--json"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
    except Exception:
        pass
    return _get_rclone_token_remaining_s(rclone_conf)


RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"
RCLONE_REFRESH_FALLBACK_JSON = "/content/scratch/.rclone_refresh.json"


def build_minimal_access_token_payload(rclone_conf: Path) -> Optional[Dict[str, str]]:
    """Extract ONLY short-lived `access_token` + `expiry` (strip `refresh_token` & `client_secret`!) for RAM-only push."""
    try:
        cfg = configparser.ConfigParser()
        cfg.read(str(rclone_conf), encoding="utf-8")
        tok = json.loads(cfg["gdrive"]["token"])
        at = str(tok.get("access_token") or "").strip()
        exp_s = str(tok.get("expiry") or "").strip()
        if not at:
            return None
        return {"access_token": at, "expiry": exp_s}
    except Exception:
        return None


def _shred_local_temp(path: Path) -> None:
    try:
        if path.exists():
            sz = path.stat().st_size
            if sz > 0:
                with path.open("r+b") as f:
                    f.write(b"\x00" * sz)
                    f.flush()
            path.unlink(missing_ok=True)
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass


def _start_background_token_refresher(session: str, stop_evt: threading.Event) -> threading.Thread:
    """Daemon thread that pushes ONLY short-lived access_token JSON via non-blocking HTTP REST (`colab upload`) to RAM `/dev/shm/.rclone_refresh.json`."""
    colab = ctl.get_colab_bin()
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    _, last_pushed_hash = _get_rclone_token_remaining_s(rclone_conf)

    def _loop() -> None:
        nonlocal last_pushed_hash
        while not stop_evt.wait(300.0):  # Check every 5 minutes
            rem, cur_hash = _get_rclone_token_remaining_s(rclone_conf)
            if rem < 1080.0:  # < 18 minutes left -> refresh via rclone about
                try:
                    rclone_bin = ctl.get_rclone_bin()
                    subprocess.run(
                        [rclone_bin, "about", "gdrive:", "--json"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=90,
                    )
                except Exception:
                    pass
                rem, cur_hash = _get_rclone_token_remaining_s(rclone_conf)
            if cur_hash and cur_hash != last_pushed_hash and rem > 300.0:
                payload = build_minimal_access_token_payload(rclone_conf)
                if not payload:
                    continue
                fd_t, tmp_name = tempfile.mkstemp(prefix="p8b_tok_", suffix=".json")
                tmp_p = Path(tmp_name)
                try:
                    os.fchmod(fd_t, 0o600)
                    os.write(fd_t, json.dumps(payload).encode("utf-8"))
                    os.close(fd_t)
                    fd_t = -1
                    # Push minimal access-token-only JSON via Jupyter Contents REST API (never blocks busy IPython kernel!)
                    pushed_dst = None
                    for dst_remote in (RCLONE_REFRESH_SHM_JSON, RCLONE_REFRESH_FALLBACK_JSON):
                        up = subprocess.run(
                            [colab, "upload", "-s", session, str(tmp_p), dst_remote],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=60,
                        )
                        if up.returncode == 0:
                            pushed_dst = dst_remote
                            break
                    if pushed_dst:
                        last_pushed_hash = cur_hash
                        print(
                            f"[p8b_launch:auth] Pushed minimal access-token-only JSON (hash={cur_hash}, valid {rem/60:.1f}m) to {pushed_dst}!",
                            flush=True,
                        )
                except Exception:
                    pass
                finally:
                    if fd_t >= 0:
                        try:
                            os.close(fd_t)
                        except Exception:
                            pass
                    _shred_local_temp(tmp_p)

    th = threading.Thread(target=_loop, daemon=True)
    th.start()
    return th


def run_phase8b_on_colab(
    session: str,
    cu_budget: float = 20.0,
    remote_root: str = "/content/embodied-workspace",
    drive_remote: str = "gdrive:Embodied_AI_Cloud",
    max_reattach_s: float = 7200.0,
) -> Optional[Dict[str, Any]]:
    colab = ctl.get_colab_bin()
    job = {
        "session": session,
        "drive_remote": drive_remote,
        "cu_budget_limit": float(cu_budget),
        "cu_rate_per_hour": 2.33,
        "auto_unassign": True,
    }
    job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
    ctl.run_colab_exec_python(
        session,
        f"import base64, pathlib; p = pathlib.Path({remote_root!r}) / 'phase8b_job.json'; p.write_bytes(base64.b64decode({job_b64!r})); print('JOB_OK')\n",
        check=True,
        timeout=30.0,
    )

    runner_path = ROOT / "stacks" / "stack_b" / "phase8b_colab_runner.py"
    exec_cmd = [
        colab,
        "exec",
        "-s",
        session,
        "--timeout",
        "0",
        "--env",
        f"EMBODIED_WORKSPACE={remote_root}",
        "--env",
        f"EMBODIED_DRIVE_REMOTE={drive_remote}",
        "--env",
        "RCLONE_CONFIG=/dev/shm/rclone.conf",
        "-f",
        str(runner_path),
    ]

    final_payload: Optional[Dict[str, Any]] = None
    ws_dropped = False
    refresher_stop = threading.Event()
    _start_background_token_refresher(session, refresher_stop)
    proc = subprocess.Popen(exec_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            print(line, flush=True)
            if "Connection was lost" in line or "WebSocketConnectionClosedException" in line:
                ws_dropped = True
            if line.startswith("__EMBODIED_COLAB_FINAL__:"):
                try:
                    final_payload = json.loads(line.split(":", 1)[1])
                except Exception:
                    pass
        rc = proc.wait()

        # HTTP REST re-attach if WebSocket dropped mid-run (kernel keeps executing on Colab VM!)
        if final_payload is None and (ws_dropped or rc != 0):
            remote_rep = f"/content/scratch/{session}_final_report.json"
            deadline = time.monotonic() + max_reattach_s
            print(f"[p8b_launch] WS ended before final marker (rc={rc}); polling {remote_rep} via HTTP REST...", flush=True)
            poll_idx = 0
            while time.monotonic() < deadline:
                time.sleep(20.0)
                poll_idx += 1
                fd_r, tmp_r = tempfile.mkstemp(prefix="p8b_rep_", suffix=".json")
                os.close(fd_r)
                tmp_rp = Path(tmp_r)
                try:
                    dl = subprocess.run(
                        [colab, "download", "-s", session, remote_rep, str(tmp_rp)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=45,
                    )
                    if dl.returncode == 0 and tmp_rp.is_file() and tmp_rp.stat().st_size > 10:
                        final_payload = json.loads(tmp_rp.read_text(encoding="utf-8"))
                        print("__EMBODIED_COLAB_FINAL__:" + json.dumps(final_payload, ensure_ascii=False), flush=True)
                        break
                except Exception:
                    pass
                finally:
                    tmp_rp.unlink(missing_ok=True)

                if poll_idx % 6 == 0:
                    print(f"[p8b_launch] Still polling '{session}' ({poll_idx * 20}s elapsed since WS drop)...", flush=True)

                _rc_chk, _out_chk, live_chk = ctl.query_colab_sessions()
                if live_chk is not None and session not in live_chk:
                    print(f"[p8b_launch] Session '{session}' self-unassigned on server; checking Drive final report...", flush=True)
                    break
        return final_payload
    finally:
        refresher_stop.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> int:
    p = argparse.ArgumentParser(description="Launch Phase 8B Stage M1 on Google Colab Ultra 20x L4")
    p.add_argument("-s", "--session", default="emb_p8b_l4")
    p.add_argument("--cu-budget", type=float, default=20.0)
    p.add_argument("--skip-stage-inputs", action="store_true")
    args = p.parse_args()

    # 1. Pre-run CU balance & zero active session verification + ensure fresh Mac Drive OAuth token
    rem_s, tok_h = ensure_fresh_mac_rclone_token(min_remaining_s=2700.0)
    print(f"[p8b_launch:auth] Local Drive OAuth token ready (hash={tok_h}, remaining={rem_s/60:.1f}m)", flush=True)
    pre_status = json.loads(
        subprocess.check_output([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "status"], text=True)
    )
    cu_before = pre_status.get("usage", {}).get("balance_cu")
    print(f"[p8b_launch] Pre-run Colab CU balance: {cu_before} | active_assignments={pre_status.get('usage', {}).get('active_assignments')}", flush=True)

    # 2. Stream compact ~73 MB inputs remote host -> gdrive:Embodied_AI_Cloud/phase8b_inputs/ (zero local disk!)
    if not args.skip_stage_inputs:
        stage_inputs_to_gdrive()

    # 3. Provision Colab L4 strictly (no fallback to wrong GPU!) with 20.0 CU budget
    print(f"[p8b_launch] Provisioning Colab L4 session '{args.session}' (budget={args.cu_budget} CU)...", flush=True)
    up_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bin" / "embodied_colab_ctl.py"),
            "up",
            "-s",
            args.session,
            "--gpu",
            "L4",
            "--fallback-gpu",
            "",
            "--cu-budget",
            str(args.cu_budget),
            "--campaign",
            "phase8b_stage_m1_l4",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if up_proc.returncode != 0:
        print(f"[p8b_launch] FAIL-FAST: Colab L4 provisioning failed:\n{up_proc.stderr}\n{up_proc.stdout}", file=sys.stderr, flush=True)
        subprocess.run([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
        return 2
    print(up_proc.stdout.strip(), flush=True)

    final_payload: Optional[Dict[str, Any]] = None
    try:
        # 4. Sync clean Phase 8B code to Colab VM
        sync_phase8b_code(args.session)
        # 5. Execute full Phase 8B pipeline on Colab L4
        final_payload = run_phase8b_on_colab(args.session, cu_budget=args.cu_budget)
    finally:
        # 6. Unconditional zero-orphan teardown & post-run CU audit!
        time.sleep(2.0)
        subprocess.run(
            [sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"],
            check=False,
        )
        post_status = json.loads(
            subprocess.check_output([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "status"], text=True)
        )
        cu_after = post_status.get("usage", {}).get("balance_cu")
        cu_delta = round(float(cu_before) - float(cu_after), 4) if (cu_before is not None and cu_after is not None) else None
        print(
            json.dumps(
                {
                    "p8b_launch_teardown": {
                        "cu_before": cu_before,
                        "cu_after": cu_after,
                        "cu_spent_actual": cu_delta,
                        "live_sessions": post_status.get("live_sessions"),
                        "active_assignments": post_status.get("usage", {}).get("active_assignments"),
                        "quota_lock_sessions": post_status.get("quota_lock_sessions"),
                    }
                },
                indent=2,
            ),
            flush=True,
        )

    if final_payload is not None and final_payload.get("status") == "PASS":
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
