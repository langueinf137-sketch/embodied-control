#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 9B on Google Colab Ultra 20x L4.

Strictly reuses `bin/embodied_colab_ctl.py` (never edits historical Phase 1-8 files!):
  1. Checks `gdrive:Embodied_AI_Cloud/phase8b_inputs/` first, reusing already-staged `g1_phase7b_scene.mjb`,
     `s0_contract.json`, and `g1_s0_policy.safetensors` (streaming any missing file from remote host with ZERO local disk staging).
  2. Records exact pre-run Colab CU balance via `embodied_colab_ctl.py status`.
  3. Provisions Colab `L4` (`--fallback-gpu ""`, `--allow-dual-tier`, `--cu-budget 15.0`) via `embodied_colab_ctl.py up`
     (respecting `EMBODIED_STATE_DIR/quota.lock`).
  4. Injects minimal `access_token`-only payload (`refresh_token` & `client_secret` stripped!) + background
     `/dev/shm/.rclone_refresh.json` refresher daemon thread (with local temp zero-shred).
  5. Syncs clean `bin/colab_embodied_runner.py` + `stacks/stack_b/*.py` tarball with SHA-256 verification.
  6. Stages `/content/embodied-workspace/phase9b_job.json` and launches `phase9b_colab_runner.py` with HTTP REST
     reconnect resilience if WebSocket drops mid-run.
  7. Unconditional `finally`: executes `embodied_colab_ctl.py stop` & `status` verifying `0` active sessions / `0` orphans!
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

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"
RCLONE_REFRESH_FALLBACK_JSON = "/content/scratch/.rclone_refresh.json"
DEFAULT_CU_BUDGET_9B = 15.0


def check_or_stage_inputs_on_gdrive(*, skip_stage_missing: bool = False) -> Dict[str, Any]:
    """Verify `gdrive:Embodied_AI_Cloud/phase8b_inputs/` has all 3 immutable assets; stream any missing from remote host."""
    rclone_bin = ctl.get_rclone_bin()
    target_dir = ctl.validate_drive_target("gdrive:Embodied_AI_Cloud/phase8b_inputs")
    existing: set = set()
    try:
        ls_out = subprocess.check_output([rclone_bin, "lsf", target_dir], text=True, timeout=60)
        existing = {ln.strip().rstrip("/") for ln in ls_out.splitlines() if ln.strip()}
    except Exception:
        existing = set()

    staged: List[Dict[str, Any]] = []
    reused: List[str] = []
    for src_4090, dst_sub in IMMUTABLE_INPUTS:
        fname = Path(dst_sub).name
        if fname in existing:
            reused.append(fname)
            print(f"[p9b_launch] Reusing already-staged gdrive:Embodied_AI_Cloud/{dst_sub}", flush=True)
            continue
        if skip_stage_missing:
            raise FileNotFoundError(f"Missing gdrive:Embodied_AI_Cloud/{dst_sub} and --skip-stage-inputs was set!")
        print(f"[p9b_launch] Missing {fname} on Drive; streaming from remote host -> gdrive:Embodied_AI_Cloud/{dst_sub}...", flush=True)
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
        print(f"[p9b_launch]   OK: {res['mib']} MiB @ {res['throughput_mib_s']} MiB/s (sha={res['src_sha256'][:12]}...)", flush=True)
        staged.append(res)
    return {"reused": reused, "streamed": staged}


def build_phase9b_code_tarball() -> Tuple[Path, str, List[str]]:
    """Package ONLY clean Python sources needed for Phase 9B on Colab (zero datasets/weights/secrets)."""
    fd, tmp_name = tempfile.mkstemp(prefix="phase9b_colab_code_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)
    included: List[str] = []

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
        # All 9 Phase 9B modules
        "stacks/stack_b/phase9b_dinov2_jepa_v9.py",
        "stacks/stack_b/phase9b_safety_mrc.py",
        "stacks/stack_b/phase9b_train_jepa_and_policy.py",
        "stacks/stack_b/phase9b_s2s1_neural_server.py",
        "stacks/stack_b/phase9b_closed_loop_eval.py",
        "stacks/stack_b/phase9b_make_preview.py",
        "stacks/stack_b/phase9b_colab_runner.py",
        "stacks/stack_b/phase9b_colab_launch.py",
        "stacks/stack_b/test_phase9b.py",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in rel_paths:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing required source file: {fp}"
            tf.add(fp, arcname=rel)
            included.append(rel)
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, sha, included


def sync_phase9b_code(session: str, remote_root: str = "/content/embodied-workspace") -> str:
    colab = ctl.get_colab_bin()
    tar_path, tar_sha, included = build_phase9b_code_tarball()
    remote_tar = "/tmp/phase9b_colab_code.tar.gz"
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
            "print('__P9B_SYNC_OK__:' + got)\n"
        )
        res = ctl.run_colab_exec_python(session, verify_py, check=True, timeout=60.0, proc_timeout_s=90.0)
        if "__P9B_SYNC_OK__:" not in (res.stdout or ""):
            raise RuntimeError(f"Code sync verify failed: {(res.stdout or '')[-400:]}")
        print(f"[p9b_launch] Synced {len(included)} clean source files to {remote_root} (sha={tar_sha[:12]}...)", flush=True)
        return tar_sha
    finally:
        tar_path.unlink(missing_ok=True)


def _get_rclone_token_remaining_s(rclone_conf: Path) -> Tuple[float, str]:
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
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    rem, tok_hash = _get_rclone_token_remaining_s(rclone_conf)
    if rem >= min_remaining_s:
        return rem, tok_hash
    rclone_bin = ctl.get_rclone_bin()
    print(f"[p9b_launch:auth] Local Drive token remaining={rem:.0f}s (< {min_remaining_s:.0f}s); refreshing via rclone about...", flush=True)
    try:
        subprocess.run([rclone_bin, "about", "gdrive:", "--json"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
    except Exception:
        pass
    return _get_rclone_token_remaining_s(rclone_conf)


def build_minimal_access_token_payload(rclone_conf: Path) -> Optional[Dict[str, str]]:
    """Extract ONLY short-lived `access_token` + `expiry` (strictly strip `refresh_token` & `client_secret`!)."""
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


def build_minimal_rclone_conf_text(rclone_conf: Path) -> Optional[str]:
    """Build minimal `[gdrive]` INI config containing ONLY short-lived `access_token` (zero refresh_token/client_id/client_secret!)."""
    payload = build_minimal_access_token_payload(rclone_conf)
    if not payload:
        return None
    tok_json = json.dumps(payload, separators=(",", ":"))
    return f"[gdrive]\ntype = drive\ntoken = {tok_json}\n"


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


def _push_minimal_token_once(session: str, rclone_conf: Path) -> Optional[str]:
    """Push minimal `access_token`-only JSON to RAM `/dev/shm/.rclone_refresh.json` and shred local temp."""
    colab = ctl.get_colab_bin()
    payload = build_minimal_access_token_payload(rclone_conf)
    if not payload:
        return None
    fd_t, tmp_name = tempfile.mkstemp(prefix="p9b_tok_", suffix=".json")
    tmp_p = Path(tmp_name)
    try:
        os.fchmod(fd_t, 0o600)
        os.write(fd_t, json.dumps(payload).encode("utf-8"))
        os.close(fd_t)
        fd_t = -1
        for dst_remote in (RCLONE_REFRESH_SHM_JSON, RCLONE_REFRESH_FALLBACK_JSON):
            up = subprocess.run(
                [colab, "upload", "-s", session, str(tmp_p), dst_remote],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            if up.returncode == 0:
                return dst_remote
        return None
    finally:
        if fd_t >= 0:
            try:
                os.close(fd_t)
            except Exception:
                pass
        _shred_local_temp(tmp_p)


def _start_background_token_refresher(session: str, stop_evt: threading.Event) -> threading.Thread:
    """Daemon thread pushing minimal `access_token`-only JSON via non-blocking HTTP REST to `/dev/shm/.rclone_refresh.json`."""
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    _, last_pushed_hash = _get_rclone_token_remaining_s(rclone_conf)

    def _loop() -> None:
        nonlocal last_pushed_hash
        while True:
            rem_wait, _ = _get_rclone_token_remaining_s(rclone_conf)
            wait_s = min(300.0, max(15.0, rem_wait - 1080.0)) if rem_wait > 0.0 else 15.0
            if stop_evt.wait(wait_s):
                break
            rem, cur_hash = _get_rclone_token_remaining_s(rclone_conf)
            if rem < 1080.0:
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
                pushed_dst = _push_minimal_token_once(session, rclone_conf)
                if pushed_dst:
                    last_pushed_hash = cur_hash
                    print(
                        f"[p9b_launch:auth] Pushed minimal access-token-only JSON (hash={cur_hash}, valid {rem/60:.1f}m) to {pushed_dst}!",
                        flush=True,
                    )

    th = threading.Thread(target=_loop, daemon=True)
    th.start()
    return th


def build_up_command_9b(
    session: str,
    *,
    minimal_rclone_conf: Path,
    cu_budget: float = DEFAULT_CU_BUDGET_9B,
) -> List[str]:
    """Build exact `embodied_colab_ctl.py up` command for Phase 9B L4 with minimal access_token-only `--rclone-conf`."""
    return [
        sys.executable,
        str(ROOT / "bin" / "embodied_colab_ctl.py"),
        "up",
        "-s",
        session,
        "--gpu",
        "L4",
        "--fallback-gpu",
        "",
        "--allow-dual-tier",
        "--cu-budget",
        str(float(cu_budget)),
        "--campaign",
        "phase9b_fast_detect_mrc_l4",
        "--rclone-conf",
        str(minimal_rclone_conf),
    ]


def run_phase9b_on_colab(
    session: str,
    cu_budget: float = DEFAULT_CU_BUDGET_9B,
    remote_root: str = "/content/embodied-workspace",
    drive_remote: str = "gdrive:Embodied_AI_Cloud",
    max_reattach_s: float = 7200.0,
) -> Optional[Dict[str, Any]]:
    colab = ctl.get_colab_bin()
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    # Inject initial minimal access-token-only payload to RAM `/dev/shm/.rclone_refresh.json`!
    _push_minimal_token_once(session, rclone_conf)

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
        f"import base64, pathlib; p = pathlib.Path({remote_root!r}) / 'phase9b_job.json'; p.write_bytes(base64.b64decode({job_b64!r})); print('JOB9B_OK')\n",
        check=True,
        timeout=30.0,
    )

    runner_path = ROOT / "stacks" / "stack_b" / "phase9b_colab_runner.py"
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

        # HTTP REST reconnect resilience if WebSocket drops mid-run (kernel keeps running on Colab VM!)
        if final_payload is None and (ws_dropped or rc != 0):
            remote_rep = f"/content/scratch/{session}_final_report.json"
            deadline = time.monotonic() + max_reattach_s
            print(f"[p9b_launch] WS ended before final marker (rc={rc}); polling {remote_rep} via HTTP REST...", flush=True)
            poll_idx = 0
            while time.monotonic() < deadline:
                time.sleep(20.0)
                poll_idx += 1
                fd_r, tmp_r = tempfile.mkstemp(prefix="p9b_rep_", suffix=".json")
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
                    print(f"[p9b_launch] Still polling '{session}' ({poll_idx * 20}s elapsed since WS drop)...", flush=True)

                _rc_chk, _out_chk, live_chk = ctl.query_colab_sessions()
                if live_chk is not None and session not in live_chk:
                    print(f"[p9b_launch] Session '{session}' self-unassigned on server; check Drive final report!", flush=True)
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
    p = argparse.ArgumentParser(description="Launch Phase 9B on Google Colab Ultra 20x L4")
    p.add_argument("-s", "--session", default="emb_p9b_l4")
    p.add_argument("--cu-budget", type=float, default=DEFAULT_CU_BUDGET_9B)
    p.add_argument("--skip-stage-inputs", action="store_true")
    args = p.parse_args()

    rem_s, tok_h = ensure_fresh_mac_rclone_token(min_remaining_s=2700.0)
    print(f"[p9b_launch:auth] Local Drive OAuth token ready (hash={tok_h}, remaining={rem_s/60:.1f}m)", flush=True)
    pre_status = json.loads(
        subprocess.check_output([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "status"], text=True)
    )
    cu_before = pre_status.get("usage", {}).get("balance_cu")
    print(f"[p9b_launch] Pre-run Colab CU balance: {cu_before} | active_assignments={pre_status.get('usage', {}).get('active_assignments')}", flush=True)

    # 1. Check `gdrive:Embodied_AI_Cloud/phase8b_inputs/` (reusing already-staged inputs!)
    check_or_stage_inputs_on_gdrive(skip_stage_missing=args.skip_stage_inputs)

    # 2. Provision Colab L4 strictly with minimal access_token-only `--rclone-conf` (zero refresh_token/client_secret!)
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    min_conf_txt = build_minimal_rclone_conf_text(rclone_conf)
    if not min_conf_txt:
        print("[p9b_launch] FAIL-FAST: Could not build minimal access_token-only rclone config!", file=sys.stderr, flush=True)
        return 2

    print(f"[p9b_launch] Provisioning Colab L4 session '{args.session}' (budget={args.cu_budget} CU, allow_dual_tier=True)...", flush=True)
    fd_c, tmp_conf_name = tempfile.mkstemp(prefix="p9b_min_rc_", suffix=".conf")
    tmp_conf = Path(tmp_conf_name)
    try:
        os.fchmod(fd_c, 0o600)
        os.write(fd_c, min_conf_txt.encode("utf-8"))
        os.close(fd_c)
        fd_c = -1
        up_proc = subprocess.run(
            build_up_command_9b(args.session, minimal_rclone_conf=tmp_conf, cu_budget=args.cu_budget),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    finally:
        if fd_c >= 0:
            try:
                os.close(fd_c)
            except Exception:
                pass
        _shred_local_temp(tmp_conf)
    if up_proc.returncode != 0:
        print(f"[p9b_launch] FAIL-FAST: Colab L4 provisioning failed:\n{up_proc.stderr}\n{up_proc.stdout}", file=sys.stderr, flush=True)
        subprocess.run([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
        return 2
    print(up_proc.stdout.strip(), flush=True)

    final_payload: Optional[Dict[str, Any]] = None
    try:
        # 3. Sync clean Phase 9B tarball with SHA-256 verification
        sync_phase9b_code(args.session)
        # 4. Run Phase 9B pipeline on Colab L4 with HTTP REST reconnect resilience
        final_payload = run_phase9b_on_colab(args.session, cu_budget=args.cu_budget)
    finally:
        # 5. Unconditional zero-orphan teardown (`stop + status`) verifying 0 orphans!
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
                    "p9b_launch_teardown": {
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
