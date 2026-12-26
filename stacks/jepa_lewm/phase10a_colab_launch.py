#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 10A (A100 Standard Probe -> L4 Fallback, >= 20 GiB).

Provisions a Google Colab GPU (`>= 20 GiB`) using an explicit 2-stage probe plan:
  1. Stage 1: `--gpu A100 --fallback-gpu ""` (NO `--high-mem`, NO `H100`, `--allow-dual-tier`, `--cu-budget 35.0`).
  2. Stage 2 (automatic fallback if A100 Standard is unavailable): clean `stop --force`, then
     `--gpu L4 --fallback-gpu ""` (NO `--high-mem`, `--allow-dual-tier`, `--cu-budget 35.0`).

Bakes in ALL Phase 9 Red-Team security & zero-orphan invariants:
  - Minimal `access_token`-only `--rclone-conf` (`chmod 600`, zero-shredded immediately after provisioning;
    ZERO `refresh_token`, ZERO `client_secret`, ZERO `client_id` ever leave Mac!).
  - Background Mac token refresher pushing fresh minimal `access_token` JSON to `/dev/shm/.rclone_refresh.json`.
  - Clean source tarball sync (`bin/colab_embodied_runner.py`, `bin/embodied_colab_ctl.py`,
    `stacks/jepa_lewm/*.py`) verified by exact SHA-256.
  - Blocking foreground execution of `phase10a_colab_runner.py` with HTTP REST reconnect resilience.
  - Unconditional `finally:` executing `embodied_colab_ctl.py stop --force` + `status` zero-orphan audit!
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

JEPA_DIR = Path(__file__).resolve().parent
ROOT = JEPA_DIR.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import embodied_colab_ctl as ctl  # noqa: E402

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"
RCLONE_REFRESH_FALLBACK_JSON = "/content/scratch/.rclone_refresh.json"
DEFAULT_DRIVE_REMOTE = "gdrive:Embodied_AI_Cloud"
DEFAULT_RUN_DRIVE_REL = "Embodied_AI_Cloud/runs/jepa_v10_4task"
DEFAULT_REMOTE_WORKSPACE = "/content/embodied-workspace"
DEFAULT_PRIMARY_GPU = "A100"
DEFAULT_CU_BUDGET = 35.0
MIN_VRAM_BYTES = 20 * (1024 ** 3)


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


def build_minimal_access_token_payload(rclone_conf: Path) -> Optional[Dict[str, str]]:
    """Extract ONLY short-lived `access_token` + `expiry` (strictly strips `refresh_token`, `client_secret`, `client_id`!)."""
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
    """Build minimal `[gdrive]` INI config containing ONLY short-lived `access_token`."""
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
                    os.fsync(f.fileno())
            path.unlink(missing_ok=True)
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass


def ensure_fresh_mac_rclone_token(min_remaining_s: float = 2700.0) -> Tuple[float, str]:
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    rem, tok_hash = _get_rclone_token_remaining_s(rclone_conf)
    if rem >= min_remaining_s:
        return rem, tok_hash
    rclone_bin = ctl.get_rclone_bin()
    print(f"[p10a_launch:auth] Local Drive token remaining={rem:.0f}s; refreshing via rclone about...", flush=True)
    try:
        subprocess.run(
            [rclone_bin, "about", "gdrive:", "--json"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
    except Exception:
        pass
    return _get_rclone_token_remaining_s(rclone_conf)


def _start_background_token_refresher(session: str, stop_evt: threading.Event) -> threading.Thread:
    colab = ctl.get_colab_bin()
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
                    subprocess.run(
                        [ctl.get_rclone_bin(), "about", "gdrive:", "--json"],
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
                fd_t, tmp_name = tempfile.mkstemp(prefix="p10a_tok_", suffix=".json")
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
                            last_pushed_hash = cur_hash
                            print(
                                f"[p10a_launch:auth] Pushed minimal access_token JSON (hash={cur_hash}) to {dst_remote}",
                                flush=True,
                            )
                            break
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


def build_phase10a_probe_plan(
    *,
    primary_gpu: str = DEFAULT_PRIMARY_GPU,
    enable_l4_fallback: bool = True,
    allow_dual_tier: bool = True,
) -> List[Dict[str, Any]]:
    """Construct Phase 10A GPU probe plan: A100 Standard (NO --high-mem, NO H100!) -> L4 automatic fallback."""
    pg = str(primary_gpu or DEFAULT_PRIMARY_GPU).strip().upper()
    if pg == "H100":
        raise ValueError("Phase 10A forbids H100 provisioning; use A100 Standard with automatic L4 fallback!")
    plan: List[Dict[str, Any]] = [
        {
            "label": f"{pg}_standard",
            "gpu": pg,
            "fallback_gpu": "",
            "high_mem": False,
            "allow_dual_tier": bool(allow_dual_tier),
        }
    ]
    if enable_l4_fallback and pg != "L4":
        plan.append({
            "label": "L4_fallback",
            "gpu": "L4",
            "fallback_gpu": "",
            "high_mem": False,
            "allow_dual_tier": bool(allow_dual_tier),
        })
    return plan


def build_up_cmd(
    *,
    session: str,
    gpu: str,
    fallback_gpu: str,
    high_mem: bool,
    allow_dual_tier: bool,
    cu_budget: float,
    minimal_rclone_conf: Path,
    drive_remote: str = DEFAULT_DRIVE_REMOTE,
) -> List[str]:
    """Construct `embodied_colab_ctl.py up` CLI invocation (never adds --high-mem unless explicitly True; forbids H100)."""
    ctl.validate_drive_target(drive_remote)
    if str(gpu).strip().upper() == "H100" or "H100" in str(fallback_gpu).upper():
        raise ValueError("Phase 10A forbids H100 in embodied_colab_ctl up command!")
    cmd = [
        sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "up",
        "-s", session,
        "--gpu", gpu,
        "--fallback-gpu", fallback_gpu,
        "--cu-budget", str(cu_budget),
        "--campaign", "phase10a_vjepa2_spatial_4task",
        "--remote", drive_remote,
        "--rclone-conf", str(minimal_rclone_conf),
    ]
    if high_mem:
        cmd.append("--high-mem")
    if allow_dual_tier:
        cmd.append("--allow-dual-tier")
    return cmd


def build_phase10a_code_tarball() -> Tuple[Path, str, List[str]]:
    """Package ONLY clean control & jepa_lewm source files (zero secrets/weights/datasets)."""
    fd, tmp_name = tempfile.mkstemp(prefix="phase10a_code_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)
    rel_paths = [
        "bin/colab_embodied_runner.py",
        "bin/embodied_colab_ctl.py",
    ] + [
        str(p.relative_to(ROOT))
        for p in sorted((ROOT / "stacks" / "jepa_lewm").glob("*.py"))
    ]
    included: List[str] = []
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in rel_paths:
            fp = ROOT / rel
            assert fp.is_file(), f"Missing required source file: {fp}"
            tf.add(fp, arcname=rel)
            included.append(rel)
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, sha, included


def sync_phase10a_code(session: str, remote_root: str = DEFAULT_REMOTE_WORKSPACE) -> str:
    colab = ctl.get_colab_bin()
    tar_path, tar_sha, included = build_phase10a_code_tarball()
    remote_tar = "/tmp/phase10a_code.tar.gz"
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
            "print('__P10A_SYNC_OK__:' + got)\n"
        )
        res = ctl.run_colab_exec_python(session, verify_py, check=True, timeout=60.0, proc_timeout_s=90.0)
        if "__P10A_SYNC_OK__:" not in (res.stdout or ""):
            raise RuntimeError(f"Phase 10A code sync verification failed: {(res.stdout or '')[-400:]}")
        print(f"[p10a_launch] Synced {len(included)} clean source files to {remote_root} (sha={tar_sha[:12]}...)", flush=True)
        return tar_sha
    finally:
        tar_path.unlink(missing_ok=True)


def run_colab_phase10a(
    session: str,
    job: Dict[str, Any],
    *,
    remote_root: str = DEFAULT_REMOTE_WORKSPACE,
    drive_remote: str = DEFAULT_DRIVE_REMOTE,
    reconnect_poll_timeout_s: float = 18000.0,
) -> Optional[Dict[str, Any]]:
    """Stage `phase10a_job.json`, start background minimal token refresher, and run `phase10a_colab_runner.py`."""
    colab = ctl.get_colab_bin()
    ctl.validate_drive_target(drive_remote)
    job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
    ctl.run_colab_exec_python(
        session,
        f"import base64, pathlib; p = pathlib.Path({remote_root!r}) / 'phase10a_job.json'; "
        f"p.write_bytes(base64.b64decode({job_b64!r})); print('P10A_JOB_OK')\n",
        check=True,
        timeout=30.0,
    )
    runner_path = JEPA_DIR / "phase10a_colab_runner.py"
    exec_cmd = [
        colab, "exec", "-s", session, "--timeout", "0",
        "--env", f"EMBODIED_WORKSPACE={remote_root}",
        "--env", f"EMBODIED_DRIVE_REMOTE={drive_remote}",
        "--env", "RCLONE_CONFIG=/dev/shm/rclone.conf",
        "-f", str(runner_path),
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

        if final_payload is None and (ws_dropped or rc != 0):
            remote_rep = f"/content/scratch/{session}_final_report.json"
            deadline = time.monotonic() + float(reconnect_poll_timeout_s)
            print(f"[p10a_launch] WS ended before final marker (rc={rc}); polling {remote_rep} via HTTP REST...", flush=True)
            while time.monotonic() < deadline:
                time.sleep(20.0)
                fd_r, tmp_r = tempfile.mkstemp(prefix="p10a_rep_", suffix=".json")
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
                _rc_c, _o_c, live_c = ctl.query_colab_sessions()
                if live_c is not None and session not in live_c:
                    print(f"[p10a_launch] Session '{session}' self-unassigned on Colab server.", flush=True)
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
    ap = argparse.ArgumentParser(description="Phase 10A Colab Launcher (A100 Standard Probe -> L4 Fallback)")
    ap.add_argument("-s", "--session", default="emb_p10a")
    ap.add_argument("--gpu", default=DEFAULT_PRIMARY_GPU, help="Primary GPU probe (default: A100 standard; H100 forbidden)")
    ap.add_argument("--no-l4-fallback", dest="enable_l4_fallback", action="store_false", default=True)
    ap.add_argument("--allow-dual-tier", dest="allow_dual_tier", action="store_true", default=True)
    ap.add_argument("--no-allow-dual-tier", dest="allow_dual_tier", action="store_false")
    ap.add_argument("--cu-budget", type=float, default=DEFAULT_CU_BUDGET)
    ap.add_argument("--flow-epochs", type=int, default=100)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ode-steps", type=int, default=4)
    ap.add_argument("--lambda-invar", type=float, default=0.25)
    ap.add_argument("--lambda-vjepa2", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=10200)
    ap.add_argument("--run-drive-rel", default=DEFAULT_RUN_DRIVE_REL)
    ap.add_argument("--probe-rounds", type=int, default=3, help="Number of probe plan rounds to ride through transient Colab 503s")
    ap.add_argument("--quick", action="store_true", help="Fast end-to-end Colab smoke run")
    args = ap.parse_args()

    ctl.validate_drive_target(f"gdrive:{args.run_drive_rel.lstrip('/')}")
    probe_plan = build_phase10a_probe_plan(
        primary_gpu=args.gpu,
        enable_l4_fallback=args.enable_l4_fallback,
        allow_dual_tier=args.allow_dual_tier,
    )

    rem_s, tok_h = ensure_fresh_mac_rclone_token(min_remaining_s=2700.0)
    print(f"[p10a_launch:auth] Local Drive token ready (hash={tok_h}, remaining={rem_s/60:.1f}m)", flush=True)

    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    min_conf_txt = build_minimal_rclone_conf_text(rclone_conf)
    if not min_conf_txt:
        print("[p10a_launch] FAIL-FAST: Could not build minimal access_token-only rclone config!", file=sys.stderr, flush=True)
        return 2

    pre_status = json.loads(subprocess.check_output([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "status"], text=True))
    cu_before = pre_status.get("usage", {}).get("balance_cu")
    active_before = int(pre_status.get("usage", {}).get("active_assignments") or 0)
    print(
        f"[p10a_launch] Pre-Phase10A Colab CU balance: {cu_before} | "
        f"active_assignments={active_before}",
        flush=True,
    )
    if active_before > 0:
        print(
            f"[p10a_launch] FAIL-FAST: Serial 1-GPU discipline requires active_assignments == 0 (got {active_before})!",
            file=sys.stderr,
            flush=True,
        )
        return 2

    # Probe A100 Standard first (NO --high-mem, NO H100!); on unavailability automatically retry L4!
    # Repeat across `probe_rounds` with 15s cooldown to ride through transient Colab /tun/m/assign 503 waves.
    expanded_plan = probe_plan * max(1, int(args.probe_rounds))
    up_doc: Optional[Dict[str, Any]] = None
    for idx, step_cfg in enumerate(expanded_plan):
        print(
            f"[p10a_launch] Provisioning attempt {idx + 1}/{len(expanded_plan)}: "
            f"{step_cfg['label']} (gpu={step_cfg['gpu']}, high_mem={step_cfg['high_mem']}, "
            f"allow_dual_tier={step_cfg['allow_dual_tier']}, cu_budget={args.cu_budget})",
            flush=True,
        )
        fd_c, tmp_conf_name = tempfile.mkstemp(prefix="p10a_min_rc_", suffix=".conf")
        tmp_conf = Path(tmp_conf_name)
        try:
            os.fchmod(fd_c, 0o600)
            os.write(fd_c, min_conf_txt.encode("utf-8"))
            os.close(fd_c)
            fd_c = -1
            sub_env = os.environ.copy()
            sub_env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "2")
            sub_env.setdefault("COLAB_CLI_RETRY_BACKOFF", "6")
            up_cmd = build_up_cmd(
                session=args.session,
                gpu=step_cfg["gpu"],
                fallback_gpu=step_cfg["fallback_gpu"],
                high_mem=bool(step_cfg["high_mem"]),
                allow_dual_tier=bool(step_cfg["allow_dual_tier"]),
                cu_budget=float(args.cu_budget),
                minimal_rclone_conf=tmp_conf,
                drive_remote=DEFAULT_DRIVE_REMOTE,
            )
            up_proc = subprocess.run(up_cmd, env=sub_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        finally:
            if fd_c >= 0:
                try:
                    os.close(fd_c)
                except Exception:
                    pass
            _shred_local_temp(tmp_conf)

        if up_proc.returncode == 0:
            print(up_proc.stdout.strip(), flush=True)
            up_doc = json.loads(up_proc.stdout)
            break

        print(
            f"[p10a_launch] Attempt {step_cfg['label']} unavailable (rc={up_proc.returncode}): "
            f"{(up_proc.stderr or up_proc.stdout)[-300:]}",
            file=sys.stderr,
            flush=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"],
            check=False,
        )
        if idx + 1 < len(expanded_plan):
            time.sleep(15.0)

    if up_doc is None:
        print("[p10a_launch] FAIL-FAST: All Colab GPU provisioning attempts (A100 Standard & L4) failed!", file=sys.stderr, flush=True)
        return 2

    probe = up_doc.get("probe") or {}
    vram_bytes = int(probe.get("vram_bytes") or 0)
    gpu_name = str(probe.get("gpu_name") or "UNKNOWN_GPU")
    tier = str(probe.get("gpu_tier") or "UNKNOWN")
    cu_rate = {"H100_80GB": 18.0, "A100_80GB": 13.08, "A100_40GB": 10.0, "L4": 2.33, "T4": 1.17}.get(tier, 10.0)
    print(
        f"[p10a_launch] Provisioned HONEST HW: {gpu_name} ({probe.get('vram_gib')} GiB, tier={tier}, rate={cu_rate} CU/hr)",
        flush=True,
    )

    final_payload: Optional[Dict[str, Any]] = None
    try:
        if vram_bytes < MIN_VRAM_BYTES:
            raise RuntimeError(
                f"Phase 10A VRAM FAIL-FAST on launcher: provisioned {gpu_name} "
                f"({probe.get('vram_gib')} GiB < 20 GiB); aborting before code sync!"
            )

        sync_phase10a_code(args.session, remote_root=DEFAULT_REMOTE_WORKSPACE)
        job = {
            "session": args.session,
            "drive_remote": DEFAULT_DRIVE_REMOTE,
            "run_drive_rel": args.run_drive_rel,
            "cu_budget_limit": float(args.cu_budget),
            "cu_rate_per_hour": float(cu_rate),
            "flow_epochs": int(args.flow_epochs),
            "num_shards": int(args.num_shards),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "ode_steps": int(args.ode_steps),
            "lambda_invar": float(args.lambda_invar),
            "lambda_vjepa2": float(args.lambda_vjepa2),
            "seed": int(args.seed),
            "quick": bool(args.quick),
            "auto_unassign": True,
        }
        final_payload = run_colab_phase10a(
            args.session,
            job,
            remote_root=DEFAULT_REMOTE_WORKSPACE,
            drive_remote=DEFAULT_DRIVE_REMOTE,
        )
    finally:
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
        live_sess = post_status.get("live_sessions") or []
        quota_sess = post_status.get("quota_lock_sessions") or {}
        orphan_free = (args.session not in live_sess) and (args.session not in quota_sess)
        print(
            json.dumps(
                {
                    "phase10a_colab_teardown": {
                        "session": args.session,
                        "actual_gpu_name": gpu_name,
                        "actual_gpu_tier": tier,
                        "cu_before": cu_before,
                        "cu_after": cu_after,
                        "cu_spent_actual": cu_delta,
                        "live_sessions": live_sess,
                        "active_assignments": post_status.get("usage", {}).get("active_assignments"),
                        "quota_lock_sessions": quota_sess,
                        "zero_orphans_verified": orphan_free,
                    }
                },
                indent=2,
            ),
            flush=True,
        )

    return 0 if (final_payload is not None and final_payload.get("status") == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
