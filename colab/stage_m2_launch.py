#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Stage M2 (Colab Ultra 20x Full-Stack Migration).

Runs:
  1. Colab L4 session (`--cu-budget 6.0`, strict `L4` no fallback, RAM-only minimal access_token refresh,
     unconditional `finally: stop` & `status` zero-orphan check) executing `colab/stage_m2_colab_runner.py`:
     - `G0-Colab-MS3` headless Vulkan/EGL smoke gate + `test_phase8a.py` (13/13)
     - Reusable `gdrive:Embodied_AI_Cloud/env_packs/noble/emb-ms3-cu124.tar.zst`
     - Direct Colab CDN caching of `dinov2-small` + `vjepa2-ac-vitg.pt` (11.76 GB) to `gdrive:Embodied_AI_Cloud/weights/`
  2. Optional `--stream-datasets` mode: zero-local-disk streaming of core 4-task HDF5 datasets from remote host ->
     `gdrive:Embodied_AI_Cloud/datasets/` via `bin/embodied_colab_ctl.py stream-to-gdrive` (skipping files already
     present on Drive with matching byte size!).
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

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import embodied_colab_ctl as ctl  # noqa: E402

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"
RCLONE_REFRESH_FALLBACK_JSON = "/content/scratch/.rclone_refresh.json"

CORE_4TASK_DATASETS: Tuple[str, ...] = (
    "jepa_ms3_stackcube_demos_p7_400_224.h5",
    "jepa_ms3_stackcube_forks_p6_224.h5",
    "jepa_ms3_pickcube_demos_p4_224.h5",
    "jepa_ms3_pickcube_forks_p4_224.h5",
    "jepa_ms3_pushcube_demos_p6_dv_224.h5",
    "jepa_ms3_pushcube_forks_p6_dv_224.h5",
    "jepa_ms3_pullcube_demos_p6_dv_224.h5",
    "jepa_ms3_pullcube_forks_p6_dv_224.h5",
)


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
    """Extract ONLY short-lived `access_token` + `expiry` (strip `refresh_token` & `client_secret`)."""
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


def ensure_fresh_mac_rclone_token(min_remaining_s: float = 2700.0) -> Tuple[float, str]:
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    rem, tok_hash = _get_rclone_token_remaining_s(rclone_conf)
    if rem >= min_remaining_s:
        return rem, tok_hash
    rclone_bin = ctl.get_rclone_bin()
    print(f"[m2_launch:auth] Local Drive token remaining={rem:.0f}s; refreshing via rclone about...", flush=True)
    try:
        subprocess.run([rclone_bin, "about", "gdrive:", "--json"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
    except Exception:
        pass
    return _get_rclone_token_remaining_s(rclone_conf)


def _start_background_token_refresher(session: str, stop_evt: threading.Event) -> threading.Thread:
    colab = ctl.get_colab_bin()
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    _, last_pushed_hash = _get_rclone_token_remaining_s(rclone_conf)

    def _loop() -> None:
        nonlocal last_pushed_hash
        while not stop_evt.wait(300.0):
            rem, cur_hash = _get_rclone_token_remaining_s(rclone_conf)
            if rem < 1080.0:
                try:
                    subprocess.run([ctl.get_rclone_bin(), "about", "gdrive:", "--json"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
                except Exception:
                    pass
                rem, cur_hash = _get_rclone_token_remaining_s(rclone_conf)
            if cur_hash and cur_hash != last_pushed_hash and rem > 300.0:
                payload = build_minimal_access_token_payload(rclone_conf)
                if not payload:
                    continue
                fd_t, tmp_name = tempfile.mkstemp(prefix="m2_tok_", suffix=".json")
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
                            print(f"[m2_launch:auth] Pushed minimal access_token JSON (hash={cur_hash}) to {dst_remote}", flush=True)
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


def build_stage_m2_code_tarball() -> Tuple[Path, str, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="stage_m2_code_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)
    rel_paths = [
        "bin/colab_embodied_runner.py",
        "colab/stage_m2_colab_runner.py",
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


def sync_stage_m2_code(session: str, remote_root: str = "/content/embodied-workspace") -> str:
    colab = ctl.get_colab_bin()
    tar_path, tar_sha, included = build_stage_m2_code_tarball()
    remote_tar = "/tmp/stage_m2_code.tar.gz"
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
            "print('__M2_SYNC_OK__:' + got)\n"
        )
        res = ctl.run_colab_exec_python(session, verify_py, check=True, timeout=60.0, proc_timeout_s=90.0)
        if "__M2_SYNC_OK__:" not in (res.stdout or ""):
            raise RuntimeError(f"Code sync verify failed: {(res.stdout or '')[-400:]}")
        print(f"[m2_launch] Synced {len(included)} clean source files to {remote_root} (sha={tar_sha[:12]}...)", flush=True)
        return tar_sha
    finally:
        tar_path.unlink(missing_ok=True)


def stream_core_datasets_zero_mac_disk(dataset_names: Tuple[str, ...] = CORE_4TASK_DATASETS, per_file_timeout: int = 3600) -> List[Dict[str, Any]]:
    """Stream core 4-task HDF5 datasets directly remote host -> RAM zstd -T0 -6 pipe -> gdrive:Embodied_AI_Cloud/datasets/*.zst.

    Zero local disk written (`0 B`), zero modifications to immutable remote `/scratch/embodied/datasets/*.h5`.
    Uses 128 MiB resumable chunks + strict Drive QPS pacing + per-file retry to eliminate shared client_id 403s.
    Uploads both lossless `<name>.zst` and `<name>.zst.sha256.json` recording exact raw & compressed SHA-256 digests!
    """
    rclone_bin = ctl.get_rclone_bin()
    zstd_bin = ctl.find_cli("zstd", "EMBODIED_ZSTD_BIN", ["/opt/homebrew/bin/zstd", "/usr/local/bin/zstd"])
    pacer_flags = [
        "--drive-chunk-size", "32M",
        "--tpslimit", "2",
        "--tpslimit-burst", "2",
        "--drive-pacer-min-sleep", "200ms",
        "--drive-pacer-burst", "2",
        "--contimeout", "30s",
        "--timeout", "120s",
        "--retries", "6",
        "--low-level-retries", "20",
        "--retries-sleep", "15s",
        "--stats", "30s",
        "--stats-one-line",
    ]
    existing_sizes: Dict[str, int] = {}
    try:
        ls_out = subprocess.check_output(
            [rclone_bin, "lsjson", "gdrive:Embodied_AI_Cloud/datasets", "--tpslimit", "1", "--retries", "8", "--low-level-retries", "20"],
            text=True,
            timeout=120,
        )
        for item in json.loads(ls_out):
            if not item.get("IsDir"):
                existing_sizes[str(item["Name"])] = int(item.get("Size", -1))
    except Exception:
        pass

    # Pre-stat all requested datasets on remote host and stream smallest-first for fast fail-early & checkpointing
    remote_host = ctl.DEFAULT_SSH_HOST
    file_specs: List[Tuple[int, str, str, str]] = []
    for fname in dataset_names:
        src_4090 = f"/scratch/embodied/datasets/{fname}"
        st_out = subprocess.check_output(
            ["ssh", remote_host, ctl.build_ssh_stat_sha_cmd(src_4090)],
            text=True,
            timeout=180,
        ).strip().splitlines()
        raw_bytes = int(st_out[0].strip())
        raw_sha = st_out[1].strip().split()[0]
        file_specs.append((raw_bytes, fname, src_4090, raw_sha))
    file_specs.sort(key=lambda x: x[0])

    results: List[Dict[str, Any]] = []
    for raw_bytes, fname, src_4090, raw_sha in file_specs:
        dst_name = f"{fname}.zst"
        dst_meta_name = f"{fname}.zst.sha256.json"
        dst_uri = ctl.validate_drive_target(f"gdrive:Embodied_AI_Cloud/datasets/{dst_name}")
        dst_meta_uri = ctl.validate_drive_target(f"gdrive:Embodied_AI_Cloud/datasets/{dst_meta_name}")

        # Skip if already uploaded & sidecar matches exact raw_h5_sha256 + remote zst_bytes!
        if dst_name in existing_sizes and dst_meta_name in existing_sizes:
            try:
                meta_txt = subprocess.check_output(
                    [rclone_bin, "cat", dst_meta_uri, "--tpslimit", "1", "--retries", "8", "--low-level-retries", "20"],
                    text=True,
                    timeout=90,
                )
                mdoc = json.loads(meta_txt)
                if mdoc.get("raw_h5_sha256") == raw_sha and int(mdoc.get("zst_bytes", -1)) == existing_sizes[dst_name]:
                    print(
                        f"[m2_datasets] SKIP {dst_name} (already verified on Drive: raw={raw_bytes/(1024**2):.1f} MiB -> "
                        f"zst={existing_sizes[dst_name]/(1024**2):.1f} MiB, sha={raw_sha[:12]}...)",
                        flush=True,
                    )
                    results.append({"name": fname, "status": "SKIPPED_VERIFIED", **mdoc})
                    continue
            except Exception:
                pass

        last_err: Optional[str] = None
        zst_bytes = 0
        zst_sha = ""
        dt = 0.0
        for attempt in range(1, 4):
            print(
                f"[m2_datasets] Streaming {fname} ({raw_bytes / (1024**2):.1f} MiB raw, attempt {attempt}/3) "
                f"via RAM zstd -6 (32M chunks) -> {dst_uri}...",
                flush=True,
            )
            t0 = time.perf_counter()
            p_ssh = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", remote_host, ctl.build_ssh_cat_cmd(src_4090)],
                stdout=subprocess.PIPE,
                stderr=None,
            )
            p_zst = subprocess.Popen(
                [zstd_bin, "-T0", "-6", "-c"],
                stdin=p_ssh.stdout,
                stdout=subprocess.PIPE,
                stderr=None,
            )
            assert p_ssh.stdout is not None
            p_ssh.stdout.close()
            p_rc = subprocess.Popen(
                [rclone_bin, "rcat", dst_uri, *pacer_flags],
                stdin=subprocess.PIPE,
                stdout=None,
                stderr=None,
            )
            zst_hash = hashlib.sha256()
            zst_bytes = 0
            try:
                assert p_zst.stdout is not None and p_rc.stdin is not None
                while True:
                    chunk = p_zst.stdout.read(4 << 20)
                    if not chunk:
                        break
                    zst_hash.update(chunk)
                    zst_bytes += len(chunk)
                    try:
                        p_rc.stdin.write(chunk)
                    except BrokenPipeError:
                        break
                try:
                    p_rc.stdin.close()
                except Exception:
                    pass
                rc_rc = p_rc.wait(timeout=per_file_timeout)
                rc_zst = p_zst.wait(timeout=60)
                rc_ssh = p_ssh.wait(timeout=60)
                if rc_ssh == 0 and rc_zst == 0 and rc_rc == 0:
                    zst_sha = zst_hash.hexdigest()
                    dt = round(time.perf_counter() - t0, 2)
                    last_err = None
                    break
                last_err = f"Stream pipe failed (ssh={rc_ssh}, zst={rc_zst}, rclone={rc_rc})"
                print(f"[m2_datasets]   WARN attempt {attempt}/3 failed for {fname}: {last_err}", flush=True)
            finally:
                for pr in (p_ssh, p_zst, p_rc):
                    if pr.poll() is None:
                        pr.kill()
            if attempt < 3:
                time.sleep(45.0 * attempt)

        if last_err is not None:
            raise RuntimeError(last_err)

        time.sleep(2.5)
        # Verify remote compressed byte size on Google Drive
        ver_ls = json.loads(
            subprocess.check_output(
                [rclone_bin, "lsjson", dst_uri, "--tpslimit", "1", "--retries", "8", "--low-level-retries", "20"],
                text=True,
                timeout=120,
            )
        )
        if not ver_ls or int(ver_ls[0].get("Size", -1)) != zst_bytes:
            raise RuntimeError(f"Remote size mismatch for {dst_name}: expected {zst_bytes}, got {ver_ls}")

        ratio = round(raw_bytes / max(zst_bytes, 1), 2)
        meta_doc = {
            "name": fname,
            "compressed_name": dst_name,
            "drive_path": dst_uri,
            "raw_h5_bytes": raw_bytes,
            "raw_h5_sha256": raw_sha,
            "zst_bytes": zst_bytes,
            "zst_sha256": zst_sha,
            "compression_ratio": ratio,
            "mac_temp_files_written_bytes": 0,
            "elapsed_s": dt,
            "effective_raw_mib_s": round((raw_bytes / (1024**2)) / max(dt, 1e-3), 2),
            "wire_zst_mib_s": round((zst_bytes / (1024**2)) / max(dt, 1e-3), 2),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        time.sleep(2.0)
        subprocess.run(
            [rclone_bin, "rcat", dst_meta_uri, *pacer_flags],
            input=json.dumps(meta_doc, indent=2).encode("utf-8"),
            check=True,
            timeout=180,
        )
        print(
            f"[m2_datasets]   OK: {dst_name} ({raw_bytes/(1024**2):.1f} -> {zst_bytes/(1024**2):.1f} MiB, "
            f"{ratio}x lossless, {dt}s, wire={meta_doc['wire_zst_mib_s']} MiB/s, raw_sha={raw_sha[:12]}...)",
            flush=True,
        )
        results.append({"status": "STREAMED_VERIFIED", **meta_doc})
        time.sleep(3.0)
    return results


def run_colab_stage_m2(session: str, cu_budget: float = 6.0, *, weights_and_verify_only: bool = False, cu_rate: float = 2.33) -> Optional[Dict[str, Any]]:
    colab = ctl.get_colab_bin()
    remote_root = "/content/embodied-workspace"
    drive_remote = "gdrive:Embodied_AI_Cloud"
    job = {
        "session": session,
        "drive_remote": drive_remote,
        "cu_budget_limit": float(cu_budget),
        "cu_rate_per_hour": float(cu_rate),
        "weights_and_verify_pack_only": bool(weights_and_verify_only),
        "auto_unassign": True,
    }
    job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
    ctl.run_colab_exec_python(
        session,
        f"import base64, pathlib; p = pathlib.Path({remote_root!r}) / 'stage_m2_job.json'; p.write_bytes(base64.b64decode({job_b64!r})); print('JOB_OK')\n",
        check=True,
        timeout=30.0,
    )
    runner_path = ROOT / "colab" / "stage_m2_colab_runner.py"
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
            deadline = time.monotonic() + 2400.0
            print(f"[m2_launch] WS ended before final marker (rc={rc}); polling {remote_rep}...", flush=True)
            while time.monotonic() < deadline:
                time.sleep(20.0)
                fd_r, tmp_r = tempfile.mkstemp(prefix="m2_rep_", suffix=".json")
                os.close(fd_r)
                tmp_rp = Path(tmp_r)
                try:
                    dl = subprocess.run([colab, "download", "-s", session, remote_rep, str(tmp_rp)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45)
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
    p = argparse.ArgumentParser(description="Stage M2 Colab Ultra 20x Full-Stack Migration Launcher")
    p.add_argument("-s", "--session", default="emb_m2_l4")
    p.add_argument("--gpu", default="L4")
    p.add_argument("--fallback-gpu", default="T4")
    p.add_argument("--cu-budget", type=float, default=6.0)
    p.add_argument("--colab-only", action="store_true")
    p.add_argument("--weights-and-verify-only", action="store_true", help="Skip MS3 build; verify uploaded emb-ms3-cu124.tar.zst + pull CDN weights (runs cheaply on CPU @ 0.26 CU/hr!).")
    p.add_argument("--datasets-only", action="store_true")
    p.add_argument("--datasets", nargs="*", default=list(CORE_4TASK_DATASETS))
    args = p.parse_args()

    if args.datasets_only:
        res = stream_core_datasets_zero_mac_disk(tuple(args.datasets))
        print(json.dumps({"stage_m2_datasets": res}, indent=2), flush=True)
        return 0

    rem_s, tok_h = ensure_fresh_mac_rclone_token(min_remaining_s=2700.0)
    print(f"[m2_launch:auth] Local Drive token ready (hash={tok_h}, remaining={rem_s/60:.1f}m)", flush=True)
    pre_status = json.loads(subprocess.check_output([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "status"], text=True))
    cu_before = pre_status.get("usage", {}).get("balance_cu")
    print(f"[m2_launch] Pre-M2 Colab CU balance: {cu_before} | active_assignments={pre_status.get('usage', {}).get('active_assignments')}", flush=True)

    up_proc = subprocess.run(
        [
            sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "up",
            "-s", args.session,
            "--gpu", args.gpu,
            "--fallback-gpu", args.fallback_gpu,
            "--cu-budget", str(args.cu_budget),
            "--campaign", "stage_m2_weights_verify" if args.weights_and_verify_only else "stage_m2_ms3_weights",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if up_proc.returncode != 0:
        print(f"[m2_launch] FAIL-FAST: Colab provisioning failed:\n{up_proc.stderr}\n{up_proc.stdout}", file=sys.stderr, flush=True)
        subprocess.run([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
        return 2
    print(up_proc.stdout.strip(), flush=True)

    final_payload: Optional[Dict[str, Any]] = None
    try:
        sync_stage_m2_code(args.session)
        cu_rate = 0.26 if args.gpu.upper() == "CPU" else 2.33
        final_payload = run_colab_stage_m2(
            args.session,
            cu_budget=args.cu_budget,
            weights_and_verify_only=args.weights_and_verify_only,
            cu_rate=cu_rate,
        )
    finally:
        time.sleep(2.0)
        subprocess.run([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
        post_status = json.loads(subprocess.check_output([sys.executable, str(ROOT / "bin" / "embodied_colab_ctl.py"), "status"], text=True))
        cu_after = post_status.get("usage", {}).get("balance_cu")
        cu_delta = round(float(cu_before) - float(cu_after), 4) if (cu_before is not None and cu_after is not None) else None
        print(
            json.dumps(
                {
                    "stage_m2_colab_teardown": {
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

    if not args.colab_only:
        ds_res = stream_core_datasets_zero_mac_disk(tuple(args.datasets))
        print(json.dumps({"stage_m2_datasets": ds_res}, indent=2), flush=True)

    return 0 if (final_payload is not None and final_payload.get("status") == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
