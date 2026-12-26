#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 11A on Colab H100/A100/L4 (--allow-dual-tier concurrent!)."""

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
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import embodied_colab_ctl as ctl  # noqa: E402

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"


def _build_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase11a_code_", suffix=".tar.gz")
    os.close(fd)
    tp = Path(tmp_name)
    rels = [
        "bin/colab_embodied_runner.py",
        "bin/embodied_colab_ctl.py",
    ]
    for p in sorted((ROOT / "stacks" / "jepa_lewm").glob("*.py")):
        rels.append(f"stacks/jepa_lewm/{p.name}")
    rels.append("stacks/jepa_lewm/p10a_4task_norm_stats.json")
    with tarfile.open(tp, "w:gz") as tf:
        for r in rels:
            tf.add(ROOT / r, arcname=r)
    return tp, rels


def _sync_code(session: str) -> None:
    colab = ctl.get_colab_bin()
    tp, rels = _build_tarball()
    rt = "/tmp/phase11a_code.tar.gz"
    try:
        up = subprocess.run([colab, "upload", "-s", session, str(tp), rt], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        if up.returncode != 0:
            b64 = base64.b64encode(tp.read_bytes()).decode("ascii")
            ctl.run_colab_exec_python(session, f"import base64, pathlib; pathlib.Path({rt!r}).write_bytes(base64.b64decode({b64!r}))\n", timeout=120)
        res = ctl.run_colab_exec_python(session, f"import pathlib, tarfile; rr=pathlib.Path('/content/embodied-workspace'); rr.mkdir(parents=True, exist_ok=True); tf=tarfile.open({rt!r}, 'r:gz'); tf.extractall(rr); tf.close(); pathlib.Path({rt!r}).unlink(missing_ok=True); print('SYNC_OK', {len(rels)})\n", timeout=90)
        out = res.stdout if hasattr(res, "stdout") else str(res)
        assert (not hasattr(res, "returncode") or res.returncode == 0) and "SYNC_OK" in out, f"Sync failed: {out}"
    finally:
        tp.unlink(missing_ok=True)


def _get_fresh_access_token() -> str:
    rclone_bin = ctl.get_rclone_bin()
    try:
        subprocess.run([rclone_bin, "lsd", "gdrive:Embodied_AI_Cloud"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25, check=False)
    except Exception:
        pass
    tok_raw = subprocess.check_output([rclone_bin, "config", "dump"], text=True, timeout=30)
    return str(json.loads(json.loads(tok_raw)["gdrive"]["token"])["access_token"])


def _refresh_loop(session: str, stop_evt: threading.Event) -> None:
    colab = ctl.get_colab_bin()
    while not stop_evt.wait(300.0):
        try:
            tok_payload = json.dumps({"access_token": _get_fresh_access_token()}).encode("utf-8")
            fd, tn = tempfile.mkstemp(prefix="p11a_tok_", suffix=".json")
            try:
                os.write(fd, tok_payload)
                os.fsync(fd); os.close(fd); os.chmod(tn, 0o600)
                subprocess.run([colab, "upload", "-s", session, tn, RCLONE_REFRESH_SHM_JSON], timeout=45, check=False)
            finally:
                p = Path(tn)
                if p.exists():
                    sz = p.stat().st_size
                    with p.open("r+b") as f:
                        f.write(b"\x00" * sz); f.flush(); os.fsync(f.fileno())
                    p.unlink(missing_ok=True)
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="emb-p11a-a100")
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--fallback-gpu", default="L4")
    parser.add_argument("--high-mem", action="store_true", default=True)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--eps-per-iter", type=int, default=12)
    args = parser.parse_args()

    stop_evt = threading.Event()
    t_ref = None
    try:
        min_conf = f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        fd, ct = tempfile.mkstemp(prefix="p11a_rclone_", suffix=".conf")
        try:
            os.write(fd, min_conf.encode("utf-8")); os.fsync(fd); os.close(fd); os.chmod(ct, 0o600)
            up_cmd = [
                sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "up",
                "-s", args.session, "--gpu", args.gpu, "--fallback-gpu", args.fallback_gpu,
                "--allow-dual-tier", "--cu-budget", "100.0", "--rclone-conf", ct,
            ]
            if args.high_mem:
                up_cmd.append("--high-mem")
            subprocess.run(up_cmd, check=True)
        finally:
            p = Path(ct)
            if p.exists():
                sz = p.stat().st_size
                with p.open("r+b") as f:
                    f.write(b"\x00" * sz); f.flush(); os.fsync(f.fileno())
                p.unlink(missing_ok=True)

        _sync_code(args.session)
        job = {"phase": "11A", "session": args.session, "cu_budget": 100.0, "iters": args.iters, "eps_per_iter": args.eps_per_iter, "started_utc": datetime.now(timezone.utc).isoformat()}
        jb = base64.b64encode(json.dumps(job).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(args.session, f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase11a_job.json').write_bytes(base64.b64decode({jb!r}))\n", timeout=60)

        t_ref = threading.Thread(target=_refresh_loop, args=(args.session, stop_evt), daemon=True)
        t_ref.start()
        from colab_detached_exec import run_detached_colab_runner  # noqa: E402
        return run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/jepa_lewm/phase11a_colab_runner.py",
            tag="p11a_runner",
            poll_interval_s=25.0,
            max_wall_s=10800.0,
            done_log_marker="UPLOAD:",
        )
    finally:
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=2.0)
        subprocess.run([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
        print(subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
