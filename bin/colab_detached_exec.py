#!/usr/bin/env python3
"""WebSocket-immune detached Colab runner with incremental log streaming.

Launches a remote runner script via `setsid nohup python3 -u ...` inside the VM and
polls every ~25s using short-lived `colab exec` calls. Transient WebSocket drops or
`SSLEOFError` blips never abort or kill the running GPU job.
"""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path
from typing import Optional

BIN_DIR = Path(__file__).resolve().parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import embodied_colab_ctl as ctl  # noqa: E402


def _extract_stdout(res: object) -> str:
    return res.stdout if hasattr(res, "stdout") else str(res or "")


def run_detached_colab_runner(
    session: str,
    remote_runner_path: str,
    *,
    tag: str,
    poll_interval_s: float = 25.0,
    max_wall_s: float = 10800.0,
    max_consec_errors: int = 24,
    done_log_marker: Optional[str] = "UPLOAD RESULT",
) -> int:
    """Start `remote_runner_path` detached inside `session` and tail logs until exit."""
    log_path = f"/content/scratch/{tag}.log"
    pid_path = f"/content/scratch/{tag}.pid"
    rc_path = f"/content/scratch/{tag}.rc"

    launch_code = f"""
import os, pathlib, subprocess
pathlib.Path('/content/scratch').mkdir(parents=True, exist_ok=True)
for p in ({log_path!r}, {pid_path!r}, {rc_path!r}):
    pathlib.Path(p).unlink(missing_ok=True)
cmd = (
    "setsid nohup bash -c 'python3 -u {remote_runner_path} > {log_path} 2>&1; "
    "echo $? > {rc_path}' </dev/null >/dev/null 2>&1 & echo $! > {pid_path}"
)
subprocess.run(['bash', '-c', cmd], check=True)
print('DETACHED_PID=' + pathlib.Path({pid_path!r}).read_text().strip())
"""
    out = _extract_stdout(ctl.run_colab_exec_python(session, launch_code, timeout=60))
    print(f"[detached_exec:{tag}] {out.strip()}", flush=True)
    if "DETACHED_PID=" not in out:
        raise RuntimeError(f"Failed to launch detached runner {remote_runner_path}: {out}")

    start_ts = time.perf_counter()
    offset = 0
    consec_err = 0
    full_tail = ""
    saw_done_marker = False

    while True:
        elapsed = time.perf_counter() - start_ts
        if elapsed > max_wall_s:
            print(f"[detached_exec:{tag}] Exceeded max_wall_s={max_wall_s}", flush=True)
            return 124

        time.sleep(poll_interval_s)
        poll_code = f"""
import base64, json, os, pathlib
lp, pp, rp = pathlib.Path({log_path!r}), pathlib.Path({pid_path!r}), pathlib.Path({rc_path!r})
off = {offset}
chunk = b''
new_off = off
if lp.is_file():
    sz = lp.stat().st_size
    if sz > off:
        with lp.open('rb') as f:
            f.seek(off)
            chunk = f.read(min(sz - off, 128 * 1024))
            new_off = off + len(chunk)
rc_txt = rp.read_text().strip() if rp.is_file() else ''
alive = False
if pp.is_file():
    try:
        pid = int(pp.read_text().strip())
        os.kill(pid, 0)
        alive = True
    except Exception:
        alive = False
print('__DET_POLL__:' + json.dumps({{
    'new_off': new_off,
    'b64': base64.b64encode(chunk).decode('ascii'),
    'rc': rc_txt,
    'alive': alive,
}}))
"""
        try:
            res = ctl.run_colab_exec_python(session, poll_code, timeout=40, retries=1, proc_timeout_s=75.0)
            txt = _extract_stdout(res)
            line = next((ln for ln in txt.splitlines() if ln.startswith("__DET_POLL__:")), None)
            if line is None:
                raise RuntimeError(f"Missing __DET_POLL__ marker in poll response: {txt[-300:]}")
            payload = json.loads(line.split("__DET_POLL__:", 1)[1])
            consec_err = 0
            offset = int(payload["new_off"])
            b64 = payload.get("b64") or ""
            if b64:
                decoded = base64.b64decode(b64).decode("utf-8", errors="replace")
                print(decoded, end="", flush=True)
                full_tail = (full_tail + decoded)[-8192:]
                if done_log_marker and done_log_marker in decoded:
                    saw_done_marker = True
            rc_str = str(payload.get("rc") or "").strip()
            if rc_str != "":
                try:
                    rc_val = int(rc_str)
                except ValueError:
                    rc_val = 1
                print(f"\n[detached_exec:{tag}] Remote runner finished rc={rc_val} ({elapsed:.1f}s)", flush=True)
                return rc_val
            if not payload.get("alive", False) and elapsed > 20.0:
                print(f"\n[detached_exec:{tag}] Remote PID exited without rc file ({elapsed:.1f}s)", flush=True)
                return 0 if saw_done_marker else 1
        except Exception as exc:
            consec_err += 1
            print(
                f"\n[detached_exec:{tag}] Transient poll error ({consec_err}/{max_consec_errors}): {exc}",
                flush=True,
            )
            if consec_err >= 3:
                try:
                    # Check whether runner already unassigned itself cleanly after uploading.
                    rc_s, _, live = ctl.query_colab_sessions()
                    if rc_s == 0 and live is not None and session not in live:
                        if saw_done_marker or (done_log_marker and done_log_marker in full_tail):
                            print(f"[detached_exec:{tag}] Session exited cleanly after '{done_log_marker}'", flush=True)
                            return 0
                        print(f"[detached_exec:{tag}] Session disappeared before completion!", flush=True)
                        return 1
                except Exception:
                    pass
            if consec_err >= max_consec_errors:
                print(f"[detached_exec:{tag}] Exhausted poll retries", flush=True)
                return 1
