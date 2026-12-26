#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 16A on Google Colab (`--cu-budget 26.0`, `--peg-rl-steps 16000`).

Pure additive Phase 16A module (ZERO edits to Phase 0-15 files or `stacks/stack_b/safety_fsm.py`).
Hardened security & lifecycle guarantees:
  - Inline atomic `/dev/shm` `os.open(..., os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)` +
    `os.fchmod(fd, 0o600)` + `os.fsync(fd)` + `os.replace(...)` for both local and remote secrets.
  - Hardened 60 s OAuth access-token-only refresh loop (never ships `refresh_token` or `client_secret`).
  - Supports `--gpu L4 --fallback-gpu T4 --high-mem --cu-budget 26.0 --peg-rl-steps 16000` and `--dry-run`.
  - Unconditional `finally:`: stop refresh loop, zero-shred temp secrets, `stop -s ... --force`,
    post-stop `5.0 s` settle wait before reading settled CU balance via `embodied_colab_ctl.py status`.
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
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
BIN_DIR = ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

RCLONE_REFRESH_SHM_JSON = "/dev/shm/.rclone_refresh.json"
MAX_CU_BUDGET_16A = 26.0
POST_STOP_SETTLE_S_16A = 5.0
DEFAULT_PEG_RL_STEPS_16A = 16000


def _zero_shred(p: Path) -> None:
    """Unconditionally overwrite with `0x00` bytes, fsync, and unlink."""
    try:
        if p.exists():
            sz = p.stat().st_size
            if sz > 0:
                with p.open("r+b") as f:
                    f.seek(0)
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
    """Create/overwrite a secret file atomically with strict `0o600` mode via `os.open` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f"{path.name}.tmp")
    fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp_p), str(path))
    return path


def _write_temp_secret_after_fetch(payload: str, *, prefix: str, suffix: str) -> Path:
    """Allocate a secret file with `os.open(..., 0o600)` ONLY AFTER fetching the token."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="p16a_sec_"))
    os.chmod(tmp_dir, 0o700)
    target = tmp_dir / f"{prefix}secret{suffix}"
    return write_secret_file_0600(target, payload)


def _shred_secret_and_parent(p: Path) -> None:
    parent = p.parent
    _zero_shred(p)
    try:
        if parent.name.startswith("p16a_sec_") and parent.is_dir():
            parent.rmdir()
    except Exception:
        pass


def build_remote_shm_write_0600_snippet(remote_path: str, b64_payload: str) -> str:
    """Return inline atomic remote Python snippet writing `/dev/shm` secret with `os.open(..., 0o600)` + `os.replace`."""
    tmp_remote = f"{remote_path}.tmp"
    return (
        "import base64, os\n"
        f"data = base64.b64decode({b64_payload!r})\n"
        f"fd = os.open({tmp_remote!r}, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        "try:\n"
        "    os.fchmod(fd, 0o600)\n"
        "    os.write(fd, data)\n"
        "    os.fsync(fd)\n"
        "finally:\n"
        "    os.close(fd)\n"
        f"os.replace({tmp_remote!r}, {remote_path!r})\n"
    )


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
    """60 s OAuth access_token-only refresh loop writing remote `/dev/shm/.rclone_refresh.json` as 0o600."""
    import embodied_colab_ctl as ctl

    while not stop_evt.wait(60.0):
        try:
            minimal = json.dumps({"access_token": _get_fresh_access_token()})
            b64 = base64.b64encode(minimal.encode("utf-8")).decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(RCLONE_REFRESH_SHM_JSON, b64)
            res = ctl.run_colab_exec_python(session, snippet, timeout=45)
            rc = res.returncode if hasattr(res, "returncode") else 0
            if rc != 0:
                out = res.stdout if hasattr(res, "stdout") else str(res)
                print(f"[p16a_launch:auth] refresh write rc={rc}: {(out or '')[-200:]}", flush=True)
        except Exception as exc:
            print(f"[p16a_launch:auth] refresh loop warning: {exc}", flush=True)


def build_phase16a_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase16a_code_", suffix=".tar.gz")
    os.close(fd)
    tp = Path(tmp_name)
    rels = [
        "bin/colab_embodied_runner.py",
        "bin/embodied_colab_ctl.py",
        "bin/colab_detached_exec.py",
    ]
    for p in sorted((ROOT / "stacks" / "jepa_lewm").glob("*.py")):
        rels.append(f"stacks/jepa_lewm/{p.name}")
    rels.append("stacks/jepa_lewm/p10a_4task_norm_stats.json")
    with tarfile.open(tp, "w:gz") as tf:
        for rel in rels:
            tf.add(ROOT / rel, arcname=rel)
    return tp, rels


def sync_phase16a_code(session: str, remote_root: str = "/content/embodied-workspace") -> None:
    import embodied_colab_ctl as ctl

    colab = ctl.get_colab_bin()
    tp, rels = build_phase16a_tarball()
    remote_tar = "/tmp/p16a_code.tar.gz"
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
    ap.add_argument("--session", default="emb-p16a-l4")
    ap.add_argument("--gpu", default="L4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--fallback-gpu", default="T4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-per-axis", type=int, default=12)
    ap.add_argument("--peg-blind-n", type=int, default=24)
    ap.add_argument("--peg-train-demos", type=int, default=160)
    ap.add_argument("--peg-epochs", type=int, default=85)
    ap.add_argument("--peg-rl-steps", type=int, default=DEFAULT_PEG_RL_STEPS_16A)
    ap.add_argument("--mode", default="full", choices=["full", "7axis_only", "peg_only"])
    ap.add_argument("--cu-budget", type=float, default=26.0)
    ap.add_argument("--timeout-s", type=float, default=14400.0)
    ap.add_argument("--max-wall-s", type=float, default=16200.0)
    ap.add_argument("--dry-run", action="store_true", help="Validate config & tarball locally (0.00 CU)")
    ap.add_argument("--dry-run-tarball", action="store_true", help="Alias for --dry-run")
    args = ap.parse_args()

    assert args.cu_budget <= MAX_CU_BUDGET_16A, (
        f"Track 16A CU budget cap is {MAX_CU_BUDGET_16A}, got {args.cu_budget}"
    )

    if args.dry_run or args.dry_run_tarball:
        tp, rels = build_phase16a_tarball()
        try:
            has_16a = [r for r in rels if "phase16a_" in r]
            print(
                json.dumps(
                    {
                        "dry_run_ok": True,
                        "tarball_ok": True,
                        "phase": "16A",
                        "gpu": args.gpu,
                        "fallback_gpu": args.fallback_gpu,
                        "high_mem": bool(args.high_mem),
                        "cu_budget": float(args.cu_budget),
                        "peg_train_demos": int(args.peg_train_demos),
                        "peg_epochs": int(args.peg_epochs),
                        "peg_rl_steps": int(args.peg_rl_steps),
                        "peg_blind_n": int(args.peg_blind_n),
                        "mode": args.mode,
                        "file_count": len(rels),
                        "phase16a_files": has_16a,
                        "bytes": tp.stat().st_size,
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
        min_conf = (
            f"[gdrive]\ntype = drive\nscope = drive\n"
            f"token = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        )
        conf_p = _write_temp_secret_after_fetch(min_conf, prefix="p16a_min_rclone_", suffix=".conf")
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
            _shred_secret_and_parent(conf_p)
            conf_p = None

        sync_phase16a_code(args.session)
        job = {
            "phase": "16A",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "session": args.session,
            "vlm_model": args.vlm_model,
            "n_per_axis": int(args.n_per_axis),
            "peg_blind_n": int(args.peg_blind_n),
            "peg_train_demos": int(args.peg_train_demos),
            "peg_epochs": int(args.peg_epochs),
            "peg_rl_steps": int(args.peg_rl_steps),
            "mode": str(args.mode),
            "cu_budget": float(args.cu_budget),
            "timeout_s": timeout_s,
        }
        job_b64 = base64.b64encode(json.dumps(job, indent=2).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(
            args.session,
            f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase16a_job.json').write_bytes(base64.b64decode({job_b64!r}))\n",
            timeout=60,
        )

        t_ref = threading.Thread(target=_refresh_loop, args=(args.session, stop_evt), daemon=True)
        t_ref.start()

        return run_detached_colab_runner(
            args.session,
            "/content/embodied-workspace/stacks/jepa_lewm/phase16a_colab_runner.py",
            tag="p16a_runner",
            poll_interval_s=25.0,
            max_wall_s=max_wall_s,
            done_log_marker="UPLOAD RESULT",
        )
    finally:
        if conf_p is not None:
            _shred_secret_and_parent(conf_p)
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=2.0)
        subprocess.run(
            [sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"],
            check=False,
        )
        time.sleep(POST_STOP_SETTLE_S_16A)
        print(
            subprocess.check_output([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], text=True),
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
