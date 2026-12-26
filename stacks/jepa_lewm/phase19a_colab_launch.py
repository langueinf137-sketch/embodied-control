#!/usr/bin/env python3
"""Mac Thin-Control-Plane Launcher for Phase 19A (`w1_smoke` or full `n=24` + `7-Axis n=84`)."""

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
JEPA_DIR = ROOT / "stacks" / "jepa_lewm"
for _p in (str(BIN_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase16a_colab_launch import (  # noqa: E402
    POST_STOP_SETTLE_S_16A,
    RCLONE_REFRESH_SHM_JSON,
    _get_fresh_access_token,
    build_remote_shm_write_0600_snippet,
)
from phase17a_colab_launch import (  # noqa: E402
    _shred_secret_and_parent_17a,
    _write_temp_secret_after_fetch_17a,
    validate_fallback_gpus_17a,
)
from phase18a_colab_launch import verify_drive_manifest_complete_18a  # noqa: E402

MAX_CU_BUDGET_19A: float = 15.0


def build_phase19a_tarball() -> Tuple[Path, List[str]]:
    fd, tmp_name = tempfile.mkstemp(prefix="phase19a_code_", suffix=".tar.gz")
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
            fp = ROOT / rel
            assert fp.is_file(), f"Missing source file: {fp}"
            tf.add(fp, arcname=rel)
    return tp, rels


def _refresh_loop_19a(session: str, stop_evt: threading.Event) -> None:
    import embodied_colab_ctl as ctl

    while not stop_evt.wait(60.0):
        try:
            b64 = base64.b64encode(json.dumps({"access_token": _get_fresh_access_token()}).encode("utf-8")).decode("ascii")
            ctl.run_colab_exec_python(session, build_remote_shm_write_0600_snippet(RCLONE_REFRESH_SHM_JSON, b64), timeout=45)
        except Exception as exc:
            print(f"[p19a_launch:auth] warning: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="emb-p19a-l4")
    ap.add_argument("--gpu", default="L4", choices=["H100", "A100", "L4", "T4"])
    ap.add_argument("--fallback-gpu", default="T4", type=validate_fallback_gpus_17a)
    ap.add_argument("--mode", default="w1_smoke", choices=["w1_smoke", "full"])
    ap.add_argument("--drive-base", default="Embodied_AI_Cloud/runs/phase19_a")
    ap.add_argument("--cu-budget", type=float, default=10.0)
    ap.add_argument("--n-base-reset-seeds", type=int, default=0)
    ap.add_argument("--n-demo-episodes", type=int, default=0)
    ap.add_argument("--n-jitter-per-demo", type=int, default=0)
    ap.add_argument("--base-epochs", type=int, default=0)
    ap.add_argument("--wrist-epochs", type=int, default=0)
    ap.add_argument("--live-epochs", type=int, default=0)
    ap.add_argument("--reuse-vision-drive-base", default="")
    ap.add_argument("--peg-rl-steps", type=int, default=0)
    ap.add_argument("--peg-blind-n", type=int, default=0)
    ap.add_argument("--timeout-s", type=float, default=16200.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    assert 0.0 < args.cu_budget <= MAX_CU_BUDGET_19A, f"19A CU budget cap is {MAX_CU_BUDGET_19A}"
    drive_base_clean = str(args.drive_base).strip().lstrip("/")
    import embodied_colab_ctl as ctl  # noqa: E402

    ctl.validate_drive_target(f"gdrive:{drive_base_clean}")
    if args.dry_run:
        tp, rels = build_phase19a_tarball()
        try:
            print(json.dumps({
                "dry_run": True, "phase": "19A", "mode": str(args.mode), "file_count": len(rels),
                "phase19a_files": [r for r in rels if "phase19a" in r],
                "bytes": tp.stat().st_size, "cu_budget": float(args.cu_budget),
                "drive_target": f"gdrive:{drive_base_clean}",
            }))
        finally:
            tp.unlink(missing_ok=True)
        return 0

    from colab_detached_exec import run_detached_colab_runner  # noqa: E402

    stop_evt = threading.Event()
    t_ref: Optional[threading.Thread] = None
    conf_p: Optional[Path] = None
    session_owned = False
    try:
        min_conf = f"[gdrive]\ntype = drive\nscope = drive\ntoken = {json.dumps({'access_token': _get_fresh_access_token()})}\n"
        conf_p = _write_temp_secret_after_fetch_17a(min_conf, prefix="p19a_min_rclone_", suffix=".conf")
        up_cmd = [
            sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "up", "-s", args.session,
            "--gpu", args.gpu, "--fallback-gpu", args.fallback_gpu, "--high-mem",
            "--cu-budget", str(args.cu_budget), "--rclone-conf", str(conf_p),
        ]
        if subprocess.run(up_cmd, text=True).returncode != 0:
            raise RuntimeError("embodied_colab_ctl up failed")
        session_owned = True
        _shred_secret_and_parent_17a(conf_p); conf_p = None

        tp, rels = build_phase19a_tarball()
        try:
            remote_tar = "/tmp/p19a_code.tar.gz"
            up = subprocess.run([ctl.get_colab_bin(), "upload", "-s", args.session, str(tp), remote_tar], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
            if up.returncode != 0:
                b64 = base64.b64encode(tp.read_bytes()).decode("ascii")
                ctl.run_colab_exec_python(args.session, f"import base64, pathlib; pathlib.Path({remote_tar!r}).write_bytes(base64.b64decode({b64!r}))\n", timeout=180)
            ctl.run_colab_exec_python(args.session, f"import pathlib, tarfile; rr=pathlib.Path('/content/embodied-workspace'); rr.mkdir(parents=True, exist_ok=True); tf=tarfile.open({remote_tar!r},'r:gz'); tf.extractall(rr); tf.close(); pathlib.Path({remote_tar!r}).unlink(missing_ok=True); print('SYNC_OK', {len(rels)})\n", timeout=90)
        finally:
            tp.unlink(missing_ok=True)

        is_smoke = args.mode == "w1_smoke"
        job_cfg = {
            "phase": "19A", "mode": str(args.mode), "launched_utc": datetime.now(timezone.utc).isoformat(),
            "drive_base": drive_base_clean, "cu_budget": float(args.cu_budget), "timeout_s": float(args.timeout_s),
            "n_base_reset_seeds": int(args.n_base_reset_seeds or 4000),
            "n_demo_episodes": int(args.n_demo_episodes or 240),
            "n_jitter_per_demo": int(args.n_jitter_per_demo or (8 if is_smoke else 10)),
            "base_epochs": int(args.base_epochs or 110),
            "wrist_epochs": int(args.wrist_epochs or 45),
            "live_epochs": int(args.live_epochs or 120),
            "reuse_vision_drive_base": str(args.reuse_vision_drive_base or "").strip().lstrip("/"),
            "peg_rl_steps": int(args.peg_rl_steps if args.peg_rl_steps > 0 else (0 if is_smoke else 24000)),
            "peg_blind_n": int(args.peg_blind_n or (6 if is_smoke else 24)),
        }
        jb64 = base64.b64encode(json.dumps(job_cfg, indent=2).encode("utf-8")).decode("ascii")
        ctl.run_colab_exec_python(args.session, f"import base64, pathlib; pathlib.Path('/content/embodied-workspace/phase19a_job.json').write_bytes(base64.b64decode({jb64!r}))\n", timeout=60)

        t_ref = threading.Thread(target=_refresh_loop_19a, args=(args.session, stop_evt), daemon=True)
        t_ref.start()
        rc = run_detached_colab_runner(
            args.session, "/content/embodied-workspace/stacks/jepa_lewm/phase19a_colab_runner.py",
            tag="phase19a", poll_interval_s=15.0, max_wall_s=float(args.timeout_s) + 900.0, done_log_marker="UPLOAD RESULT",
        )
        if rc != 0 and verify_drive_manifest_complete_18a(drive_base_clean, "phase19a_manifest.sha256.json"):
            rc = 0
        return int(rc)
    finally:
        stop_evt.set()
        if t_ref is not None:
            t_ref.join(timeout=5.0)
        if conf_p is not None:
            _shred_secret_and_parent_17a(conf_p)
        if session_owned:
            subprocess.run([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "stop", "-s", args.session, "--force"], check=False)
            time.sleep(float(POST_STOP_SETTLE_S_16A))
            subprocess.run([sys.executable, str(BIN_DIR / "embodied_colab_ctl.py"), "status"], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
