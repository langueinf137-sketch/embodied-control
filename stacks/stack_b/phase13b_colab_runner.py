#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 13B (G1 Dual-Gate AND Interlock + RL Stand-Up + HIC-15).

Guardrail #5 compliance:
  - Calls `vram_log.stop_and_save()` BEFORE manifest hashing!
  - Generous timeout (`timeout_s=14400`) to absorb T4 High-RAM fallback cleanly.
  - Verifies frozen `safety_fsm.py` SHA-256 before running anything.
  - Zero-shreds RAM-only credentials in `finally`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

WORKSPACE = (
    Path(__file__).resolve().parent.parent.parent
    if "__file__" in globals()
    else Path(os.environ.get("EMBODIED_WORKSPACE", "/content/embodied-workspace"))
)
BIN_DIR = WORKSPACE / "bin"
STACK_B_DIR = WORKSPACE / "stacks" / "stack_b"
JEPA_DIR = WORKSPACE / "stacks" / "jepa_lewm"
for _p in (str(BIN_DIR), str(STACK_B_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_embodied_runner as cer  # noqa: E402
from phase10b_colab_runner import (  # noqa: E402
    FALLBACK_REFRESH_CONF,
    LEGACY_SCRATCH_REFRESH_CONF,
    PRE_UNASSIGN_SETTLE_S,
    RCLONE_REFRESH_CONF,
    RCLONE_SHM_CONF,
    SCRATCH_ROOT,
    ColabVRAMLoggerV10,
    RefreshableGDriveClientV10,
    _ensure_scratch_symlink,
    _sanitize_ld_library_path,
    ensure_system_egl_and_zstd,
    pull_inputs_and_dinov2_10b,
    restore_emb_mujoco_env_pack_10b,
    run_cmd_streaming_hb,
    shred_secret_file,
)
from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402

DRIVE_RUN_BASE_13B = "Embodied_AI_Cloud/runs/phase13_b"
RUN_DIR_13B = Path("/scratch/embodied/runs/phase13_b")


def _stop_vram_logger(vram_log: Any) -> None:
    if hasattr(vram_log, "stop_and_save"):
        vram_log.stop_and_save()
    elif hasattr(vram_log, "stop"):
        vram_log.stop()


def _upload_dir_13b(cli: RefreshableGDriveClientV10, run_dir: Path) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {}
    files = sorted(
        p for p in run_dir.rglob("*")
        if p.is_file() and not p.name.startswith("ready_") and p.name != "phase13b_manifest.sha256.json"
    )
    for fp in files:
        sz = fp.stat().st_size
        if sz < 32 or sz > 200 * 1024 * 1024:
            continue
        rel = fp.relative_to(run_dir).as_posix()
        sha = cer.sha256_file(fp)
        drive_rel = f"{DRIVE_RUN_BASE_13B}/{rel}"
        cer.validate_drive_target(f"gdrive:{drive_rel}")
        cli.upload_file(fp, drive_rel, time.perf_counter() + 300.0)
        manifest[rel] = {"bytes": int(sz), "sha256": sha}
    mp = run_dir / "phase13b_manifest.sha256.json"
    mp.write_text(json.dumps({"drive_base": DRIVE_RUN_BASE_13B, "files": manifest}, indent=2), encoding="utf-8")
    cli.upload_file(mp, f"{DRIVE_RUN_BASE_13B}/phase13b_manifest.sha256.json", time.perf_counter() + 120.0)
    return {"uploaded_count": len(manifest), "manifest_path": str(mp)}


def main() -> int:
    start_ts = time.perf_counter()
    verify_safety_fsm_unchanged_13b()
    job = json.loads((WORKSPACE / "phase13b_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 28.0))
    gpu_info = cer.probe_gpu_honest()
    gpu_name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_name}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (1.94 if "L4" in tier_u else 1.20))

    _ensure_scratch_symlink()
    RUN_DIR_13B.mkdir(parents=True, exist_ok=True)
    cli = RefreshableGDriveClientV10(conf_path=RCLONE_SHM_CONF)
    vram_log = ColabVRAMLoggerV10(RUN_DIR_13B / "phase13b_vram_trace.csv", RUN_DIR_13B / "phase13b_vram_summary.json", gpu_info)
    vram_log.start()

    vram_stopped = False
    succeeded = False
    upload_ok = False
    try:
        ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)
        venv_py, env_meta = restore_emb_mujoco_env_pack_10b(cli, start_ts, cu_rate, cu_budget)
        pull_inputs_and_dinov2_10b(cli)
        mjb_path = SCRATCH_ROOT / "runs" / "stack_b_phase7b" / "g1_phase7b_scene.mjb"
        s0_ckpt_dir = SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"
        py_bin = str(venv_py)
        env = _sanitize_ld_library_path(os.environ.copy())
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        env["MPLBACKEND"] = "Agg"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MUJOCO_NUM_THREADS"] = "1"

        # Restored uv-built venv has no `pip` module! Install via `uv pip` (fallback: `ensurepip` + `pip`).
        # IMPORTANT: include `torchvision==0.21.0` matching verified `torch==2.6.0+cu124` (needed by Qwen3/2.5-VL AutoVideoProcessor!).
        pip_pkgs = ["transformers>=4.51,<5.0", "accelerate>=1.0", "bitsandbytes>=0.45", "safetensors", "pillow"]
        tv_pkg = "torchvision==0.21.0"
        pip_cmd = [
            "bash", "-lc",
            f"if command -v uv >/dev/null 2>&1; then "
            f"uv pip install --python {py_bin} --quiet --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} || "
            f"uv pip install --python {py_bin} --quiet --no-deps {tv_pkg!r}; "
            f"uv pip install --python {py_bin} --quiet {' '.join(repr(p) for p in pip_pkgs)}; "
            f"else {py_bin} -m ensurepip --upgrade >/dev/null 2>&1 && "
            f"{py_bin} -m pip install -q --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} && "
            f"{py_bin} -m pip install -q {' '.join(repr(p) for p in pip_pkgs)}; fi && "
            f"{py_bin} -c 'import torch, torchvision, transformers; print(\"__VLM_DEPS_OK__\", torch.__version__, torchvision.__version__, transformers.__version__)'",
        ]
        rc_pip, out_pip, _ = run_cmd_streaming_hb(
            pip_cmd,
            timeout_s=900.0,
            label="pip_vlm_deps_13b",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip install failed: {out_pip[-600:]}")

        resume_ckpt_arg: list[str] = []
        if job.get("resume_standup_ckpt"):
            ckpt_local = RUN_DIR_13B / "phase13b_standup_rl.safetensors"
            cli.download_file(f"{DRIVE_RUN_BASE_13B}/phase13b_standup_rl.safetensors", ckpt_local, time.perf_counter() + 180.0)
            exp_sha = str(job.get("resume_standup_sha256", ""))
            got_sha = cer.sha256_file(ckpt_local)
            if exp_sha and not got_sha.startswith(exp_sha):
                raise RuntimeError(f"Resume ckpt SHA mismatch: got={got_sha}, exp={exp_sha}")
            print(f"[p13b_colab] Resumed standup ckpt sha={got_sha[:16]}... OK", flush=True)
            resume_ckpt_arg = [
                "--resume-standup-ckpt", str(ckpt_local),
                "--resume-standup-steps", str(int(job.get("resume_standup_steps", 0))),
                "--resume-standup-aborted-reason", str(job.get("resume_standup_aborted_reason", "")),
            ]

        rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase13b_eval.py"),
                "--out-dir", str(RUN_DIR_13B),
                "--mjb-path", str(mjb_path),
                "--s0-ckpt-dir", str(s0_ckpt_dir),
                "--vlm-model", str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                "--ppo-steps", str(int(job.get("ppo_steps", 1_500_000))),
                "--ppo-workers", str(int(job.get("ppo_workers", 8))),
                *resume_ckpt_arg,
            ],
            timeout_s=float(job.get("timeout_s", 14400.0)),
            label="phase13b_eval_and_rl",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_ev != 0:
            raise RuntimeError(f"phase13b_eval failed (rc={rc_ev}): {out_ev[-800:]}")

        run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase13b_make_preview.py"),
                "--report", str(RUN_DIR_13B / "phase13b_report.json"),
                "--out", str(RUN_DIR_13B / "phase13b_g1_preview.png"),
            ],
            timeout_s=120.0,
            label="phase13b_preview",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )

        meta = {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "eval_elapsed_s": round(dt_ev, 2),
            "env_meta": env_meta,
            "safety_fsm_sha256": verify_safety_fsm_unchanged_13b(),
        }
        (RUN_DIR_13B / "phase13b_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        succeeded = True
        return 0
    finally:
        if not vram_stopped:
            try:
                _stop_vram_logger(vram_log)
                vram_stopped = True
            except Exception as exc_v:
                print(f"[p13b_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            up_res = _upload_dir_13b(cli, RUN_DIR_13B)
            upload_ok = True
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p13b_colab] Final upload FAILED: {exc_u}", flush=True)
        for sec in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF):
            shred_secret_file(sec)
        time.sleep(float(PRE_UNASSIGN_SETTLE_S))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("Eval succeeded but final Google Drive upload FAILED (refusing rc=0)!")


if __name__ == "__main__":
    raise SystemExit(main())
