#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 18B (GPU MuJoCo-Warp 100M Adaptive HoST + P2-2 Drain Fix).

Pure-additive module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Key upgrades over Phase 17B runner:
  - Installs verified `mujoco-warp==3.11.0` + `warp-lang==1.17.0` (`--no-deps`) on top of restored
    `emb-mujoco-cu124.tar.zst` (`torch==2.6.0+cu124`, `mujoco==3.11.0`, zero JAX conflict!).
  - Fixes Phase 17 P2-2: sleeps `PRE_UNASSIGN_DRAIN_S = 35.0 s` (> 25 s `detached_exec` poll interval)
    AFTER flushing `UPLOAD RESULT` so the Mac launcher always captures clean `rc=0` before VM teardown!
  - Preserves all zero-trust security invariants (`0o600` `/dev/shm` secrets, `0x00` shred, `verify_safety_fsm`,
    `420 s` meta / `900 s` pack Drive timeouts, `PacedDriveUploader18B`, unconditional `unassign_runtime()`).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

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
    RCLONE_REFRESH_CONF,
    RCLONE_SHM_CONF,
    SCRATCH_ROOT,
    ColabVRAMLoggerV10,
    _ensure_scratch_symlink,
    _sanitize_ld_library_path,
    ensure_system_egl_and_zstd,
    run_cmd_streaming_hb,
    shred_secret_file,
)
from phase16b_colab_runner import (  # noqa: E402
    _stop_vram_logger,
    download_drive_file_with_retries_16b,
    harden_shm_secret_perms_0600,
    pull_inputs_and_dinov2_16b,
    write_shm_secret_0600,
)
from phase17b_colab_runner import (  # noqa: E402
    INTER_FILE_SLEEP_S_17B,
    OUTER_UPLOAD_COOLDOWN_S_17B,
    OUTER_UPLOAD_RETRY_ROUNDS_17B,
    PER_FILE_UPLOAD_TIMEOUT_S_17B,
    RATE_LIMIT_BACKOFF_SCHEDULE_S_17B,
    PacedDriveUploader17B,
    restore_emb_mujoco_env_pack_17b,
)

DRIVE_RUN_BASE_18B = "Embodied_AI_Cloud/runs/phase18_b"
RUN_DIR_18B = Path("/scratch/embodied/runs/phase18_b")
FAILURE_DIAG_NAME_18B = "phase18b_failure_diag.json"
FAILURE_MANIFEST_NAME_18B = "phase18b_failure_manifest.sha256.json"
PRE_UNASSIGN_DRAIN_S_18B: float = 35.0  # > 25 s detached_exec poll interval (fixes P2-2!)
MJWARP_SPEC_18B = ("mujoco-warp==3.11.0", "warp-lang==1.17.0")


class PacedDriveUploader18B(PacedDriveUploader17B):
    """Hardened pure-Python Google Drive v3 REST uploader for Phase 18B."""


def main() -> int:
    from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402

    start_ts = time.monotonic()
    verify_safety_fsm_unchanged_13b()
    secret_paths = (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF)
    harden_shm_secret_perms_0600(secret_paths)

    job = json.loads((WORKSPACE / "phase18b_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 25.0))
    drive_run_base = str(job.get("drive_base") or DRIVE_RUN_BASE_18B).strip().lstrip("/")
    cer.validate_drive_target(f"gdrive:{drive_run_base}")
    gpu_info = cer.probe_gpu_honest()
    gpu_name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_name}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (13.08 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.17))

    _ensure_scratch_symlink()
    RUN_DIR_18B.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader18B(
        conf_path=RCLONE_SHM_CONF,
        backoff_schedule_s=RATE_LIMIT_BACKOFF_SCHEDULE_S_17B,
        inter_file_sleep_s=INTER_FILE_SLEEP_S_17B,
        outer_retry_rounds=OUTER_UPLOAD_RETRY_ROUNDS_17B,
        outer_retry_cooldown_s=OUTER_UPLOAD_COOLDOWN_S_17B,
    )
    vram_log = ColabVRAMLoggerV10(
        RUN_DIR_18B / "phase18b_vram_trace.csv", RUN_DIR_18B / "phase18b_vram_summary.json", gpu_info
    )
    vram_log.start()

    vram_stopped = False
    succeeded = False
    upload_ok = False
    current_stage = "init"
    try:
        current_stage = "ensure_system_egl_and_zstd"
        nv_egl_icd = ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)

        current_stage = "restore_emb_mujoco_env_pack_18b"
        venv_py, env_meta = restore_emb_mujoco_env_pack_17b(cli, start_ts, cu_rate, cu_budget)

        current_stage = "pull_inputs_and_dinov2_18b"
        pull_inputs_and_dinov2_16b(cli)

        mjb_path = SCRATCH_ROOT / "runs" / "stack_b_phase7b" / "g1_phase7b_scene.mjb"
        s0_ckpt_dir = SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"
        py_bin = str(venv_py)
        env = _sanitize_ld_library_path(os.environ.copy())
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        env["MUJOCO_EGL_DEVICE_ID"] = "0"
        if nv_egl_icd is not None and nv_egl_icd.is_file():
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nv_egl_icd)
        env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
        env["WARP_CACHE_DIR"] = str(SCRATCH_ROOT / "warp_cache_18b")
        env["MPLBACKEND"] = "Agg"

        # Install verified mujoco-warp==3.11.0 + warp-lang==1.17.0 (--no-deps) + VLM deps cleanly
        current_stage = "pip_mjwarp_and_vlm_deps_18b"
        pip_vlm = ["transformers>=4.51,<5.0", "accelerate>=1.0", "bitsandbytes>=0.45", "safetensors", "pillow"]
        tv_pkg = "torchvision==0.21.0"
        mjw_pkgs = " ".join(repr(p) for p in MJWARP_SPEC_18B)
        pip_cmd = [
            "bash",
            "-lc",
            f"if command -v uv >/dev/null 2>&1; then "
            f"uv pip install --python {py_bin} --quiet --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} || "
            f"uv pip install --python {py_bin} --quiet --no-deps {tv_pkg!r}; "
            f"uv pip install --python {py_bin} --quiet --no-deps {mjw_pkgs}; "
            f"uv pip install --python {py_bin} --quiet {' '.join(repr(p) for p in pip_vlm)}; "
            f"else {py_bin} -m ensurepip --upgrade >/dev/null 2>&1 && "
            f"{py_bin} -m pip install -q --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} && "
            f"{py_bin} -m pip install -q --no-deps {mjw_pkgs} && "
            f"{py_bin} -m pip install -q {' '.join(repr(p) for p in pip_vlm)}; fi && "
            f"{py_bin} -c 'import torch, mujoco, mujoco_warp as mjw, warp as wp, transformers; wp.init(); "
            f"print(\"__MJWARP_DEPS_OK__\", torch.__version__, torch.version.cuda, mujoco.__version__, wp.__version__)'",
        ]
        rc_pip, out_pip, _ = run_cmd_streaming_hb(
            pip_cmd,
            timeout_s=900.0,
            label="pip_mjwarp_and_vlm_deps_18b",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip mjwarp/vlm deps failed: {out_pip[-700:]}")

        resume_arg: List[str] = []
        if job.get("resume_standup_ckpt"):
            current_stage = "resume_standup_ckpt"
            ckpt_local = RUN_DIR_18B / "phase18b_standup_rl.safetensors"
            download_drive_file_with_retries_16b(
                cli, f"{drive_run_base}/phase18b_standup_rl.safetensors", ckpt_local, timeout_s=300.0
            )
            resume_arg = [
                "--resume-standup-ckpt",
                str(ckpt_local),
                "--resume-standup-sha256",
                str(job.get("resume_standup_sha256", "")),
                "--resume-standup-steps",
                str(int(job.get("resume_standup_steps", 0))),
            ]

        current_stage = "phase18b_eval_and_mjwarp_rl"
        rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase18b_eval.py"),
                "--out-dir",
                str(RUN_DIR_18B),
                "--mjb-path",
                str(mjb_path),
                "--s0-ckpt-dir",
                str(s0_ckpt_dir),
                "--vlm-model",
                str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                "--ppo-steps",
                str(int(job.get("ppo_steps", 100_000_000))),
                "--n-worlds",
                str(int(job.get("n_worlds", 0))),
                "--rollout-steps",
                str(int(job.get("rollout_steps", 24))),
                *resume_arg,
            ],
            timeout_s=float(job.get("timeout_s", 18000.0)),
            label="phase18b_eval_and_mjwarp_rl",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_ev != 0:
            raise RuntimeError(f"phase18b_eval failed (rc={rc_ev}): {out_ev[-900:]}")

        current_stage = "phase18b_preview"
        rc_pv, out_pv, _ = run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase18b_make_preview.py"),
                "--report",
                str(RUN_DIR_18B / "phase18b_report.json"),
                "--out",
                str(RUN_DIR_18B / "phase18b_g1_preview.png"),
            ],
            timeout_s=120.0,
            label="phase18b_preview",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pv != 0:
            raise RuntimeError(f"phase18b_make_preview failed (rc={rc_pv}): {out_pv[-400:]}")

        meta = {
            "phase": "18B",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "eval_elapsed_s": round(dt_ev, 2),
            "env_meta": env_meta,
            "mjwarp_packages": list(MJWARP_SPEC_18B),
            "safety_fsm_sha256": verify_safety_fsm_unchanged_13b(),
            "uploader": "PacedDriveUploader18B",
            "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S_18B,
        }
        (RUN_DIR_18B / "phase18b_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for stale in (FAILURE_DIAG_NAME_18B, FAILURE_MANIFEST_NAME_18B):
            (RUN_DIR_18B / stale).unlink(missing_ok=True)
        succeeded = True
        return 0
    except Exception as exc:
        tb_txt = traceback.format_exc()
        print(f"[p18b_colab] FATAL ERROR in stage={current_stage}: {exc}\n{tb_txt}", file=sys.stderr, flush=True)
        try:
            diag = {
                "phase": "18B",
                "status": "FAIL",
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "failed_stage": current_stage,
                "elapsed_s": round(time.monotonic() - start_ts, 2),
                "gpu_info": gpu_info,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb_txt[-4000:],
            }
            (RUN_DIR_18B / FAILURE_DIAG_NAME_18B).write_text(json.dumps(diag, indent=2), encoding="utf-8")
        except Exception:
            pass
        raise
    finally:
        if not vram_stopped:
            try:
                _stop_vram_logger(vram_log)
                vram_stopped = True
            except Exception as exc_v:
                print(f"[p18b_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            target_manifest = "phase18b_manifest.sha256.json" if succeeded else FAILURE_MANIFEST_NAME_18B
            up_res = cli.upload_directory_verified(
                RUN_DIR_18B,
                drive_base=drive_run_base,
                manifest_name=target_manifest,
                max_rounds=OUTER_UPLOAD_RETRY_ROUNDS_17B,
                per_file_timeout_s=PER_FILE_UPLOAD_TIMEOUT_S_17B,
            )
            upload_ok = bool(up_res.get("all_verified") and up_res.get("manifest_verified"))
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
            sys.stdout.flush()
        except Exception as exc_u:
            print(f"[p18b_colab] Final verified upload FAILED: {exc_u}", flush=True)
        for sec in secret_paths:
            shred_secret_file(sec)
        # P2-2 fix: drain log > 25 s detached_exec poll window BEFORE unassign_runtime()!
        time.sleep(float(PRE_UNASSIGN_DRAIN_S_18B))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("Eval succeeded but final verified Google Drive upload FAILED (refusing rc=0)!")


__all__ = [
    "DRIVE_RUN_BASE_18B",
    "FAILURE_DIAG_NAME_18B",
    "FAILURE_MANIFEST_NAME_18B",
    "MJWARP_SPEC_18B",
    "PRE_UNASSIGN_DRAIN_S_18B",
    "PacedDriveUploader18B",
    "RUN_DIR_18B",
    "write_shm_secret_0600",
]


if __name__ == "__main__":
    raise SystemExit(main())
