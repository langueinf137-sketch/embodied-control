#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 19B (Frozen 18B Ckpt + 36-View CTS, <= 1.5 CU)."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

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
)
from phase17b_colab_runner import (  # noqa: E402
    INTER_FILE_SLEEP_S_17B,
    OUTER_UPLOAD_COOLDOWN_S_17B,
    OUTER_UPLOAD_RETRY_ROUNDS_17B,
    RATE_LIMIT_BACKOFF_SCHEDULE_S_17B,
    PacedDriveUploader17B,
    restore_emb_mujoco_env_pack_17b,
)
from phase19b_eval import FROZEN_18B_CKPT_SHA256_19B, FROZEN_18B_DRIVE_REL_19B  # noqa: E402

DRIVE_RUN_BASE_19B = "Embodied_AI_Cloud/runs/phase19_b"
RUN_DIR_19B = Path("/scratch/embodied/runs/phase19_b")
PRE_UNASSIGN_DRAIN_S_19B: float = 35.0


def main() -> int:
    from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402

    start_ts = time.monotonic()
    verify_safety_fsm_unchanged_13b()
    secret_paths = (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF)
    harden_shm_secret_perms_0600(secret_paths)

    job = json.loads((WORKSPACE / "phase19b_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 2.0))
    drive_run_base = str(job.get("drive_base") or DRIVE_RUN_BASE_19B).strip().lstrip("/")
    cer.validate_drive_target(f"gdrive:{drive_run_base}")
    gpu_info = cer.probe_gpu_honest()
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_info.get('gpu_name', '')}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (13.08 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.17))

    _ensure_scratch_symlink()
    RUN_DIR_19B.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader17B(
        conf_path=RCLONE_SHM_CONF,
        backoff_schedule_s=RATE_LIMIT_BACKOFF_SCHEDULE_S_17B,
        inter_file_sleep_s=INTER_FILE_SLEEP_S_17B,
        outer_retry_rounds=OUTER_UPLOAD_RETRY_ROUNDS_17B,
        outer_retry_cooldown_s=OUTER_UPLOAD_COOLDOWN_S_17B,
    )
    vram_log = ColabVRAMLoggerV10(
        RUN_DIR_19B / "phase19b_vram_trace.csv", RUN_DIR_19B / "phase19b_vram_summary.json", gpu_info
    )
    vram_log.start()

    vram_stopped, succeeded, upload_ok, current_stage = False, False, False, "init"
    try:
        current_stage = "ensure_system_egl_and_zstd"
        nv_egl_icd = ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)

        current_stage = "restore_emb_mujoco_env_pack_19b"
        venv_py, env_meta = restore_emb_mujoco_env_pack_17b(cli, start_ts, cu_rate, cu_budget)

        current_stage = "pull_inputs_and_dinov2_19b"
        pull_inputs_and_dinov2_16b(cli)

        current_stage = "pull_frozen_18b_ckpt"
        ckpt_local = SCRATCH_ROOT / "p19b_frozen" / "phase18b_standup_rl.safetensors"
        ckpt_local.parent.mkdir(parents=True, exist_ok=True)
        download_drive_file_with_retries_16b(cli, FROZEN_18B_DRIVE_REL_19B, ckpt_local, timeout_s=300.0)
        got_sha = cer.sha256_file(ckpt_local)
        if got_sha != FROZEN_18B_CKPT_SHA256_19B:
            raise RuntimeError(f"Frozen 18B ckpt SHA mismatch: got={got_sha} exp={FROZEN_18B_CKPT_SHA256_19B}")

        py_bin = str(venv_py)
        env = _sanitize_ld_library_path(os.environ.copy())
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        env["MUJOCO_EGL_DEVICE_ID"] = "0"
        if nv_egl_icd is not None and nv_egl_icd.is_file():
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nv_egl_icd)
        env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
        env["MPLBACKEND"] = "Agg"

        current_stage = "pip_vlm_deps_19b"
        pip_vlm = ["transformers>=4.51,<5.0", "accelerate>=1.0", "bitsandbytes>=0.45", "safetensors", "pillow"]
        tv_pkg = "torchvision==0.21.0"
        pip_cmd = [
            "bash", "-lc",
            f"if command -v uv >/dev/null 2>&1; then "
            f"uv pip install --python {py_bin} --quiet --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} || "
            f"uv pip install --python {py_bin} --quiet --no-deps {tv_pkg!r}; "
            f"uv pip install --python {py_bin} --quiet {' '.join(repr(p) for p in pip_vlm)}; "
            f"else {py_bin} -m pip install -q --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} && "
            f"{py_bin} -m pip install -q {' '.join(repr(p) for p in pip_vlm)}; fi",
        ]
        rc_pip, out_pip, _ = run_cmd_streaming_hb(
            pip_cmd, timeout_s=600.0, label="pip_vlm_deps_19b", env=env,
            start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip deps failed: {out_pip[-600:]}")

        current_stage = "phase19b_eval"
        rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
            [
                py_bin, str(STACK_B_DIR / "phase19b_eval.py"),
                "--out-dir", str(RUN_DIR_19B),
                "--frozen-ckpt", str(ckpt_local),
                "--expected-sha256", FROZEN_18B_CKPT_SHA256_19B,
                "--mjb-path", str(SCRATCH_ROOT / "runs" / "stack_b_phase7b" / "g1_phase7b_scene.mjb"),
                "--s0-ckpt-dir", str(SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"),
                "--vlm-model", str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                "--n-cts-snapshots", str(int(job.get("n_cts_snapshots", 36))),
            ],
            timeout_s=float(job.get("timeout_s", 3600.0)),
            label="phase19b_eval", env=env, start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )
        if rc_ev != 0:
            raise RuntimeError(f"phase19b_eval failed (rc={rc_ev}): {out_ev[-800:]}")

        _stop_vram_logger(vram_log); vram_stopped = True
        meta = {
            "phase": "19B",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "eval_elapsed_s": round(dt_ev, 2),
            "frozen_ckpt_sha256": got_sha,
            "zero_rl_retraining": True,
            "n_cts_snapshots": int(job.get("n_cts_snapshots", 36)),
            "env_meta": env_meta,
            "safety_fsm_sha256": verify_safety_fsm_unchanged_13b(),
        }
        (RUN_DIR_19B / "phase19b_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        succeeded = True
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[p19b_colab] FATAL in {current_stage}: {exc}\n{tb}", file=sys.stderr, flush=True)
        (RUN_DIR_19B / "phase19b_failure_diag.json").write_text(
            json.dumps({"phase": "19B", "stage": current_stage, "error": str(exc), "tb": tb[-3000:]}, indent=2),
            encoding="utf-8",
        )
        raise
    finally:
        if not vram_stopped:
            try:
                _stop_vram_logger(vram_log)
            except Exception:
                pass
        try:
            mf = "phase19b_manifest.sha256.json" if succeeded else "phase19b_failure_manifest.sha256.json"
            up_res = cli.upload_directory_verified(RUN_DIR_19B, drive_base=drive_run_base, manifest_name=mf)
            upload_ok = bool(up_res.get("all_verified") and up_res.get("manifest_verified"))
            print("UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD", json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p19b_colab] Upload FAILED: {exc_u}", flush=True)
        for sec in secret_paths:
            shred_secret_file(sec)
        time.sleep(float(PRE_UNASSIGN_DRAIN_S_19B))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("19B succeeded but final Drive upload FAILED!")


if __name__ == "__main__":
    raise SystemExit(main())
