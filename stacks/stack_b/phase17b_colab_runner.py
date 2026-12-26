#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 17B (10.0M Dual-Expert HoST RL + Supine Tri-Gate + Paced Uploader).

Pure-additive module (ZERO edits to Phase 0-16 files or frozen `stacks/stack_b/safety_fsm.py`).
Inherits all verified Phase 16B cloud infrastructure safeguards:
  - `PacedDriveUploader17B` (subclassing `PacedDriveUploader16B`): `>= 65 s` per-attempt HTTP 403/429 backoff
    `(65.0, 90.0, 120.0, 150.0)`, `>= 2.0 s` inter-file pacing, post-upload remote byte-size verification,
    `validate_drive_target` on every transfer, and `3`-round outer retry (`8/8` artifacts).
  - `420 s` zstd env-pack extraction timeout + `600 s` 3-try stream-reset download + Drive-first `dinov2-small`.
  - Inline atomic `/dev/shm` `0o600`, `verify_safety_fsm_unchanged_13b()`, `vram_log.stop_and_save()` BEFORE
    manifest hashing, `phase17b_failure_diag.json` independent failure diagnostics, strict `upload_ok` exit-code
    gate, and unconditional `0x00` shred + `unassign_runtime()` in `finally:`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    ENV_DIR,
    ENV_PACK_DRIVE_REL,
    ENV_PACK_META_REL,
    EXPECTED_ENV_PACK_SHA256_PREFIX,
    FALLBACK_REFRESH_CONF,
    LEGACY_SCRATCH_REFRESH_CONF,
    PRE_UNASSIGN_SETTLE_S,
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
    ASSET_DOWNLOAD_RETRIES_16B,
    ENV_PACK_DOWNLOAD_TIMEOUT_S_16B,
    ENV_PACK_EXTRACT_TIMEOUT_S_16B,
    INTER_FILE_SLEEP_S_16B,
    OUTER_UPLOAD_COOLDOWN_S_16B,
    OUTER_UPLOAD_RETRY_ROUNDS_16B,
    PER_FILE_UPLOAD_TIMEOUT_S_16B,
    RATE_LIMIT_BACKOFF_SCHEDULE_S_16B,
    PacedDriveUploader16B,
    _stop_vram_logger,
    download_drive_file_with_retries_16b,
    harden_shm_secret_perms_0600,
    pull_inputs_and_dinov2_16b,
    restore_emb_mujoco_env_pack_16b,
    write_shm_secret_0600,
)

DRIVE_RUN_BASE_17B = "Embodied_AI_Cloud/runs/phase17_b"
RUN_DIR_17B = Path("/scratch/embodied/runs/phase17_b")
ENV_PACK_META_DOWNLOAD_TIMEOUT_S_17B: float = 420.0  # > full 65+90+120s 403 backoff window
ENV_PACK_DOWNLOAD_TIMEOUT_S_17B: float = 900.0
ENV_PACK_EXTRACT_TIMEOUT_S_17B: float = ENV_PACK_EXTRACT_TIMEOUT_S_16B  # 420.0 s
ASSET_DOWNLOAD_RETRIES_17B: int = ASSET_DOWNLOAD_RETRIES_16B  # 3
FAILURE_DIAG_NAME_17B = "phase17b_failure_diag.json"
FAILURE_MANIFEST_NAME_17B = "phase17b_failure_manifest.sha256.json"

RATE_LIMIT_BACKOFF_SCHEDULE_S_17B: Tuple[float, ...] = RATE_LIMIT_BACKOFF_SCHEDULE_S_16B  # (65, 90, 120, 150)
INTER_FILE_SLEEP_S_17B: float = INTER_FILE_SLEEP_S_16B  # 2.0 s
OUTER_UPLOAD_RETRY_ROUNDS_17B: int = OUTER_UPLOAD_RETRY_ROUNDS_16B  # 3
OUTER_UPLOAD_COOLDOWN_S_17B: float = OUTER_UPLOAD_COOLDOWN_S_16B  # 65.0 s
PER_FILE_UPLOAD_TIMEOUT_S_17B: float = PER_FILE_UPLOAD_TIMEOUT_S_16B  # 600.0 s


class PacedDriveUploader17B(PacedDriveUploader16B):
    """Hardened pure-Python Google Drive v3 REST uploader for Phase 17B (`>= 65 s` backoff, 3 outer rounds)."""


def restore_emb_mujoco_env_pack_17b(
    cli: PacedDriveUploader17B,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Tuple[Path, Dict[str, Any]]:
    """Phase 17B env-pack restore with non-truncating 420 s metadata & 900 s archive Drive timeouts."""
    venv_py = ENV_DIR / "bin" / "python"
    t0 = time.perf_counter()
    pack_local = SCRATCH_ROOT / "emb-mujoco-cu124.tar.zst"
    meta_local = SCRATCH_ROOT / "emb-mujoco-cu124.meta.json"

    download_drive_file_with_retries_16b(
        cli, ENV_PACK_META_REL, meta_local, timeout_s=ENV_PACK_META_DOWNLOAD_TIMEOUT_S_17B
    )
    pack_meta = json.loads(meta_local.read_text(encoding="utf-8"))
    exp_sha = str(pack_meta.get("sha256") or "")
    print(
        f"[p17b_colab:env] Downloading emb-mujoco-cu124.tar.zst (expected sha={exp_sha[:12]}..., "
        f"prefix_ok={exp_sha.startswith(EXPECTED_ENV_PACK_SHA256_PREFIX)})...",
        flush=True,
    )
    download_drive_file_with_retries_16b(
        cli, ENV_PACK_DRIVE_REL, pack_local, timeout_s=ENV_PACK_DOWNLOAD_TIMEOUT_S_17B
    )
    got_sha = cer.sha256_file(pack_local)
    if exp_sha and got_sha != exp_sha:
        pack_local.unlink(missing_ok=True)
        raise ValueError(f"Env pack SHA-256 mismatch: got {got_sha}, expected {exp_sha}")

    if ENV_DIR.exists():
        shutil.rmtree(ENV_DIR)
    ENV_DIR.parent.mkdir(parents=True, exist_ok=True)
    rc_x, out_x, _ = run_cmd_streaming_hb(
        ["tar", "-I", "zstd -T0", "-xf", str(pack_local), "-C", str(ENV_DIR.parent)],
        timeout_s=ENV_PACK_EXTRACT_TIMEOUT_S_17B,
        label="extract_env_pack_17b",
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    pack_local.unlink(missing_ok=True)
    if rc_x != 0 or not venv_py.is_file():
        raise RuntimeError(f"Failed to extract emb-mujoco-cu124.tar.zst (rc={rc_x}): {out_x[-400:]}")

    verify_code = (
        "import json, torch, mujoco, zmq, safetensors, scipy, matplotlib, PIL\n"
        "assert torch.cuda.is_available(), 'CUDA unavailable in restored venv'\n"
        "print('__VENV10B_OK__:' + json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
        "'mujoco': mujoco.__version__, 'gpu': torch.cuda.get_device_name(0)}), flush=True)\n"
    )
    v_env = os.environ.copy()
    v_env["MUJOCO_GL"] = "egl"
    v_env["PYOPENGL_PLATFORM"] = "egl"
    v_env["MPLBACKEND"] = "Agg"
    rc_v, out_v, _ = run_cmd_streaming_hb(
        [str(venv_py), "-c", verify_code],
        timeout_s=90.0,
        label="verify_restored_venv_17b",
        env=v_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    sanitized_ld = False
    if rc_v != 0:
        v_env = _sanitize_ld_library_path(v_env)
        rc_v, out_v, _ = run_cmd_streaming_hb(
            [str(venv_py), "-c", verify_code],
            timeout_s=90.0,
            label="verify_restored_venv_clean_ld_17b",
            env=v_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        sanitized_ld = True
    if rc_v != 0:
        raise RuntimeError(f"Restored venv verification failed (rc={rc_v}): {out_v[-500:]}")
    ok_lines = [ln for ln in out_v.splitlines() if ln.startswith("__VENV10B_OK__:")]
    ver_info = json.loads(ok_lines[-1].split(":", 1)[1])
    ver_info["sanitized_ld_library_path"] = sanitized_ld
    return venv_py, {
        "mode": "restored_from_gdrive_env_pack_17b",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_meta.get("bytes"),
        "sha256": got_sha,
        "sha256_prefix_04612107_ok": got_sha.startswith(EXPECTED_ENV_PACK_SHA256_PREFIX),
        "versions": ver_info,
        "restore_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402

    start_ts = time.monotonic()
    verify_safety_fsm_unchanged_13b()
    secret_paths = (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF)
    harden_shm_secret_perms_0600(secret_paths)

    job = json.loads((WORKSPACE / "phase17b_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 28.0))
    drive_run_base = str(job.get("drive_base") or DRIVE_RUN_BASE_17B).strip().lstrip("/")
    cer.validate_drive_target(f"gdrive:{drive_run_base}")
    gpu_info = cer.probe_gpu_honest()
    gpu_name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_name}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.20))

    _ensure_scratch_symlink()
    RUN_DIR_17B.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader17B(
        conf_path=RCLONE_SHM_CONF,
        backoff_schedule_s=RATE_LIMIT_BACKOFF_SCHEDULE_S_17B,
        inter_file_sleep_s=INTER_FILE_SLEEP_S_17B,
        outer_retry_rounds=OUTER_UPLOAD_RETRY_ROUNDS_17B,
        outer_retry_cooldown_s=OUTER_UPLOAD_COOLDOWN_S_17B,
    )
    vram_log = ColabVRAMLoggerV10(
        RUN_DIR_17B / "phase17b_vram_trace.csv", RUN_DIR_17B / "phase17b_vram_summary.json", gpu_info
    )
    vram_log.start()

    vram_stopped = False
    succeeded = False
    upload_ok = False
    current_stage = "init"
    try:
        current_stage = "ensure_system_egl_and_zstd"
        nv_egl_icd = ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)

        current_stage = "restore_emb_mujoco_env_pack_17b"
        venv_py, env_meta = restore_emb_mujoco_env_pack_17b(cli, start_ts, cu_rate, cu_budget)

        current_stage = "pull_inputs_and_dinov2_17b"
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
        env["MPLBACKEND"] = "Agg"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MUJOCO_NUM_THREADS"] = "1"

        current_stage = "pip_vlm_deps_17b"
        pip_pkgs = ["transformers>=4.51,<5.0", "accelerate>=1.0", "bitsandbytes>=0.45", "safetensors", "pillow"]
        tv_pkg = "torchvision==0.21.0"
        pip_cmd = [
            "bash",
            "-lc",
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
            label="pip_vlm_deps_17b",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip install failed: {out_pip[-600:]}")

        resume_ckpt_arg: List[str] = []
        if job.get("resume_standup_ckpt"):
            current_stage = "resume_standup_ckpt"
            ckpt_local = RUN_DIR_17B / "phase17b_standup_rl.safetensors"
            download_drive_file_with_retries_16b(
                cli, f"{drive_run_base}/phase17b_standup_rl.safetensors", ckpt_local, timeout_s=300.0
            )
            exp_sha = str(job.get("resume_standup_sha256", ""))
            got_sha = cer.sha256_file(ckpt_local)
            if exp_sha and not got_sha.startswith(exp_sha):
                raise RuntimeError(f"Resume ckpt SHA mismatch: got={got_sha}, exp={exp_sha}")
            resume_ckpt_arg = [
                "--resume-standup-ckpt",
                str(ckpt_local),
                "--resume-standup-sha256",
                exp_sha,
                "--resume-standup-steps",
                str(int(job.get("resume_standup_steps", 0))),
                "--resume-standup-aborted-reason",
                str(job.get("resume_standup_aborted_reason", "")),
            ]

        current_stage = "phase17b_eval_and_rl"
        rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase17b_eval.py"),
                "--out-dir",
                str(RUN_DIR_17B),
                "--mjb-path",
                str(mjb_path),
                "--s0-ckpt-dir",
                str(s0_ckpt_dir),
                "--vlm-model",
                str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                "--ppo-steps",
                str(int(job.get("ppo_steps", 10_000_000))),
                "--ppo-workers",
                str(int(job.get("ppo_workers", 12))),
                *resume_ckpt_arg,
            ],
            timeout_s=float(job.get("timeout_s", 25200.0)),
            label="phase17b_eval_and_rl",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_ev != 0:
            raise RuntimeError(f"phase17b_eval failed (rc={rc_ev}): {out_ev[-800:]}")

        current_stage = "phase17b_preview"
        rc_pv, out_pv, _ = run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase17b_make_preview.py"),
                "--report",
                str(RUN_DIR_17B / "phase17b_report.json"),
                "--out",
                str(RUN_DIR_17B / "phase17b_g1_preview.png"),
            ],
            timeout_s=120.0,
            label="phase17b_preview",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pv != 0:
            raise RuntimeError(f"phase17b_make_preview failed (rc={rc_pv}): {out_pv[-400:]}")

        meta = {
            "phase": "17B",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "eval_elapsed_s": round(dt_ev, 2),
            "env_meta": env_meta,
            "safety_fsm_sha256": verify_safety_fsm_unchanged_13b(),
            "uploader": "PacedDriveUploader17B",
            "backoff_schedule_s": list(RATE_LIMIT_BACKOFF_SCHEDULE_S_17B),
            "inter_file_sleep_s": INTER_FILE_SLEEP_S_17B,
        }
        (RUN_DIR_17B / "phase17b_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for stale_fail in (FAILURE_DIAG_NAME_17B, FAILURE_MANIFEST_NAME_17B):
            (RUN_DIR_17B / stale_fail).unlink(missing_ok=True)
        succeeded = True
        return 0
    except Exception as exc:
        tb_txt = traceback.format_exc()
        print(f"[p17b_colab] FATAL ERROR in stage={current_stage}: {exc}\n{tb_txt}", file=sys.stderr, flush=True)
        try:
            diag = {
                "phase": "17B",
                "status": "FAIL",
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "failed_stage": current_stage,
                "elapsed_s": round(time.monotonic() - start_ts, 2),
                "gpu_info": gpu_info,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb_txt[-4000:],
            }
            (RUN_DIR_17B / FAILURE_DIAG_NAME_17B).write_text(json.dumps(diag, indent=2), encoding="utf-8")
        except Exception:
            pass
        raise
    finally:
        if not vram_stopped:
            try:
                _stop_vram_logger(vram_log)
                vram_stopped = True
            except Exception as exc_v:
                print(f"[p17b_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            target_manifest = "phase17b_manifest.sha256.json" if succeeded else FAILURE_MANIFEST_NAME_17B
            up_res = cli.upload_directory_verified(
                RUN_DIR_17B,
                drive_base=drive_run_base,
                manifest_name=target_manifest,
                max_rounds=OUTER_UPLOAD_RETRY_ROUNDS_17B,
                per_file_timeout_s=PER_FILE_UPLOAD_TIMEOUT_S_17B,
            )
            upload_ok = bool(up_res.get("all_verified") and up_res.get("manifest_verified"))
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p17b_colab] Final verified upload FAILED: {exc_u}", flush=True)
        for sec in secret_paths:
            shred_secret_file(sec)
        time.sleep(float(PRE_UNASSIGN_SETTLE_S))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("Eval succeeded but final verified Google Drive upload FAILED (refusing rc=0)!")


__all__ = [
    "ASSET_DOWNLOAD_RETRIES_17B",
    "DRIVE_RUN_BASE_17B",
    "ENV_PACK_DOWNLOAD_TIMEOUT_S_17B",
    "ENV_PACK_EXTRACT_TIMEOUT_S_17B",
    "FAILURE_DIAG_NAME_17B",
    "FAILURE_MANIFEST_NAME_17B",
    "INTER_FILE_SLEEP_S_17B",
    "OUTER_UPLOAD_COOLDOWN_S_17B",
    "OUTER_UPLOAD_RETRY_ROUNDS_17B",
    "PER_FILE_UPLOAD_TIMEOUT_S_17B",
    "PacedDriveUploader17B",
    "RATE_LIMIT_BACKOFF_SCHEDULE_S_17B",
    "RUN_DIR_17B",
    "write_shm_secret_0600",
]


if __name__ == "__main__":
    raise SystemExit(main())
