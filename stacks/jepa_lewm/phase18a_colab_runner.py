#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 18A (SpatialSoftmax IBVS + Recoverable Spiral + P2-2 Drain Fix).

Pure additive Phase 18A module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE = (
    Path(__file__).resolve().parent.parent.parent
    if "__file__" in globals()
    else Path(os.environ.get("EMBODIED_WORKSPACE", "/content/embodied-workspace"))
)
BIN_DIR = WORKSPACE / "bin"
JEPA_DIR = WORKSPACE / "stacks" / "jepa_lewm"
for _p in (str(BIN_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_embodied_runner as cer  # noqa: E402
from phase10a_colab_runner import (  # noqa: E402
    FALLBACK_REFRESH_CONF,
    RCLONE_REFRESH_CONF,
    RCLONE_SHM_CONF,
    SCRATCH_ROOT,
    ColabVRAMLogger,
    _ensure_scratch_symlink,
    _sanitize_ld_library_path,
    run_cmd_streaming_hb,
    setup_system_vulkan_and_egl,
    shred_secret_file,
)
from phase16a_colab_runner import (  # noqa: E402
    BASE_P10A_DRIVE_REL,
    EXPECTED_P10A_SHA_PREFIX,
    _harden_existing_shm_secret_modes,
    _stop_vram_logger,
    write_shm_secret_0600,
)
from phase17a_colab_runner import (  # noqa: E402
    PacedDriveUploader17A,
    download_drive_file_with_retries_17a,
    restore_ms3_env_pack_17a,
)

DRIVE_RUN_BASE_18A = "Embodied_AI_Cloud/runs/phase18_a"
OUT_DIR_18A = Path("/scratch/embodied/runs/phase18_a")
FAILURE_DIAG_NAME_18A = "phase18a_failure_diag.json"
FAILURE_MANIFEST_NAME_18A = "phase18a_failure_manifest.sha256.json"
PRE_UNASSIGN_DRAIN_S_18A: float = 35.0  # > 25 s detached_exec poll window (P2-2 fix!)


class PacedDriveUploader18A(PacedDriveUploader17A):
    """Hardened pure-Python Drive v3 REST uploader for Phase 18A."""


def main() -> int:
    start_ts = time.monotonic()
    secret_paths = (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF)
    _harden_existing_shm_secret_modes()

    job = json.loads((WORKSPACE / "phase18a_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 22.0))
    drive_run_base = str(job.get("drive_base") or DRIVE_RUN_BASE_18A).strip().lstrip("/")
    cer.validate_drive_target(f"gdrive:{drive_run_base}")
    gpu_info = cer.probe_gpu_honest()
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_info.get('gpu_name', '')}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (13.08 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.17))

    _ensure_scratch_symlink()
    OUT_DIR_18A.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader18A(conf_path=RCLONE_SHM_CONF)
    vram_log = ColabVRAMLogger(OUT_DIR_18A / "phase18a_vram.json", gpu_info)
    vram_log.start()

    vram_stopped = False
    succeeded = False
    upload_ok = False
    current_stage = "init"
    try:
        current_stage = "setup_system_vulkan_and_egl"
        setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)

        current_stage = "restore_ms3_env_pack_18a"
        venv_py, env_meta = restore_ms3_env_pack_17a(cli, start_ts, cu_rate, cu_budget)

        current_stage = "pull_dinov2_and_p10a_base"
        dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
        dino_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "model.safetensors"):
            download_drive_file_with_retries_17a(
                cli, f"Embodied_AI_Cloud/weights/dinov2-small/{fn}", dino_dir / fn, timeout_s=300.0
            )
        base_ckpt = SCRATCH_ROOT / "p12a_base" / "flow_p10a_spatial_3dbg_ortho_v10.safetensors"
        base_ckpt.parent.mkdir(parents=True, exist_ok=True)
        download_drive_file_with_retries_17a(cli, BASE_P10A_DRIVE_REL, base_ckpt, timeout_s=360.0)
        base_sha = cer.sha256_file(base_ckpt)
        if not base_sha.startswith(EXPECTED_P10A_SHA_PREFIX):
            raise RuntimeError(f"Frozen Phase 10A base SHA mismatch: {base_sha}")

        py_bin = str(venv_py)
        env = _sanitize_ld_library_path(os.environ.copy())
        env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
        env["MPLBACKEND"] = "Agg"

        current_stage = "pip_vlm_deps_18a"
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
            label="pip_vlm_deps_18a",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip install failed: {out_pip[-600:]}")

        run_mode = str(job.get("mode", "full")).strip() or "full"
        if run_mode == "seven_axis_merge":
            current_stage = "restore_verified_peg_artifacts_18a"
            from phase18a_seven_axis_merge import restore_and_verify_existing_peg_artifacts_18a  # noqa: E402

            restore_and_verify_existing_peg_artifacts_18a(cli, drive_run_base, OUT_DIR_18A)

        current_stage = "phase18a_eval_pipeline"
        rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
            [
                py_bin,
                str(JEPA_DIR / "phase18a_eval_pipeline.py"),
                "--out-dir",
                str(OUT_DIR_18A),
                "--vlm-model",
                str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                "--n-per-axis",
                str(int(job.get("n_per_axis", 12))),
                "--peg-blind-n",
                str(int(job.get("peg_blind_n", 24))),
                "--peg-train-demos",
                str(int(job.get("peg_train_demos", 240))),
                "--peg-ibvs-epochs",
                str(int(job.get("peg_ibvs_epochs", 45))),
                "--peg-anchor-epochs",
                str(int(job.get("peg_anchor_epochs", 40))),
                "--peg-rl-steps",
                str(int(job.get("peg_rl_steps", 32000))),
                "--mode",
                run_mode,
            ],
            timeout_s=float(job.get("timeout_s", 18000.0)),
            label="phase18a_eval_pipeline",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_ev != 0:
            raise RuntimeError(f"phase18a_eval_pipeline failed (rc={rc_ev}): {out_ev[-800:]}")

        _stop_vram_logger(vram_log)
        vram_stopped = True

        if run_mode not in ("w16_diag", "w17_diag") and run_mode != "gt_probe":
            current_stage = "phase18a_preview"
            rc_pv, out_pv, _ = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase18a_make_preview.py"),
                    "--report",
                    str(OUT_DIR_18A / "phase18a_report.json"),
                    "--vram",
                    str(OUT_DIR_18A / "phase18a_vram.json"),
                    "--out",
                    str(OUT_DIR_18A / "phase18a_3layer_preview.png"),
                ],
                timeout_s=120.0,
                label="phase18a_preview",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_pv != 0:
                raise RuntimeError(f"phase18a_make_preview failed (rc={rc_pv}): {out_pv[-400:]}")

        meta = {
            "phase": "18A",
            "mode": run_mode,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "elapsed_s": round(dt_ev, 2),
            "base_sha256": base_sha,
            "env_meta": env_meta,
            "peg_rl_steps": int(job.get("peg_rl_steps", 32000)),
            "uploader": "PacedDriveUploader18A",
            "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S_18A,
        }
        (OUT_DIR_18A / "phase18a_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for stale in (FAILURE_DIAG_NAME_18A, FAILURE_MANIFEST_NAME_18A):
            (OUT_DIR_18A / stale).unlink(missing_ok=True)
        succeeded = True
        return 0
    except Exception as exc:
        tb_txt = traceback.format_exc()
        print(f"[p18a_colab] FATAL ERROR in stage={current_stage}: {exc}\n{tb_txt}", file=sys.stderr, flush=True)
        try:
            diag = {
                "phase": "18A",
                "status": "FAIL",
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "failed_stage": current_stage,
                "elapsed_s": round(time.monotonic() - start_ts, 2),
                "gpu_info": gpu_info,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb_txt[-4000:],
            }
            (OUT_DIR_18A / FAILURE_DIAG_NAME_18A).write_text(json.dumps(diag, indent=2), encoding="utf-8")
        except Exception:
            pass
        raise
    finally:
        if not vram_stopped:
            try:
                _stop_vram_logger(vram_log)
                vram_stopped = True
            except Exception as exc_v:
                print(f"[p18a_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            target_manifest = "phase18a_manifest.sha256.json" if succeeded else FAILURE_MANIFEST_NAME_18A
            up_res = cli.upload_directory_verified_17a(
                OUT_DIR_18A, drive_base=drive_run_base, manifest_name=target_manifest
            )
            upload_ok = bool(up_res.get("all_verified") and up_res.get("manifest_verified"))
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
            sys.stdout.flush()
        except Exception as exc_u:
            print(f"[p18a_colab] Final verified upload FAILED: {exc_u}", flush=True)
        for sec in secret_paths:
            shred_secret_file(sec)
        time.sleep(float(PRE_UNASSIGN_DRAIN_S_18A))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("Eval succeeded but final verified Google Drive upload FAILED (refusing rc=0)!")


__all__ = [
    "DRIVE_RUN_BASE_18A",
    "FAILURE_DIAG_NAME_18A",
    "FAILURE_MANIFEST_NAME_18A",
    "OUT_DIR_18A",
    "PRE_UNASSIGN_DRAIN_S_18A",
    "PacedDriveUploader18A",
    "write_shm_secret_0600",
]


if __name__ == "__main__":
    raise SystemExit(main())
