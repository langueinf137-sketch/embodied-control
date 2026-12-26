#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 13A (3-Layer VLM+CALI+FSM + Tier-1 + PegInsertionSide-v1).

Guardrail #5 compliance:
  - Calls `vram_log.stop_and_save()` BEFORE manifest hashing!
  - Generous timeout (`timeout_s=14400`) to absorb T4 High-RAM fallback cleanly.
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
JEPA_DIR = WORKSPACE / "stacks" / "jepa_lewm"
for _p in (str(BIN_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_embodied_runner as cer  # noqa: E402
from phase10a_colab_runner import (  # noqa: E402
    FALLBACK_REFRESH_CONF,
    PRE_UNASSIGN_SETTLE_S,
    RCLONE_REFRESH_CONF,
    RCLONE_SHM_CONF,
    SCRATCH_ROOT,
    ColabVRAMLogger,
    Phase10AGDriveClient,
    _ensure_scratch_symlink,
    _sanitize_ld_library_path,
    restore_ms3_env_pack,
    run_cmd_streaming_hb,
    shred_secret_file,
    setup_system_vulkan_and_egl,
)

DRIVE_RUN_BASE_13A = "Embodied_AI_Cloud/runs/phase13_a"
BASE_P10A_DRIVE_REL = (
    "Embodied_AI_Cloud/runs/jepa_v10_4task/spatial_flow_models/flow_p10a_spatial_3dbg_ortho_v10.safetensors"
)
EXPECTED_P10A_SHA_PREFIX = "fdd49b36"
OUT_DIR_13A = Path("/scratch/embodied/runs/phase13_a")


def _stop_vram_logger(vram_log: Any) -> None:
    if hasattr(vram_log, "stop_and_save"):
        vram_log.stop_and_save()
    elif hasattr(vram_log, "stop"):
        vram_log.stop()


def _upload_13a(cli: Phase10AGDriveClient, run_dir: Path) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {}
    for fp in sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "phase13a_manifest.sha256.json"):
        if fp.stat().st_size > 200 * 1024 * 1024:
            continue
        rel = fp.relative_to(run_dir).as_posix()
        sha = cer.sha256_file(fp)
        drive_rel = f"{DRIVE_RUN_BASE_13A}/{rel}"
        cer.validate_drive_target(f"gdrive:{drive_rel}")
        cli.upload_file_verified(fp, drive_rel, time.perf_counter() + 300.0)
        manifest[rel] = {"bytes": int(fp.stat().st_size), "sha256": sha}
    mp = run_dir / "phase13a_manifest.sha256.json"
    mp.write_text(json.dumps({"drive_base": DRIVE_RUN_BASE_13A, "files": manifest}, indent=2), encoding="utf-8")
    cli.upload_file_verified(mp, f"{DRIVE_RUN_BASE_13A}/phase13a_manifest.sha256.json", time.perf_counter() + 120.0)
    return {"uploaded_count": len(manifest), "drive_base": DRIVE_RUN_BASE_13A}


def main() -> int:
    start_ts = time.perf_counter()
    job = json.loads((WORKSPACE / "phase13a_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 28.0))
    gpu_info = cer.probe_gpu_honest()
    gpu_name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_name}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (1.94 if "L4" in tier_u else 1.20))

    _ensure_scratch_symlink()
    OUT_DIR_13A.mkdir(parents=True, exist_ok=True)
    cli = Phase10AGDriveClient(conf_path=RCLONE_SHM_CONF)
    vram_log = ColabVRAMLogger(OUT_DIR_13A / "phase13a_vram.json", gpu_info)
    vram_log.start()
    succeeded = False
    upload_ok = False

    try:
        setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)
        venv_py, env_meta = restore_ms3_env_pack(cli, start_ts, cu_rate, cu_budget)
        py_bin = str(venv_py)

        # Pull frozen DINOv2 + Phase 10A CALI-JEPA base
        dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
        dino_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "model.safetensors"):
            cli.download_file(f"Embodied_AI_Cloud/weights/dinov2-small/{fn}", dino_dir / fn, time.perf_counter() + 180.0)
        base_ckpt = SCRATCH_ROOT / "p12a_base" / "flow_p10a_spatial_3dbg_ortho_v10.safetensors"
        base_ckpt.parent.mkdir(parents=True, exist_ok=True)
        cli.download_file(BASE_P10A_DRIVE_REL, base_ckpt, time.perf_counter() + 240.0)
        base_sha = cer.sha256_file(base_ckpt)
        if not base_sha.startswith(EXPECTED_P10A_SHA_PREFIX):
            raise RuntimeError(f"Frozen Phase 10A base SHA mismatch: {base_sha}")

        env = _sanitize_ld_library_path(os.environ.copy())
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
            label="pip_vlm_deps_13a",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip install failed: {out_pip[-600:]}")

        mode = str(job.get("mode", "full"))
        if mode == "full":
            # Two process-isolated stages to eliminate SAPIEN Vulkan double-init SIGSEGV (rc=-11)!
            rc_s1, out_s1, dt_s1 = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase13a_eval_pipeline.py"),
                    "--out-dir", str(OUT_DIR_13A),
                    "--vlm-model", str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                    "--n-per-axis", str(int(job.get("n_per_axis", 12))),
                    "--mode", "7axis",
                ],
                timeout_s=float(job.get("timeout_s", 14400.0)),
                label="phase13a_stage1_7axis",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_s1 != 0:
                raise RuntimeError(f"phase13a Stage 1 (7axis) failed (rc={rc_s1}): {out_s1[-800:]}")
            rc_s2, out_s2, dt_s2 = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase13a_eval_pipeline.py"),
                    "--out-dir", str(OUT_DIR_13A),
                    "--peg-blind-n", str(int(job.get("peg_blind_n", 24))),
                    "--mode", "peg_only",
                    "--merge-from", str(OUT_DIR_13A / "phase13a_7axis_partial.json"),
                ],
                timeout_s=3600.0,
                label="phase13a_stage2_peg",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            dt_ev = dt_s1 + dt_s2
            if rc_s2 != 0:
                print(f"[p13a_colab] Stage 2 (peg_only) exited rc={rc_s2}; recording honest status in report.", flush=True)
                partial_p = OUT_DIR_13A / "phase13a_7axis_partial.json"
                if partial_p.is_file():
                    merged = json.loads(partial_p.read_text(encoding="utf-8"))
                    merged["peg_insertion_paired"] = {"task": "PegInsertionSide-v1", "status": f"PEG_SUBPROCESS_RC_{rc_s2}"}
                    (OUT_DIR_13A / "phase13a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
                else:
                    raise RuntimeError(f"phase13a Stage 2 failed (rc={rc_s2}) and Stage 1 partial missing: {out_s2[-800:]}")
        else:
            rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase13a_eval_pipeline.py"),
                    "--out-dir", str(OUT_DIR_13A),
                    "--vlm-model", str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                    "--n-per-axis", str(int(job.get("n_per_axis", 12))),
                    "--peg-blind-n", str(int(job.get("peg_blind_n", 24))),
                    "--mode", mode,
                ],
                timeout_s=float(job.get("timeout_s", 14400.0)),
                label=f"phase13a_{mode}",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_ev != 0:
                raise RuntimeError(f"phase13a_eval_pipeline ({mode}) failed (rc={rc_ev}): {out_ev[-800:]}")

        if str(job.get("mode", "full")) != "peg_only":
            run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase13a_make_preview.py"),
                    "--report", str(OUT_DIR_13A / "phase13a_report.json"),
                    "--out", str(OUT_DIR_13A / "phase13a_3layer_preview.png"),
                ],
                timeout_s=120.0,
                label="phase13a_preview",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )

        meta = {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "elapsed_s": round(dt_ev, 2),
            "base_sha256": base_sha,
            "env_meta": env_meta,
        }
        (OUT_DIR_13A / "phase13a_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        succeeded = True
        return 0
    finally:
        try:
            _stop_vram_logger(vram_log)
        except Exception as exc_v:
            print(f"[p13a_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            up_res = _upload_13a(cli, OUT_DIR_13A)
            upload_ok = True
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p13a_colab] Final upload FAILED: {exc_u}", flush=True)
        for sec in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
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
