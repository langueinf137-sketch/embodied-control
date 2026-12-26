#!/usr/bin/env python3
"""Blocking foreground Colab A100/H100/L4 runner for Phase 11A (Safe Residual RL + Real 6-DoF Contact Force)."""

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
    assert_phase10a_vram_20gib,
    restore_ms3_env_pack,
    restore_weights_and_datasets,
    run_cmd_streaming_hb,
    shred_secret_file,
    setup_system_vulkan_and_egl,
)

DRIVE_RUN_BASE_11A = "Embodied_AI_Cloud/runs/phase11_a"
BASE_P10A_DRIVE_REL = "Embodied_AI_Cloud/runs/jepa_v10_4task/spatial_flow_models/flow_p10a_spatial_3dbg_ortho_v10.safetensors"
OUT_DIR_11A = Path("/scratch/embodied/runs/phase11_a")


def _upload_11a(cli: Phase10AGDriveClient, run_dir: Path) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {}
    for fp in sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "phase11a_manifest.sha256.json"):
        if fp.stat().st_size > 200 * 1024 * 1024:
            continue
        rel = fp.relative_to(run_dir).as_posix()
        sha = cer.sha256_file(fp)
        drive_rel = f"{DRIVE_RUN_BASE_11A}/{rel}"
        cer.validate_drive_target(f"gdrive:{drive_rel}")
        for att in range(3):
            try:
                cli.upload_file(fp, drive_rel, time.perf_counter() + 300.0)
                manifest[rel] = {"bytes": fp.stat().st_size, "sha256": sha}
                time.sleep(1.5)
                break
            except Exception as exc:
                print(f"[p11a_colab] Upload retry {att+1}/3 for {rel}: {exc}", flush=True)
                time.sleep(30.0)
    mp = run_dir / "phase11a_manifest.sha256.json"
    mp.write_text(json.dumps({"drive_base": DRIVE_RUN_BASE_11A, "files": manifest}, indent=2), encoding="utf-8")
    cli.upload_file(mp, f"{DRIVE_RUN_BASE_11A}/phase11a_manifest.sha256.json", time.perf_counter() + 120.0)
    return {"uploaded_count": len(manifest)}


def main() -> int:
    start_ts = time.perf_counter()
    job = json.loads((WORKSPACE / "phase11a_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 500.0))
    gpu_info = cer.probe_gpu_honest()
    assert gpu_info.get("gpu_available") and float(gpu_info.get("vram_gib", 0.0)) >= 12.0, (
        f"PHASE 11A requires >= 12 GiB GPU (A100/L4/T4 High-RAM), got {gpu_info}"
    )
    tier_u = str(gpu_info.get("gpu_tier", "")).upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (1.94 if "L4" in tier_u else 1.20))
    print(f"[p11a_colab] START honest_gpu={gpu_info}", flush=True)

    _ensure_scratch_symlink()
    OUT_DIR_11A.mkdir(parents=True, exist_ok=True)
    cli = Phase10AGDriveClient(conf_path=RCLONE_SHM_CONF)
    vram_log = ColabVRAMLogger(OUT_DIR_11A / "phase11a_vram.json", gpu_info)
    vram_log.start()

    try:
        setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)
        venv_py, env_meta = restore_ms3_env_pack(cli, start_ts, cu_rate, cu_budget)
        py_bin = str(venv_py)

        # Fast minimal download: DINOv2-Small (~90 MB) + StackCube demo H5 + frozen 10A 5.97M ckpt (~24 MB)
        dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
        dino_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "model.safetensors"):
            cli.download_file(f"Embodied_AI_Cloud/weights/dinov2-small/{fn}", dino_dir / fn, time.perf_counter() + 180.0)
        # Exact 4-task Phase 10A relative-chunk norm stats are bundled via p10a_4task_norm_stats.json (zero 4 GB H5 download needed!)
        base_ckpt_local = SCRATCH_ROOT / "p11a_base" / "flow_p10a_spatial_3dbg_ortho_v10.safetensors"
        base_ckpt_local.parent.mkdir(parents=True, exist_ok=True)
        cli.download_file(BASE_P10A_DRIVE_REL, base_ckpt_local, time.perf_counter() + 240.0)
        sc_h5 = SCRATCH_ROOT / "datasets" / "unused_stackcube.h5"
        print(f"[p11a_colab] Fast inputs ready (dino + 10A base {cer.sha256_file(base_ckpt_local)[:16]}... + p10a_4task_norm_stats.json)", flush=True)

        env = os.environ.copy()
        if env_meta.get("sanitized_ld_library_path"):
            env = _sanitize_ld_library_path(env)
        env["PYTHONPATH"] = str(JEPA_DIR)
        env["MPLBACKEND"] = "Agg"
        env["DINOV2_MODEL_DIR"] = str(dino_dir)

        # Preflight CPU unit tests
        rc_t, out_t, _ = run_cmd_streaming_hb(
            [py_bin, str(JEPA_DIR / "test_phase11a.py")],
            timeout_s=120.0, label="11a_preflight_tests", env=env,
            start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )
        if rc_t != 0:
            raise RuntimeError(f"11A unit tests failed: {out_t[-600:]}")

        rc_m, out_m, _ = run_cmd_streaming_hb(
            [
                py_bin, str(JEPA_DIR / "phase11a_train_and_eval.py"),
                "--base-ckpt", str(base_ckpt_local),
                "--stackcube-h5", str(sc_h5) if sc_h5.is_file() else "",
                "--dinov2-dir", str(dino_dir),
                "--out-dir", str(OUT_DIR_11A),
                "--iters", str(job.get("iters", 12)),
                "--eps-per-iter", str(job.get("eps_per_iter", 6)),
            ],
            timeout_s=5400.0, label="11a_train_and_eval", env=env,
            start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )
        if rc_m != 0:
            raise RuntimeError(f"11A train_and_eval failed (rc={rc_m}): {out_m[-1000:]}")

        el = round(time.perf_counter() - start_ts, 2)
        (OUT_DIR_11A / "phase11a_runtime_meta.json").write_text(json.dumps({
            "phase": "11A", "gpu_info": gpu_info, "elapsed_s": el,
            "est_cu_spent": round(el / 3600.0 * cu_rate, 3),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }, indent=2), encoding="utf-8")
        return 0
    finally:
        try:
            vram_log.stop()
        except Exception:
            pass
        try:
            print(f"[p11a_colab] UPLOAD: {_upload_11a(cli, OUT_DIR_11A)}", flush=True)
        except Exception as exc:
            print(f"[p11a_colab] Upload warning: {exc}", flush=True)
        for sec in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            shred_secret_file(sec)
        time.sleep(PRE_UNASSIGN_SETTLE_S)
        try:
            cer.unassign_runtime()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
