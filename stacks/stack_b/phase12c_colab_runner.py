#!/usr/bin/env python3
"""Blocking foreground Colab IPython kernel runner for Phase 12C (zero __file__ safe, exact manifest sync).

Key fix over Phase 11C:
  - Calls `vram_log.stop_and_save()` BEFORE final manifest generation & Drive upload
    (prevents background CSV writer race / 31 B tail mismatch!).
  - Reads `gpu_info.get("gpu_name") or gpu_info.get("name")` honestly for CU rate.
  - `timeout_s=7200s` train, `timeout_s=3600s` eval.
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
for _p in (str(BIN_DIR), str(STACK_B_DIR)):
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

DRIVE_RUN_BASE_12C = "Embodied_AI_Cloud/runs/phase12_c"
RUN_DIR_12C = Path("/scratch/embodied/runs/phase12_c")


def _run_checked(
    cmd: list[str],
    *,
    timeout_s: float,
    label: str,
    env: Dict[str, str],
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> float:
    rc, out, dt = run_cmd_streaming_hb(
        cmd,
        timeout_s=timeout_s,
        label=label,
        env=env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc != 0:
        raise RuntimeError(f"Step {label} failed (rc={rc}): {out[-800:]}")
    return dt


def _upload_dir_12c(cli: RefreshableGDriveClientV10, run_dir: Path) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {}
    files = sorted(
        p for p in run_dir.rglob("*")
        if p.is_file() and not p.name.startswith("ready_") and p.name != "phase12c_manifest.sha256.json"
    )
    for fp in files:
        sz = fp.stat().st_size
        if sz < 64 or sz > 200 * 1024 * 1024:
            continue
        rel = fp.relative_to(run_dir).as_posix()
        sha = cer.sha256_file(fp)
        drive_rel = f"{DRIVE_RUN_BASE_12C}/{rel}"
        cer.validate_drive_target(f"gdrive:{drive_rel}")
        for att in range(3):
            try:
                cli.upload_file(fp, drive_rel, time.perf_counter() + 300.0)
                manifest[rel] = {"bytes": fp.stat().st_size, "sha256": sha}
                time.sleep(1.5)
                break
            except Exception as exc:
                print(f"[p12c_colab] Upload retry {att+1}/3 for {rel}: {exc}", flush=True)
                time.sleep(30.0)
    man_path = run_dir / "phase12c_manifest.sha256.json"
    man_path.write_text(json.dumps({"drive_base": DRIVE_RUN_BASE_12C, "files": manifest}, indent=2), encoding="utf-8")
    cli.upload_file(man_path, f"{DRIVE_RUN_BASE_12C}/phase12c_manifest.sha256.json", time.perf_counter() + 120.0)
    return {"uploaded_count": len(manifest), "manifest_path": str(man_path)}


def main() -> int:
    start_ts = time.perf_counter()
    job = json.loads((WORKSPACE / "phase12c_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 25.0))
    gpu_info = cer.probe_gpu_honest()
    gpu_name_s = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    cu_rate = 13.08 if ("A100" in gpu_name_s or "H100" in gpu_name_s) else (2.33 if "L4" in gpu_name_s else 1.17)
    print(f"[p12c_colab] START honest_gpu={gpu_info}, cu_rate={cu_rate}, cu_budget={cu_budget}", flush=True)

    _ensure_scratch_symlink()
    RUN_DIR_12C.mkdir(parents=True, exist_ok=True)
    bg_dir = SCRATCH_ROOT / "p12c_bg"
    bg_dir.mkdir(parents=True, exist_ok=True)
    data7b_dir = SCRATCH_ROOT / "runs" / "stack_b_phase7b"
    data7b_dir.mkdir(parents=True, exist_ok=True)
    s0_ckpt_dir = SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"
    mjb_path = data7b_dir / "g1_phase7b_scene.mjb"
    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"

    cli = RefreshableGDriveClientV10(conf_path=RCLONE_SHM_CONF)
    vram_log = ColabVRAMLoggerV10(
        RUN_DIR_12C / "phase12c_vram_trace.csv",
        RUN_DIR_12C / "phase12c_vram_summary.json",
        gpu_info,
    )
    vram_log.start()
    vram_stopped = False
    step_times: Dict[str, float] = {}

    try:
        ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)
        venv_py, env_meta = restore_emb_mujoco_env_pack_10b(cli, start_ts, cu_rate, cu_budget)
        py_bin = str(venv_py)
        pull_inputs_and_dinov2_10b(cli)

        env = os.environ.copy()
        if env_meta.get("versions", {}).get("sanitized_ld_library_path"):
            env = _sanitize_ld_library_path(env)
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        env["MPLBACKEND"] = "Agg"
        env["PYTHONPATH"] = str(STACK_B_DIR)
        env["DINOV2_MODEL_DIR"] = str(dino_dir)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        if bool(job.get("eval_only", False)):
            print("[p12c_colab] EVAL-ONLY mode: pulling trained Stage-1 artifacts from Drive...", flush=True)
            stage1_files = [
                "flow_policy_g1_raw_bg_photo_v12.safetensors",
                "flow_policy_g1_jepa_v12_zeroaug.safetensors",
                "flow_policy_g1_subspace_cali_v12.safetensors",
                "flow_stats_g1_raw_bg_photo_v12.json",
                "flow_stats_g1_jepa_v12_zeroaug.json",
                "flow_stats_g1_subspace_cali_v12.json",
                "g1_jepa_v12_zeroaug_wm.safetensors",
                "g1_subspace_cali_v12_wm.safetensors",
                "phase12c_stage1_report.json",
            ]
            man_local = RUN_DIR_12C / "phase12c_manifest.sha256.json"
            cli.download_file(f"{DRIVE_RUN_BASE_12C}/phase12c_manifest.sha256.json", man_local, time.perf_counter() + 120.0)
            man_files = json.loads(man_local.read_text(encoding="utf-8")).get("files", {})
            for rel in stage1_files:
                dst = RUN_DIR_12C / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                cli.download_file(f"{DRIVE_RUN_BASE_12C}/{rel}", dst, time.perf_counter() + 180.0)
                exp_sha = str((man_files.get(rel) or {}).get("sha256") or "")
                got_sha = cer.sha256_file(dst)
                assert (not exp_sha) or got_sha == exp_sha, f"SHA mismatch on {rel}: {got_sha} != {exp_sha}"
                print(f"[p12c_colab] Restored {rel} (sha={got_sha[:16]}... OK)", flush=True)
        else:
            step_times["preflight_tests_s"] = _run_checked(
                [py_bin, str(STACK_B_DIR / "test_phase12c.py")],
                timeout_s=180.0, label="12c_preflight_tests", env=env,
                start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
            )

            step_times["collect_7b_s"] = _run_checked(
                [
                    py_bin, str(STACK_B_DIR / "phase7b_collect_data.py"),
                    "--ckpt-dir", str(s0_ckpt_dir),
                    "--out-dir", str(data7b_dir),
                    "--skip-if-exists",
                ],
                timeout_s=900.0, label="12c_collect_7b_base", env=env,
                start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
            )

            step_times["collect_bg_s"] = _run_checked(
                [
                    py_bin, str(STACK_B_DIR / "phase10b_collect_bg_pairs.py"),
                    "--ckpt-dir", str(s0_ckpt_dir),
                    "--data-dir", str(data7b_dir),
                    "--out-dir", str(bg_dir),
                    "--skip-if-exists",
                ],
                timeout_s=1200.0, label="12c_collect_bg_pairs", env=env,
                start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
            )

            step_times["train_s"] = _run_checked(
                [
                    py_bin, str(STACK_B_DIR / "phase12c_train.py"),
                    "--data-dir", str(data7b_dir),
                    "--bg-dir", str(bg_dir),
                    "--out-dir", str(RUN_DIR_12C),
                    "--wm-epochs", str(job.get("wm_epochs", 55)),
                    "--policy-epochs", str(job.get("policy_epochs", 120)),
                    "--equal-snr-sigma", str(job.get("equal_snr_sigma", 0.08)),
                    "--device", "cuda:0",
                ],
                timeout_s=7200.0, label="12c_train", env=env,
                start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
            )
            try:
                mid_up = _upload_dir_12c(cli, RUN_DIR_12C)
                print(f"[p12c_colab] MID-RUN UPLOAD (post-train): {mid_up.get('uploaded_count', 0)} files", flush=True)
            except Exception as exc:
                print(f"[p12c_colab] Mid-run upload (post-train) warning: {exc}", flush=True)

        step_times["eval_s"] = _run_checked(
            [
                py_bin, str(STACK_B_DIR / "phase12c_eval.py"),
                "--run-dir", str(RUN_DIR_12C),
                "--mjb-path", str(mjb_path),
                "--s0-ckpt-dir", str(s0_ckpt_dir),
                "--cha-margin", str(job.get("cha_margin", 1.15)),
                "--device", "cuda:0",
            ],
            timeout_s=3600.0, label="12c_eval", env=env,
            start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )

        elapsed_s = round(time.perf_counter() - start_ts, 2)
        run_meta = {
            "phase": "12C",
            "gpu_info": gpu_info,
            "elapsed_s": elapsed_s,
            "est_cu_spent": round(elapsed_s / 3600.0 * cu_rate, 3),
            "step_times_s": step_times,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        (RUN_DIR_12C / "phase12c_runtime_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

        step_times["preview_s"] = _run_checked(
            [py_bin, str(STACK_B_DIR / "phase12c_make_preview.py"), "--run-dir", str(RUN_DIR_12C)],
            timeout_s=180.0, label="12c_preview", env=env,
            start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )
        run_meta["step_times_s"] = step_times
        (RUN_DIR_12C / "phase12c_runtime_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
        print(f"[p12c_colab] RUNTIME META: {run_meta}", flush=True)
        return 0
    finally:
        # CRITICAL: stop_and_save() MUST complete BEFORE final manifest hashing & upload (fixes 31 B tail mismatch!)
        if not vram_stopped:
            try:
                vram_log.stop_and_save()
                vram_stopped = True
            except Exception as exc_v:
                print(f"[p12c_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            up_res = _upload_dir_12c(cli, RUN_DIR_12C)
            print(f"[p12c_colab] UPLOAD RESULT: {up_res}", flush=True)
        except Exception as exc:
            print(f"[p12c_colab] Final upload warning: {exc}", flush=True)
        for sec in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF):
            shred_secret_file(sec)
        time.sleep(PRE_UNASSIGN_SETTLE_S)
        try:
            cer.unassign_runtime()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
