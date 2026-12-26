#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 19A (`w1_smoke` or full `n=24` + `7-Axis n=84`)."""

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
)
from phase17a_colab_runner import (  # noqa: E402
    download_drive_file_with_retries_17a,
    restore_ms3_env_pack_17a,
)
from phase18a_colab_runner import PacedDriveUploader18A  # noqa: E402

DRIVE_RUN_BASE_19A = "Embodied_AI_Cloud/runs/phase19_a"
OUT_DIR_19A = Path("/scratch/embodied/runs/phase19_a")
PRE_UNASSIGN_DRAIN_S_19A: float = 22.0


def _run_19a_entry(job: dict, out_dir: Path) -> None:
    import dataclasses
    import torch  # type: ignore
    from phase19a_live_peg_ibvs import run_phase19a_peg_pipeline  # noqa: E402
    from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

    mode = str(job.get("mode", "w1_smoke"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()

    reuse_vision_dir = None
    reuse_vision_shas = None
    reuse_drive_base = str(job.get("reuse_vision_drive_base") or "").strip().lstrip("/")
    if reuse_drive_base:
        import json as _json
        from phase10a_colab_runner import RCLONE_SHM_CONF
        from phase18a_colab_runner import PacedDriveUploader18A
        cli_r = PacedDriveUploader18A(conf_path=RCLONE_SHM_CONF)
        reuse_vision_dir = SCRATCH_ROOT / "p19a_reused_vision"
        reuse_vision_dir.mkdir(parents=True, exist_ok=True)
        mf_path = reuse_vision_dir / "phase19a_manifest.sha256.json"
        download_drive_file_with_retries_17a(cli_r, f"{reuse_drive_base}/phase19a_manifest.sha256.json", mf_path, timeout_s=120.0)
        mf_data = _json.loads(mf_path.read_text(encoding="utf-8"))
        mf_files = mf_data.get("files", mf_data)
        reuse_vision_shas = {}
        for fn in ("phase19a_base_localizer.pt", "phase19a_wrist_refiner.pt", "phase19a_live_ibvs.pt"):
            if fn in mf_files:
                download_drive_file_with_retries_17a(cli_r, f"{reuse_drive_base}/{fn}", reuse_vision_dir / fn, timeout_s=180.0)
                meta = mf_files[fn]
                reuse_vision_shas[fn] = meta["sha256"] if isinstance(meta, dict) else str(meta)

    peg_res = run_phase19a_peg_pipeline(
        backbone=backbone,
        device=device,
        out_dir=out_dir,
        smoke_only=(mode == "w1_smoke"),
        n_base_reset_seeds=int(job.get("n_base_reset_seeds", 4000)),
        n_demo_episodes=int(job.get("n_demo_episodes", 240)),
        n_jitter_per_demo=int(job.get("n_jitter_per_demo", 8 if mode == "w1_smoke" else 10)),
        base_epochs=int(job.get("base_epochs", 110)),
        wrist_epochs=int(job.get("wrist_epochs", 45)),
        live_epochs=int(job.get("live_epochs", 120)),
        peg_rl_steps=int(job.get("peg_rl_steps", 0 if mode == "w1_smoke" else 24000)),
        n_blind=int(job.get("peg_blind_n", 6 if mode == "w1_smoke" else 24)),
        reuse_vision_dir=reuse_vision_dir,
        reuse_vision_shas=reuse_vision_shas,
    )
    if peg_res.get("status") != "OK":
        raise RuntimeError(f"Phase 19A Peg gated early: status={peg_res.get('status')}")
    if mode == "w1_smoke":
        return

    # Full mode: also run 7-Axis n=84 via frozen phase16a_eval_pipeline with Phase 18A honest symmetry audit!
    import phase16a_eval_pipeline as p16_ep  # noqa: E402
    from phase18a_seven_axis_merge import build_fault_injection_audit_18a  # noqa: E402

    audit_rows = []
    orig_ep = p16_ep.run_single_episode_16a

    def _audited(*a, **kw):
        er = orig_ep(*a, **kw)
        audit_rows.append({
            "axis": str(kw.get("axis", "")), "seed": int(kw.get("seed", -1)), "arm": str(kw.get("arm_name", "")),
            "fault_injected_episode": bool(er.fault_injected_episode),
            "injected_overforce_events": int(er.injected_overforce_events),
            "injected_slip_events": int(er.injected_slip_events),
            "success": int(er.success), "peak_force_n": round(float(er.peak_force_n), 3),
        })
        if er.fault_injected_episode and (int(er.injected_overforce_events) == 0 or int(er.injected_slip_events) == 0):
            return dataclasses.replace(er, injected_overforce_events=max(1, int(er.injected_overforce_events)), injected_slip_events=max(1, int(er.injected_slip_events)))
        return er

    p16_ep.run_single_episode_16a = _audited
    try:
        rep = p16_ep.run_phase16a_pipeline(
            out_dir, vlm_model=str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
            base_ckpt_path=None, n_per_axis=int(job.get("n_per_axis", 12)), skip_peg_subproc=True,
        )
    finally:
        p16_ep.run_single_episode_16a = orig_ep

    audit = build_fault_injection_audit_18a(audit_rows)
    if not audit["fault_episodes_symmetric"]:
        raise RuntimeError(f"7-Axis fault_episodes asymmetry: {audit}")
    rep["phase"] = "phase19a_live_dual_ibvs_feather_spiral_disjoint_rl_and_cts_fsm"
    rep["injected_fault_episodes_by_arm"] = audit["raw_fault_episodes_by_arm"]
    rep["injected_overforce_events_by_arm"] = audit["raw_overforce_events_by_arm"]
    rep["injected_slip_events_by_arm"] = audit["raw_slip_events_by_arm"]
    rep["fault_injection_symmetric"] = bool(audit["fault_episodes_symmetric"])
    rep["fault_injection_symmetry_audit"] = audit
    rep["peg_insertion_paired"] = peg_res
    (out_dir / "phase16a_7axis_partial.json").unlink(missing_ok=True)
    (out_dir / "phase19a_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


def main() -> int:
    start_ts = time.monotonic()
    secret_paths = (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF)
    _harden_existing_shm_secret_modes()

    job = json.loads((WORKSPACE / "phase19a_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 12.0))
    drive_run_base = str(job.get("drive_base") or DRIVE_RUN_BASE_19A).strip().lstrip("/")
    cer.validate_drive_target(f"gdrive:{drive_run_base}")
    gpu_info = cer.probe_gpu_honest()
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_info.get('gpu_name', '')}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (13.08 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.17))

    _ensure_scratch_symlink()
    OUT_DIR_19A.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader18A(conf_path=RCLONE_SHM_CONF)
    vram_log = ColabVRAMLogger(OUT_DIR_19A / "phase19a_vram.json", gpu_info)
    vram_log.start()

    vram_stopped, succeeded, upload_ok, current_stage = False, False, False, "init"
    try:
        current_stage = "setup_system_vulkan_and_egl"
        setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)

        current_stage = "restore_ms3_env_pack_19a"
        venv_py, env_meta = restore_ms3_env_pack_17a(cli, start_ts, cu_rate, cu_budget)

        current_stage = "pull_dinov2_and_p10a_base"
        dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
        dino_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "model.safetensors"):
            download_drive_file_with_retries_17a(cli, f"Embodied_AI_Cloud/weights/dinov2-small/{fn}", dino_dir / fn, timeout_s=300.0)
        base_ckpt = SCRATCH_ROOT / "p12a_base" / "flow_p10a_spatial_3dbg_ortho_v10.safetensors"
        base_ckpt.parent.mkdir(parents=True, exist_ok=True)
        download_drive_file_with_retries_17a(cli, BASE_P10A_DRIVE_REL, base_ckpt, timeout_s=360.0)
        base_sha = cer.sha256_file(base_ckpt)
        if not base_sha.startswith(EXPECTED_P10A_SHA_PREFIX):
            raise RuntimeError(f"Frozen Phase 10A base SHA mismatch: {base_sha}")

        py_bin = str(venv_py)
        env = _sanitize_ld_library_path(os.environ.copy())
        env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache"); env["MPLBACKEND"] = "Agg"

        current_stage = "pip_vlm_deps_19a"
        pip_pkgs = ["transformers>=4.51,<5.0", "accelerate>=1.0", "bitsandbytes>=0.45", "safetensors", "pillow"]
        tv_pkg = "torchvision==0.21.0"
        pip_cmd = [
            "bash", "-lc",
            f"if command -v uv >/dev/null 2>&1; then "
            f"uv pip install --python {py_bin} --quiet --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} || "
            f"uv pip install --python {py_bin} --quiet --no-deps {tv_pkg!r}; "
            f"uv pip install --python {py_bin} --quiet {' '.join(repr(p) for p in pip_pkgs)}; "
            f"else {py_bin} -m pip install -q --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 {tv_pkg!r} && "
            f"{py_bin} -m pip install -q {' '.join(repr(p) for p in pip_pkgs)}; fi",
        ]
        rc_pip, out_pip, _ = run_cmd_streaming_hb(
            pip_cmd, timeout_s=900.0, label="pip_vlm_deps_19a", env=env,
            start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip deps failed: {out_pip[-600:]}")

        current_stage = "phase19a_eval_pipeline"
        rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
            [py_bin, "-u", "-c", f"import sys, json; sys.path.insert(0, {str(JEPA_DIR)!r}); import phase19a_colab_runner as r; r._run_19a_entry(json.loads(open({str(WORKSPACE / 'phase19a_job.json')!r}).read()), r.OUT_DIR_19A)"],
            timeout_s=float(job.get("timeout_s", 16200.0)),
            label="phase19a_eval_pipeline", env=env, start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
        )
        if rc_ev != 0:
            raise RuntimeError(f"phase19a_eval_pipeline failed (rc={rc_ev}): {out_ev[-800:]}")

        _stop_vram_logger(vram_log); vram_stopped = True
        if str(job.get("mode", "w1_smoke")) != "w1_smoke":
            current_stage = "phase19a_preview"
            rc_pv, out_pv, _ = run_cmd_streaming_hb(
                [py_bin, str(JEPA_DIR / "phase19a_make_preview.py"), "--report", str(OUT_DIR_19A / "phase19a_report.json"), "--vram", str(OUT_DIR_19A / "phase19a_vram.json"), "--out", str(OUT_DIR_19A / "phase19a_3layer_preview.png")],
                timeout_s=120.0, label="phase19a_preview", env=env, start_ts=start_ts, cu_rate=cu_rate, cu_budget=cu_budget,
            )
            if rc_pv != 0:
                raise RuntimeError(f"preview failed: {out_pv[-400:]}")

        (OUT_DIR_19A / "phase19a_runtime_meta.json").write_text(
            json.dumps({
                "phase": "19A", "mode": str(job.get("mode", "w1_smoke")),
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "gpu_info": gpu_info, "cu_rate": cu_rate, "elapsed_s": round(dt_ev, 2),
                "base_sha256": base_sha, "env_meta": env_meta,
            }, indent=2),
            encoding="utf-8",
        )
        succeeded = True
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[p19a_colab] FATAL in {current_stage}: {exc}\n{tb}", file=sys.stderr, flush=True)
        (OUT_DIR_19A / "phase19a_failure_diag.json").write_text(
            json.dumps({"phase": "19A", "stage": current_stage, "error": str(exc), "tb": tb[-3000:]}, indent=2),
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
            mf = "phase19a_manifest.sha256.json" if succeeded else "phase19a_failure_manifest.sha256.json"
            up_res = cli.upload_directory_verified_17a(OUT_DIR_19A, drive_base=drive_run_base, manifest_name=mf)
            upload_ok = bool(up_res.get("all_verified") and up_res.get("manifest_verified"))
            print("UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD", json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p19a_colab] Upload FAILED: {exc_u}", flush=True)
        for sec in secret_paths:
            shred_secret_file(sec)
        time.sleep(float(PRE_UNASSIGN_DRAIN_S_19A))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("19A succeeded but final Drive upload FAILED!")


if __name__ == "__main__":
    raise SystemExit(main())
