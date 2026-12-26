#!/usr/bin/env python3
"""Blocking foreground Colab A100/L4 runner for Phase 12B (Multi-Prompt SmolVLA-450M + Active CALI-JEPA Gate)."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

WORKSPACE = (
    Path(__file__).resolve().parent.parent.parent
    if "__file__" in globals()
    else Path(os.environ.get("EMBODIED_WORKSPACE", "/content/embodied-workspace"))
)
BIN_DIR = WORKSPACE / "bin"
JEPA_DIR = WORKSPACE / "stacks" / "jepa_lewm"
STACK_A_DIR = WORKSPACE / "stacks" / "stack_a"
for _p in (str(BIN_DIR), str(JEPA_DIR), str(STACK_A_DIR)):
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
    setup_system_vulkan_and_egl,
    shred_secret_file,
)

DRIVE_RUN_BASE_12B = "Embodied_AI_Cloud/runs/phase12_b"
OUT_DIR_12B = Path("/scratch/embodied/runs/phase12_b")
BASE_P10A_DRIVE_REL = "Embodied_AI_Cloud/runs/jepa_v10_4task/spatial_flow_models/flow_p10a_spatial_3dbg_ortho_v10.safetensors"
EXPECTED_SMOLVLA_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
FOUR_TASK_DEMO_ZSTS: Tuple[str, ...] = (
    "jepa_ms3_pickcube_demos_p4_224.h5.zst",
    "jepa_ms3_pushcube_demos_p6_dv_224.h5.zst",
    "jepa_ms3_pullcube_demos_p6_dv_224.h5.zst",
    "jepa_ms3_stackcube_demos_p7_400_224.h5.zst",
)


def _upload_12b(cli: Phase10AGDriveClient, run_dir: Path) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {}
    for fp in sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "phase12b_manifest.sha256.json"):
        if fp.stat().st_size > 250 * 1024 * 1024:
            continue
        rel = fp.relative_to(run_dir).as_posix()
        sha = cer.sha256_file(fp)
        drive_rel = f"{DRIVE_RUN_BASE_12B}/{rel}"
        cer.validate_drive_target(f"gdrive:{drive_rel}")
        for att in range(3):
            try:
                cli.upload_file(fp, drive_rel, time.perf_counter() + 300.0)
                manifest[rel] = {"bytes": fp.stat().st_size, "sha256": sha}
                time.sleep(1.5)
                break
            except Exception as exc:
                print(f"[p12b_colab] Upload retry {att+1}/3 for {rel}: {exc}", flush=True)
                time.sleep(30.0)
    mp = run_dir / "phase12b_manifest.sha256.json"
    mp.write_text(json.dumps({"drive_base": DRIVE_RUN_BASE_12B, "files": manifest}, indent=2), encoding="utf-8")
    cli.upload_file(mp, f"{DRIVE_RUN_BASE_12B}/phase12b_manifest.sha256.json", time.perf_counter() + 120.0)
    return {"uploaded_count": len(manifest)}


def main() -> int:
    import requests

    start_ts = time.perf_counter()
    job = json.loads((WORKSPACE / "phase12b_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 100.0))
    gpu_info = cer.probe_gpu_honest()
    assert gpu_info.get("gpu_available") and float(gpu_info.get("vram_gib", 0.0)) >= 12.0, (
        f"PHASE 12B requires >= 12 GiB GPU (A100/L4/T4 High-RAM), got {gpu_info}"
    )
    tier_u = str(gpu_info.get("gpu_tier", "")).upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (1.94 if "L4" in tier_u else 1.20))
    print(f"[p12b_colab] START honest_gpu={gpu_info}", flush=True)

    _ensure_scratch_symlink()
    OUT_DIR_12B.mkdir(parents=True, exist_ok=True)
    cli = Phase10AGDriveClient(conf_path=RCLONE_SHM_CONF)
    vram_log = ColabVRAMLogger(OUT_DIR_12B / "phase12b_vram.json", gpu_info)
    vram_log.start()

    try:
        setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)
        venv_py, env_meta = restore_ms3_env_pack(cli, start_ts, cu_rate, cu_budget)
        py_bin = str(venv_py)

        # Exact verified ABI-compatible SmolVLA deps from phase11b_colab_runner.py (never touch torch 2.6.0+cu124 or mani_skill!)
        dep_probe_code = (
            "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; "
            "from lerobot.configs.types import FeatureType, PolicyFeature; "
            "from peft import LoraConfig, get_peft_model; "
            "from transformers import AutoTokenizer; "
            "import mani_skill, torch; print('DEPS_OK', torch.__version__)"
        )
        rc_dep, _, _ = run_cmd_streaming_hb(
            [py_bin, "-c", dep_probe_code],
            timeout_s=60.0,
            label="12b_check_smolvla_deps",
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_dep != 0:
            pkgs = (
                "peft==0.21.3 transformers==4.57.6 num2words==0.5.14 accelerate==1.15.0 "
                "draccus==0.10.0 einops==0.8.2 huggingface-hub==0.35.3 termcolor "
                "'datasets>=4.0.0,<5.0.0' 'diffusers>=0.27.2,<0.36.0' "
                "'jsonlines>=4.0.0,<5.0.0' 'deepdiff>=7.0.1,<9.0.0' 'packaging>=24.2,<26.0' "
                "'pyserial>=3.5,<4.0' 'av>=15.0.0,<16.0.0'"
            )
            install_script = (
                f"set -e; "
                f"C=/tmp/p12b_c.txt; echo 'torch==2.6.0' > $C; "
                f"if command -v uv >/dev/null 2>&1; then "
                f"  uv pip install --python {py_bin} -q -c $C {pkgs}; "
                f"  uv pip install --python {py_bin} -q --no-deps lerobot==0.4.4; "
                f"else "
                f"  {py_bin} -m ensurepip --upgrade || true; "
                f"  {py_bin} -m pip install -q -c $C {pkgs}; "
                f"  {py_bin} -m pip install -q --no-deps lerobot==0.4.4; "
                f"fi"
            )
            rc_pip, out_pip, _ = run_cmd_streaming_hb(
                ["bash", "-c", install_script],
                timeout_s=360.0,
                label="12b_install_smolvla_deps",
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_pip != 0:
                raise RuntimeError(f"Failed to install pinned lerobot/peft/transformers: {out_pip[-800:]}")
            rc_dep2, out_dep2, _ = run_cmd_streaming_hb(
                [py_bin, "-c", dep_probe_code],
                timeout_s=60.0,
                label="12b_verify_smolvla_deps",
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_dep2 != 0:
                raise RuntimeError(f"SmolVLA import verification failed after install: {out_dep2[-800:]}")

        # Pull DINOv2-Small + frozen Phase 10A CALI-JEPA encoder + ALL 4 task demo H5s from Drive
        dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
        dino_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "model.safetensors"):
            cli.download_file(
                f"Embodied_AI_Cloud/weights/dinov2-small/{fn}",
                dino_dir / fn,
                time.perf_counter() + 180.0,
            )

        cali_ckpt = SCRATCH_ROOT / "p12b_cali" / "flow_p10a_spatial_3dbg_ortho_v10.safetensors"
        cali_ckpt.parent.mkdir(parents=True, exist_ok=True)
        cli.download_file(BASE_P10A_DRIVE_REL, cali_ckpt, time.perf_counter() + 240.0)

        ds_dir = SCRATCH_ROOT / "datasets"
        ds_dir.mkdir(parents=True, exist_ok=True)
        for zname in FOUR_TASK_DEMO_ZSTS:
            zp = ds_dir / zname
            hp = ds_dir / zname[:-4]
            cli.download_file(f"Embodied_AI_Cloud/datasets/{zname}", zp, time.perf_counter() + 300.0)
            run_cmd_streaming_hb(
                ["zstd", "-d", "-f", str(zp), "-o", str(hp)],
                timeout_s=120.0,
                label=f"dec_{zname[:18]}",
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            zp.unlink(missing_ok=True)

        # Pull Apache-2.0 lerobot/smolvla_base + SmolVLM2-500M config/tokenizer offline cache
        smol_dir = SCRATCH_ROOT / "hf_cache" / "smolvla_base"
        vlm_cfg_dir = SCRATCH_ROOT / "hf_cache" / "smolvlm2_cfg"
        smol_dir.mkdir(parents=True, exist_ok=True)
        vlm_cfg_dir.mkdir(parents=True, exist_ok=True)
        for fn, exp in (("config.json", None), ("model.safetensors", EXPECTED_SMOLVLA_SHA)):
            dst = smol_dir / fn
            with requests.get(
                f"https://huggingface.co/lerobot/smolvla_base/resolve/main/{fn}",
                stream=True,
                timeout=(15.0, 180.0),
            ) as r:
                r.raise_for_status()
                with dst.open("wb") as fout:
                    for ch in r.iter_content(chunk_size=8 << 20):
                        if ch:
                            fout.write(ch)
            got = cer.sha256_file(dst)
            if exp and got != exp:
                raise ValueError(f"SmolVLA SHA-256 mismatch: {got} != {exp}")
            print(f"[p12b_colab] Pulled smolvla_base/{fn} (sha={got[:16]}...)", flush=True)

        for fn in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "preprocessor_config.json",
            "processor_config.json",
        ):
            dst = vlm_cfg_dir / fn
            with requests.get(
                f"https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/main/{fn}",
                stream=True,
                timeout=(15.0, 60.0),
            ) as r:
                if r.status_code == 200:
                    dst.write_bytes(r.content)

        env = os.environ.copy()
        if env_meta.get("sanitized_ld_library_path"):
            env = _sanitize_ld_library_path(env)
        env["PYTHONPATH"] = f"{STACK_A_DIR}:{JEPA_DIR}"
        env["MPLBACKEND"] = "Agg"

        eval_arm1_only = bool(job.get("eval_arm1_only", False))
        if eval_arm1_only:
            cli.download_file(
                f"{DRIVE_RUN_BASE_12B}/phase12b_manifest.sha256.json",
                OUT_DIR_12B / "phase12b_manifest.sha256.json",
                time.perf_counter() + 120.0,
            )
            m_files = json.loads((OUT_DIR_12B / "phase12b_manifest.sha256.json").read_text(encoding="utf-8"))["files"]
            for fn in (
                "arm0_smolvla_sft_zero_priv.safetensors",
                "arm1_smolvla_cali_jepa_fusion.safetensors",
                "partial_arm0_smolvla_sft_zero_priv_report.json",
            ):
                dst_r = OUT_DIR_12B / fn
                cli.download_file(f"{DRIVE_RUN_BASE_12B}/{fn}", dst_r, time.perf_counter() + 240.0)
                got_s = cer.sha256_file(dst_r)
                exp_s = str(m_files[fn]["sha256"])
                if got_s != exp_s:
                    raise ValueError(f"Resumed SHA-256 mismatch for {fn}: {got_s} != {exp_s}")
                print(f"[p12b_colab] Restored & SHA-256 verified {fn} ({got_s[:16]}...)", flush=True)
            if job.get("arm1_train_history"):
                (OUT_DIR_12B / "arm1_train_history.json").write_text(
                    json.dumps(job["arm1_train_history"], indent=2), encoding="utf-8"
                )

        rc_t, out_t, _ = run_cmd_streaming_hb(
            [py_bin, str(STACK_A_DIR / "test_phase12b.py"), "--require-torch"],
            timeout_s=120.0,
            label="12b_preflight_tests",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_t != 0:
            raise RuntimeError(f"12B unit tests failed: {out_t[-600:]}")

        cmd_m = [
            py_bin,
            str(STACK_A_DIR / "phase12b_train_and_eval.py"),
            "--smolvla-dir",
            str(smol_dir),
            "--vlm-cfg-dir",
            str(vlm_cfg_dir),
            "--dinov2-dir",
            str(dino_dir),
            "--cali-ckpt",
            str(cali_ckpt),
            "--datasets-dir",
            str(ds_dir),
            "--out-dir",
            str(OUT_DIR_12B),
            "--epochs",
            str(job.get("epochs", 12)),
            "--max-per-task",
            str(job.get("max_per_task", 2400)),
            "--batch-size",
            str(job.get("batch_size", 32)),
        ]
        if eval_arm1_only:
            cmd_m.extend(["--eval-arm1-only", "--resume-dir", str(OUT_DIR_12B)])

        rc_m, out_m, _ = run_cmd_streaming_hb(
            cmd_m,
            timeout_s=13500.0,
            label="12b_train_and_eval",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_m != 0:
            raise RuntimeError(f"12B train_and_eval failed (rc={rc_m}): {out_m[-1200:]}")

        el = round(time.perf_counter() - start_ts, 2)
        (OUT_DIR_12B / "phase12b_runtime_meta.json").write_text(
            json.dumps(
                {
                    "phase": "12B",
                    "gpu_info": gpu_info,
                    "elapsed_s": el,
                    "est_cu_spent": round(el / 3600.0 * cu_rate, 3),
                    "epochs": int(job.get("epochs", 12)),
                    "max_per_task": int(job.get("max_per_task", 2400)),
                    "batch_size_requested": int(job.get("batch_size", 32)),
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return 0
    finally:
        # Stop VRAM logger strictly BEFORE manifest generation & upload so phase12b_vram.json is flushed!
        try:
            if hasattr(vram_log, "stop_and_save"):
                vram_log.stop_and_save()
            else:
                vram_log.stop()
        except Exception:
            pass
        try:
            print(f"[p12b_colab] UPLOAD: {_upload_12b(cli, OUT_DIR_12B)}", flush=True)
        except Exception as exc:
            print(f"[p12b_colab] Upload warning: {exc}", flush=True)
        for sec in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            shred_secret_file(sec)
        time.sleep(PRE_UNASSIGN_SETTLE_S)
        try:
            cer.unassign_runtime()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
