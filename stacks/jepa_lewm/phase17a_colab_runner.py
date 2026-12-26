#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 17A (20 Hz Peg Spiral Impedance + 64k ResRL + CTS-Gated FSM).

Pure additive Phase 17A module (ZERO edits to Phase 0-16 files or `stacks/stack_b/safety_fsm.py`).
Hardened security & resilience invariants (matching Phase 16B battle-tested cloud infra):
  - `restore_ms3_env_pack_17a`: `600.0 s` 3-try stream-reset download + `420.0 s` `zstd -T0` extraction
    so 2-vCPU T4 fallback never hits premature unpack timeouts.
  - `PacedDriveUploader17A`: enforces HTTP 403/429 backoff `>= 65 s` `(65.0, 90.0, 120.0, 150.0)`
    + `>= 2.0 s` inter-file pacing + `upload_file_verified` remote byte-size check + `3`-round outer
    retry across directory artifacts (`7/7` files) to `gdrive:Embodied_AI_Cloud/runs/phase17_a/`.
  - Writes `phase17a_failure_diag.json` + `phase17a_failure_manifest.sha256.json` on any error.
  - Enforces inline atomic `/dev/shm` `0o600` secret permissions, `vram_log.stop_and_save()` BEFORE
    preview rendering & manifest SHA-256 hashing, strict `upload_ok` exit-code gate, and unconditional
    `0x00` overwrite + `fsync` + `unlink` + `runtime.unassign()` in `finally:`.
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
from typing import Any, Callable, Dict, List, Optional, Tuple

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
    ENV_DIR,
    ENV_PACK_DRIVE_REL,
    EXPECTED_ENV_PACK_BYTES,
    EXPECTED_ENV_PACK_SHA256,
    FALLBACK_REFRESH_CONF,
    PRE_UNASSIGN_SETTLE_S,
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
    INTER_FILE_PACE_S_16A,
    RATE_LIMIT_BACKOFF_SCHEDULE_16A,
    UPLOAD_MAX_RETRIES_16A,
    UPLOAD_RETRY_COOLDOWN_S_16A,
    PacedDriveUploader16A,
    _harden_existing_shm_secret_modes,
    _stop_vram_logger,
    write_shm_secret_0600,
)

DRIVE_RUN_BASE_17A = "Embodied_AI_Cloud/runs/phase17_a"
OUT_DIR_17A = Path("/scratch/embodied/runs/phase17_a")
ENV_PACK_DOWNLOAD_TIMEOUT_S_17A: float = 600.0
ENV_PACK_EXTRACT_TIMEOUT_S_17A: float = 420.0
ASSET_DOWNLOAD_RETRIES_17A: int = 3
OUTER_UPLOAD_RETRY_ROUNDS_17A: int = 3
FAILURE_DIAG_NAME_17A = "phase17a_failure_diag.json"
FAILURE_MANIFEST_NAME_17A = "phase17a_failure_manifest.sha256.json"

RATE_LIMIT_BACKOFF_SCHEDULE_17A: Tuple[float, ...] = RATE_LIMIT_BACKOFF_SCHEDULE_16A  # (65, 90, 120, 150)
INTER_FILE_PACE_S_17A: float = INTER_FILE_PACE_S_16A  # 2.0 s
UPLOAD_MAX_RETRIES_17A: int = UPLOAD_MAX_RETRIES_16A
UPLOAD_RETRY_COOLDOWN_S_17A: float = UPLOAD_RETRY_COOLDOWN_S_16A  # 65.0 s


class PacedDriveUploader17A(PacedDriveUploader16A):
    """Hardened pure-Python Drive v3 REST uploader for Phase 17A (`>= 65 s` backoff, 3 outer rounds)."""

    def __init__(
        self,
        conf_path: Path = RCLONE_SHM_CONF,
        *,
        backoff_schedule_s: Tuple[float, ...] = RATE_LIMIT_BACKOFF_SCHEDULE_17A,
        inter_file_pace_s: float = INTER_FILE_PACE_S_17A,
        outer_retry_rounds: int = OUTER_UPLOAD_RETRY_ROUNDS_17A,
        outer_retry_cooldown_s: float = UPLOAD_RETRY_COOLDOWN_S_17A,
        sleep_fn: Callable[[float], None] = time.sleep,
        skip_init_auth: bool = False,
    ) -> None:
        sched = tuple(float(x) for x in backoff_schedule_s)
        if not sched or min(sched) < 65.0:
            raise ValueError(f"AGENTS.md Guardrail #6 requires >= 65.0 s 403/429 backoff, got {sched}")
        if float(inter_file_pace_s) < 2.0:
            raise ValueError(f"inter_file_pace_s must be >= 2.0 s, got {inter_file_pace_s}")
        if not skip_init_auth:
            super().__init__(conf_path=conf_path)
        self.backoff_schedule_s = sched
        self.inter_file_pace_s = float(inter_file_pace_s)
        self.outer_retry_rounds = max(1, int(outer_retry_rounds))
        self.outer_retry_cooldown_s = max(65.0, float(outer_retry_cooldown_s))
        self._sleep = sleep_fn

    def upload_directory_verified_17a(
        self,
        run_dir: Path,
        *,
        drive_base: str = DRIVE_RUN_BASE_17A,
        manifest_name: str = "phase17a_manifest.sha256.json",
    ) -> Dict[str, Any]:
        """Upload all artifacts across up to 3 outer retry rounds with remote byte-size verification."""
        cer.validate_drive_target(f"gdrive:{drive_base.lstrip('/')}")
        eligible = sorted(
            p
            for p in run_dir.rglob("*")
            if p.is_file() and p.name != manifest_name and 32 <= p.stat().st_size <= 200 * 1024 * 1024
        )
        manifest: Dict[str, Any] = {}
        pending: List[Path] = list(eligible)
        last_errors: Dict[str, str] = {}
        rounds_used = 0

        for rnd in range(1, self.outer_retry_rounds + 1):
            if not pending:
                break
            rounds_used = rnd
            next_pending: List[Path] = []
            for fp in pending:
                rel = fp.relative_to(run_dir).as_posix()
                drive_rel = f"{drive_base.rstrip('/')}/{rel}"
                cer.validate_drive_target(f"gdrive:{drive_rel}")
                try:
                    ver = self.upload_file_verified(
                        fp,
                        drive_rel,
                        time.perf_counter() + 600.0,
                        max_retries=1,
                        retry_cooldown_s=self.outer_retry_cooldown_s,
                        inter_file_pace_s=self.inter_file_pace_s,
                    )
                    manifest[rel] = {
                        "bytes": int(ver["bytes"]),
                        "sha256": cer.sha256_file(fp),
                        "file_id": ver["file_id"],
                        "post_upload_verified": True,
                        "round": rnd,
                    }
                    last_errors.pop(rel, None)
                except Exception as exc:
                    last_errors[rel] = str(exc)
                    next_pending.append(fp)
                    print(f"[p17a_colab:ul] Round {rnd}/{self.outer_retry_rounds} failed for {rel}: {exc}", flush=True)
            pending = next_pending
            if pending and rnd < self.outer_retry_rounds:
                print(
                    f"[p17a_colab:ul] {len(pending)} file(s) pending; cooling down {self.outer_retry_cooldown_s:.1f}s...",
                    flush=True,
                )
                self._sleep(self.outer_retry_cooldown_s)

        if pending:
            missing_rels = [fp.relative_to(run_dir).as_posix() for fp in pending]
            raise RuntimeError(
                f"Incomplete verified upload ({len(manifest)}/{len(eligible)}); missing={missing_rels}; errors={last_errors}"
            )

        mp = run_dir / manifest_name
        mp.write_text(
            json.dumps(
                {
                    "drive_base": drive_base,
                    "expected_count": len(eligible),
                    "uploaded_count": len(manifest),
                    "all_verified": True,
                    "rounds_used": rounds_used,
                    "files": manifest,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest_drive_rel = f"{drive_base.rstrip('/')}/{manifest_name}"
        cer.validate_drive_target(f"gdrive:{manifest_drive_rel}")
        mp_ver = self.upload_file_verified(
            mp,
            manifest_drive_rel,
            time.perf_counter() + 600.0,
            max_retries=self.outer_retry_rounds,
            retry_cooldown_s=self.outer_retry_cooldown_s,
            inter_file_pace_s=self.inter_file_pace_s,
        )
        return {
            "uploaded_count": len(manifest),
            "expected_count": len(eligible),
            "all_verified": True,
            "rounds_used": rounds_used,
            "manifest_file_id": mp_ver["file_id"],
            "manifest_verified": True,
            "drive_base": drive_base,
        }


def download_drive_file_with_retries_17a(
    cli: PacedDriveUploader17A,
    rel_path: str,
    dst_path: Path,
    *,
    timeout_s: float = 360.0,
    max_retries: int = ASSET_DOWNLOAD_RETRIES_17A,
    retry_sleep_s: float = 5.0,
) -> int:
    cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
    tries = max(1, int(max_retries))
    last_err: Optional[Exception] = None
    for attempt in range(1, tries + 1):
        try:
            return int(cli.download_file(rel_path, dst_path, time.perf_counter() + float(timeout_s)))
        except Exception as exc:
            last_err = exc
            dst_path.unlink(missing_ok=True)
            print(f"[p17a_colab:dl] WARN attempt {attempt}/{tries} failed for {rel_path}: {exc}", flush=True)
            if attempt < tries:
                time.sleep(float(retry_sleep_s) * attempt)
    raise RuntimeError(f"Drive download failed after {tries} attempts for {rel_path}: {last_err}")


def restore_ms3_env_pack_17a(
    cli: PacedDriveUploader17A,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Tuple[Path, Dict[str, Any]]:
    """Hardened MS3 env-pack restore (`600 s` 3-try download + `420 s` zstd extraction for L4/T4)."""
    t0 = time.perf_counter()
    venv_py = ENV_DIR / "bin" / "python"
    if not venv_py.is_file():
        pack_local = SCRATCH_ROOT / "emb-ms3-cu124.tar.zst"
        print(f"[p17a_colab:env] Downloading {ENV_PACK_DRIVE_REL}...", flush=True)
        download_drive_file_with_retries_17a(
            cli, ENV_PACK_DRIVE_REL, pack_local, timeout_s=ENV_PACK_DOWNLOAD_TIMEOUT_S_17A
        )
        got_bytes = pack_local.stat().st_size
        got_sha = cer.sha256_file(pack_local)
        if got_sha != EXPECTED_ENV_PACK_SHA256 or got_bytes != EXPECTED_ENV_PACK_BYTES:
            pack_local.unlink(missing_ok=True)
            raise ValueError(f"emb-ms3-cu124.tar.zst mismatch: sha={got_sha} bytes={got_bytes}")
        ENV_DIR.parent.mkdir(parents=True, exist_ok=True)
        if ENV_DIR.exists():
            shutil.rmtree(ENV_DIR)
        rc_ex, out_ex, _ = run_cmd_streaming_hb(
            ["tar", "-I", "zstd -T0", "-xf", str(pack_local), "-C", str(ENV_DIR.parent)],
            timeout_s=ENV_PACK_EXTRACT_TIMEOUT_S_17A,
            label="extract_emb_ms3_env_17a",
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        pack_local.unlink(missing_ok=True)
        if rc_ex != 0 or not venv_py.is_file():
            raise RuntimeError(f"Failed extracting emb-ms3-cu124.tar.zst (rc={rc_ex}): {out_ex[-400:]}")

    scratch_repos = SCRATCH_ROOT / "repos"
    scratch_repos.mkdir(parents=True, exist_ok=True)
    for rname in ("le-wm", "vjepa2"):
        rsrc = ENV_DIR / "repos" / rname
        if rsrc.is_dir():
            slink = scratch_repos / rname
            if slink.is_symlink():
                slink.unlink()
            elif slink.exists():
                shutil.rmtree(slink)
            slink.symlink_to(rsrc)

    probe_code = (
        "import json, sys, torch, mani_skill, sapien, transformers, timm, h5py, safetensors\n"
        "assert torch.cuda.is_available(), 'CUDA unavailable in emb-ms3-cu124'\n"
        "print('__P17A_VENV_OK__:' + json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
        "'mani_skill': mani_skill.__version__, 'gpu': torch.cuda.get_device_name(0)}), flush=True)\n"
    )
    ver_env = _sanitize_ld_library_path(os.environ.copy())
    rc_v, out_v, _ = run_cmd_streaming_hb(
        [str(venv_py), "-c", probe_code],
        timeout_s=90.0,
        label="verify_emb_ms3_venv_17a",
        env=ver_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_v != 0:
        raise RuntimeError(f"emb-ms3-cu124 verification failed: {out_v[-500:]}")
    ok_line = [ln for ln in out_v.splitlines() if ln.startswith("__P17A_VENV_OK__:")][-1]
    info = json.loads(ok_line.split(":", 1)[1])
    info["env_pack_sha256"] = EXPECTED_ENV_PACK_SHA256
    info["restore_s"] = round(time.perf_counter() - t0, 2)
    return venv_py, info


def main() -> int:
    start_ts = time.monotonic()
    _harden_existing_shm_secret_modes()
    job = json.loads((WORKSPACE / "phase17a_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 22.0))
    drive_run_base = str(job.get("drive_base") or DRIVE_RUN_BASE_17A).strip().lstrip("/")
    cer.validate_drive_target(f"gdrive:{drive_run_base}")
    gpu_info = cer.probe_gpu_honest()
    gpu_name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_name}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.20))

    _ensure_scratch_symlink()
    OUT_DIR_17A.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader17A(conf_path=RCLONE_SHM_CONF)
    vram_json_path = OUT_DIR_17A / "phase17a_vram.json"
    vram_log = ColabVRAMLogger(vram_json_path, gpu_info)
    vram_log.start()
    vram_stopped = False
    succeeded = False
    upload_ok = False
    current_stage = "init"

    try:
        current_stage = "setup_system_vulkan_and_egl"
        setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)

        current_stage = "restore_ms3_env_pack_17a"
        venv_py, env_meta = restore_ms3_env_pack_17a(cli, start_ts, cu_rate, cu_budget)
        py_bin = str(venv_py)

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

        env = _sanitize_ld_library_path(os.environ.copy())
        current_stage = "pip_vlm_deps_17a"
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
            label="pip_vlm_deps_17a",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pip != 0:
            raise RuntimeError(f"pip install failed: {out_pip[-600:]}")

        mode = str(job.get("mode", "full"))
        peg_train_demos = int(job.get("peg_train_demos", 160))
        peg_epochs = int(job.get("peg_epochs", 85))
        peg_rl_steps = int(job.get("peg_rl_steps", 64000))
        peg_blind_n = int(job.get("peg_blind_n", 24))

        if mode == "full":
            current_stage = "phase17a_stage1_7axis"
            rc_s1, out_s1, dt_s1 = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase17a_eval_pipeline.py"),
                    "--out-dir",
                    str(OUT_DIR_17A),
                    "--vlm-model",
                    str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                    "--n-per-axis",
                    str(int(job.get("n_per_axis", 12))),
                    "--mode",
                    "7axis_only",
                ],
                timeout_s=float(job.get("timeout_s", 18000.0)),
                label="phase17a_stage1_7axis",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_s1 != 0:
                raise RuntimeError(f"phase17a Stage 1 (7axis_only) failed (rc={rc_s1}): {out_s1[-800:]}")

            current_stage = "phase17a_stage2_peg_spiral_res_rl"
            rc_s2, out_s2, dt_s2 = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase17a_eval_pipeline.py"),
                    "--out-dir",
                    str(OUT_DIR_17A),
                    "--peg-blind-n",
                    str(peg_blind_n),
                    "--peg-train-demos",
                    str(peg_train_demos),
                    "--peg-epochs",
                    str(peg_epochs),
                    "--peg-rl-steps",
                    str(peg_rl_steps),
                    "--mode",
                    "peg_only",
                    "--merge-from",
                    str(OUT_DIR_17A / "phase17a_7axis_partial.json"),
                ],
                timeout_s=10800.0,
                label="phase17a_stage2_peg_spiral_res_rl",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            dt_ev = dt_s1 + dt_s2
            if rc_s2 != 0:
                raise RuntimeError(f"phase17a Stage 2 (peg_only) failed (rc={rc_s2}): {out_s2[-800:]}")
        else:
            current_stage = f"phase17a_{mode}"
            rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase17a_eval_pipeline.py"),
                    "--out-dir",
                    str(OUT_DIR_17A),
                    "--vlm-model",
                    str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                    "--n-per-axis",
                    str(int(job.get("n_per_axis", 12))),
                    "--peg-blind-n",
                    str(peg_blind_n),
                    "--peg-train-demos",
                    str(peg_train_demos),
                    "--peg-epochs",
                    str(peg_epochs),
                    "--peg-rl-steps",
                    str(peg_rl_steps),
                    "--mode",
                    mode,
                ],
                timeout_s=float(job.get("timeout_s", 18000.0)),
                label=f"phase17a_{mode}",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_ev != 0:
                raise RuntimeError(f"phase17a_eval_pipeline ({mode}) failed (rc={rc_ev}): {out_ev[-800:]}")

        _stop_vram_logger(vram_log)
        vram_stopped = True

        if (OUT_DIR_17A / "phase17a_report.json").is_file() or (OUT_DIR_17A / "phase17a_7axis_partial.json").is_file():
            current_stage = "phase17a_preview"
            report_in = (
                OUT_DIR_17A / "phase17a_report.json"
                if (OUT_DIR_17A / "phase17a_report.json").is_file()
                else OUT_DIR_17A / "phase17a_7axis_partial.json"
            )
            preview_cmd = [
                py_bin,
                str(JEPA_DIR / "phase17a_make_preview.py"),
                "--report",
                str(report_in),
                "--out",
                str(OUT_DIR_17A / "phase17a_3layer_preview.png"),
            ]
            if vram_json_path.is_file():
                preview_cmd.extend(["--vram-json", str(vram_json_path)])
            rc_pv, out_pv, _ = run_cmd_streaming_hb(
                preview_cmd,
                timeout_s=120.0,
                label="phase17a_preview",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_pv != 0:
                raise RuntimeError(f"phase17a_make_preview failed (rc={rc_pv}): {out_pv[-400:]}")

        meta = {
            "phase": "17A",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "elapsed_s": round(dt_ev, 2),
            "base_sha256": base_sha,
            "env_meta": env_meta,
            "peg_rl_steps": peg_rl_steps,
            "uploader": "PacedDriveUploader17A",
            "backoff_schedule_s": list(RATE_LIMIT_BACKOFF_SCHEDULE_17A),
            "inter_file_pace_s": INTER_FILE_PACE_S_17A,
        }
        (OUT_DIR_17A / "phase17a_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for stale_fail in (FAILURE_DIAG_NAME_17A, FAILURE_MANIFEST_NAME_17A):
            (OUT_DIR_17A / stale_fail).unlink(missing_ok=True)
        succeeded = True
        return 0
    except Exception as exc:
        tb_txt = traceback.format_exc()
        print(f"[p17a_colab] FATAL ERROR in stage={current_stage}: {exc}\n{tb_txt}", file=sys.stderr, flush=True)
        try:
            diag = {
                "phase": "17A",
                "status": "FAIL",
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "failed_stage": current_stage,
                "elapsed_s": round(time.monotonic() - start_ts, 2),
                "gpu_info": gpu_info,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb_txt[-4000:],
            }
            (OUT_DIR_17A / FAILURE_DIAG_NAME_17A).write_text(json.dumps(diag, indent=2), encoding="utf-8")
        except Exception:
            pass
        raise
    finally:
        if not vram_stopped:
            try:
                _stop_vram_logger(vram_log)
            except Exception as exc_v:
                print(f"[p17a_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            target_manifest = "phase17a_manifest.sha256.json" if succeeded else FAILURE_MANIFEST_NAME_17A
            up_res = cli.upload_directory_verified_17a(
                OUT_DIR_17A,
                drive_base=drive_run_base,
                manifest_name=target_manifest,
            )
            upload_ok = bool(up_res.get("all_verified") and up_res.get("manifest_verified"))
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p17a_colab] Final verified upload FAILED: {exc_u}", flush=True)
        for sec in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            shred_secret_file(sec)
        time.sleep(float(PRE_UNASSIGN_SETTLE_S))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("Eval succeeded but final Google Drive upload FAILED (refusing rc=0)!")


__all__ = [
    "ASSET_DOWNLOAD_RETRIES_17A",
    "DRIVE_RUN_BASE_17A",
    "ENV_PACK_DOWNLOAD_TIMEOUT_S_17A",
    "ENV_PACK_EXTRACT_TIMEOUT_S_17A",
    "FAILURE_DIAG_NAME_17A",
    "FAILURE_MANIFEST_NAME_17A",
    "INTER_FILE_PACE_S_17A",
    "OUTER_UPLOAD_RETRY_ROUNDS_17A",
    "OUT_DIR_17A",
    "PacedDriveUploader17A",
    "RATE_LIMIT_BACKOFF_SCHEDULE_17A",
    "UPLOAD_MAX_RETRIES_17A",
    "UPLOAD_RETRY_COOLDOWN_S_17A",
    "write_shm_secret_0600",
]


if __name__ == "__main__":
    raise SystemExit(main())
