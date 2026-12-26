#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 16A (Peg Residual RL + True JEPA-CTS Adaptive-Gated FSM).

Pure additive Phase 16A module (ZERO edits to Phase 0-15 files or `stacks/stack_b/safety_fsm.py`).
Hardened security & resilience invariants:
  - `PacedDriveUploader16A`: enforces HTTP 403/429 backoff `>= 65 s` (`(65.0, 90.0, 120.0, 150.0)`)
    + `>= 2.0 s` inter-file pacing + `upload_file_verified` remote byte-size check to
    `gdrive:Embodied_AI_Cloud/runs/phase16_a/` (zero `rclone` binary; `validate_drive_target`
    enforced on every transfer).
  - Enforces inline atomic `/dev/shm` `os.open(..., os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)`
    + `os.fchmod(fd, 0o600)` + `os.fsync(fd)` + `os.replace(...)` for secret writes.
  - Calls `vram_log.stop_and_save()` BEFORE preview rendering & BEFORE manifest SHA-256 hashing.
  - Strict `upload_ok` exit-code gate: refuses `rc=0` if final Drive upload fails.
  - Unconditional `0x00` overwrite + `fsync` + `unlink` of all `/dev/shm` secrets + `runtime.unassign()` in `finally:`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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
    setup_system_vulkan_and_egl,
    shred_secret_file,
)

DRIVE_RUN_BASE_16A = "Embodied_AI_Cloud/runs/phase16_a"
BASE_P10A_DRIVE_REL = (
    "Embodied_AI_Cloud/runs/jepa_v10_4task/spatial_flow_models/flow_p10a_spatial_3dbg_ortho_v10.safetensors"
)
EXPECTED_P10A_SHA_PREFIX = "fdd49b36"
OUT_DIR_16A = Path("/scratch/embodied/runs/phase16_a")

# Unified Phase 16 >= 65 s HTTP 403/429 backoff schedule + >= 2.0 s inter-file pacing
RATE_LIMIT_BACKOFF_SCHEDULE_16A: Tuple[float, ...] = (65.0, 90.0, 120.0, 150.0)
INTER_FILE_PACE_S_16A: float = 2.0
UPLOAD_MAX_RETRIES_16A: int = 4
UPLOAD_RETRY_COOLDOWN_S_16A: float = 65.0


class PacedDriveUploader16A(Phase10AGDriveClient):
    """Unified Phase 16 pure-Python Drive v3 REST uploader with `>= 65 s` 403/429 backoff & `>= 2.0 s` pacing."""

    backoff_schedule_s: Tuple[float, ...] = RATE_LIMIT_BACKOFF_SCHEDULE_16A
    inter_file_pace_s: float = INTER_FILE_PACE_S_16A

    def _req(self, method: str, url: str, deadline: float, **kwargs: Any) -> Any:
        for cand_ref in (RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            fresh = self._read_token_from_file(cand_ref, consume_and_shred=True)
            if fresh and fresh != self._current_token:
                self._sess.headers.update({"Authorization": f"Bearer {fresh}"})
                self._current_token = fresh
                self._refreshed_count += 1
                print(
                    f"[p16a_colab:auth] Proactively loaded fresh minimal access_token (refresh #{self._refreshed_count})",
                    flush=True,
                )
                break

        last_err: Optional[Exception] = None
        sched = self.backoff_schedule_s
        max_attempts = len(sched) + 2
        for attempt in range(max_attempts):
            rem = deadline - time.perf_counter()
            if rem <= 1.0:
                raise TimeoutError(f"CIRCUIT BREAKER: GDrive REST exceeded deadline ({method} {url[:60]})")
            req_kw = dict(kwargs)
            req_kw["timeout"] = (min(20.0, rem), min(120.0, rem))
            try:
                resp = self._sess.request(method, url, **req_kw)
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_attempts:
                    time.sleep(min(5.0 * (attempt + 1), max(0.5, deadline - time.perf_counter() - 2.0)))
                    continue
                raise
            if resp.status_code == 401 and self._try_refresh_token():
                continue
            if resp.status_code in (403, 429, 500, 502, 503, 504) and attempt < len(sched):
                target_wait = float(sched[attempt])
                rem_after = max(0.5, deadline - time.perf_counter() - 2.0)
                wait_s = min(target_wait, rem_after)
                if wait_s > 0.5:
                    print(
                        f"[p16a_colab:gdrive] HTTP {resp.status_code} backoff {wait_s:.1f}s "
                        f"(attempt {attempt + 1}/{len(sched)})...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
            return resp
        raise RuntimeError(f"GDrive REST failed after retries: {last_err}")

    def upload_file_verified(
        self,
        src_path: Path,
        rel_path: str,
        deadline: float,
        *,
        chunk_mib: int = 128,
        max_retries: int = UPLOAD_MAX_RETRIES_16A,
        retry_cooldown_s: float = UPLOAD_RETRY_COOLDOWN_S_16A,
        inter_file_pace_s: float = INTER_FILE_PACE_S_16A,
    ) -> Dict[str, Any]:
        """Upload with strict `validate_drive_target`, `>= 65 s` cooldown, `>= 2.0 s` pacing & remote byte verify."""
        cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
        pace = max(float(inter_file_pace_s), float(INTER_FILE_PACE_S_16A))
        cooldown = max(float(retry_cooldown_s), float(UPLOAD_RETRY_COOLDOWN_S_16A))
        return super().upload_file_verified(
            src_path,
            rel_path,
            deadline,
            chunk_mib=chunk_mib,
            max_retries=max(1, int(max_retries)),
            retry_cooldown_s=cooldown,
            inter_file_pace_s=pace,
        )


def write_shm_secret_0600(path: Path, payload: str) -> Path:
    """Write a secret file atomically with strict `0o600` permissions using `os.open` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f"{path.name}.tmp")
    fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp_p), str(path))
    return path


def _harden_existing_shm_secret_modes() -> None:
    for sec in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
        try:
            if sec.exists():
                os.chmod(sec, 0o600)
        except Exception:
            pass


def _stop_vram_logger(vram_log: Any) -> None:
    if hasattr(vram_log, "stop_and_save"):
        summary = vram_log.stop_and_save()
        try:
            series = list(getattr(vram_log, "vram_series", []) or [])
            jp = getattr(vram_log, "json_path", None)
            if isinstance(summary, dict) and jp is not None and Path(jp).is_file() and series:
                step = max(1, len(series) // 300)
                summary["vram_series_mib"] = series[::step]
                Path(jp).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except Exception:
            pass
    elif hasattr(vram_log, "stop"):
        vram_log.stop()


def _upload_16a(cli: PacedDriveUploader16A, run_dir: Path) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {}
    for fp in sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "phase16a_manifest.sha256.json"):
        if fp.stat().st_size > 200 * 1024 * 1024:
            continue
        rel = fp.relative_to(run_dir).as_posix()
        sha = cer.sha256_file(fp)
        drive_rel = f"{DRIVE_RUN_BASE_16A}/{rel}"
        cer.validate_drive_target(f"gdrive:{drive_rel}")
        cli.upload_file_verified(
            fp,
            drive_rel,
            time.perf_counter() + 900.0,
            max_retries=UPLOAD_MAX_RETRIES_16A,
            retry_cooldown_s=UPLOAD_RETRY_COOLDOWN_S_16A,
            inter_file_pace_s=INTER_FILE_PACE_S_16A,
        )
        manifest[rel] = {"bytes": int(fp.stat().st_size), "sha256": sha}
    mp = run_dir / "phase16a_manifest.sha256.json"
    mp.write_text(json.dumps({"drive_base": DRIVE_RUN_BASE_16A, "files": manifest}, indent=2), encoding="utf-8")
    cer.validate_drive_target(f"gdrive:{DRIVE_RUN_BASE_16A}/phase16a_manifest.sha256.json")
    cli.upload_file_verified(
        mp,
        f"{DRIVE_RUN_BASE_16A}/phase16a_manifest.sha256.json",
        time.perf_counter() + 600.0,
        max_retries=UPLOAD_MAX_RETRIES_16A,
        retry_cooldown_s=UPLOAD_RETRY_COOLDOWN_S_16A,
        inter_file_pace_s=INTER_FILE_PACE_S_16A,
    )
    return {"uploaded_count": len(manifest), "drive_base": DRIVE_RUN_BASE_16A}


def main() -> int:
    start_ts = time.monotonic()
    _harden_existing_shm_secret_modes()
    job = json.loads((WORKSPACE / "phase16a_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 26.0))
    gpu_info = cer.probe_gpu_honest()
    gpu_name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_name}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.20))

    _ensure_scratch_symlink()
    OUT_DIR_16A.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader16A(conf_path=RCLONE_SHM_CONF)
    vram_json_path = OUT_DIR_16A / "phase16a_vram.json"
    vram_log = ColabVRAMLogger(vram_json_path, gpu_info)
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
            cer.validate_drive_target(f"gdrive:Embodied_AI_Cloud/weights/dinov2-small/{fn}")
            cli.download_file(f"Embodied_AI_Cloud/weights/dinov2-small/{fn}", dino_dir / fn, time.perf_counter() + 300.0)
        base_ckpt = SCRATCH_ROOT / "p12a_base" / "flow_p10a_spatial_3dbg_ortho_v10.safetensors"
        base_ckpt.parent.mkdir(parents=True, exist_ok=True)
        cer.validate_drive_target(f"gdrive:{BASE_P10A_DRIVE_REL}")
        cli.download_file(BASE_P10A_DRIVE_REL, base_ckpt, time.perf_counter() + 360.0)
        base_sha = cer.sha256_file(base_ckpt)
        if not base_sha.startswith(EXPECTED_P10A_SHA_PREFIX):
            raise RuntimeError(f"Frozen Phase 10A base SHA mismatch: {base_sha}")

        env = _sanitize_ld_library_path(os.environ.copy())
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
            label="pip_vlm_deps_16a",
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
        peg_rl_steps = int(job.get("peg_rl_steps", 16000))
        peg_blind_n = int(job.get("peg_blind_n", 24))

        if mode == "full":
            # Stage 1: 7-axis symmetric fault + True JEPA-CTS Adaptive-Gated FSM evaluation
            rc_s1, out_s1, dt_s1 = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase16a_eval_pipeline.py"),
                    "--out-dir",
                    str(OUT_DIR_16A),
                    "--vlm-model",
                    str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                    "--n-per-axis",
                    str(int(job.get("n_per_axis", 12))),
                    "--mode",
                    "7axis_only",
                ],
                timeout_s=float(job.get("timeout_s", 14400.0)),
                label="phase16a_stage1_7axis",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_s1 != 0:
                raise RuntimeError(f"phase16a Stage 1 (7axis_only) failed (rc={rc_s1}): {out_s1[-800:]}")

            # Stage 2: Isolated OS process PegInsertionSide-v1 BC Base + Online Residual RL + 3-Arm Blind Eval
            rc_s2, out_s2, dt_s2 = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase16a_eval_pipeline.py"),
                    "--out-dir",
                    str(OUT_DIR_16A),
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
                    str(OUT_DIR_16A / "phase16a_7axis_partial.json"),
                ],
                timeout_s=7200.0,
                label="phase16a_stage2_peg_res_rl",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            dt_ev = dt_s1 + dt_s2
            if rc_s2 != 0:
                print(
                    f"[p16a_colab] Stage 2 (peg_only) exited rc={rc_s2}; recording honest status in report.",
                    flush=True,
                )
                partial_p = OUT_DIR_16A / "phase16a_7axis_partial.json"
                if partial_p.is_file():
                    merged = json.loads(partial_p.read_text(encoding="utf-8"))
                    merged["peg_insertion_paired"] = {
                        "task": "PegInsertionSide-v1",
                        "status": f"PEG_SUBPROCESS_RC_{rc_s2}",
                        "rc": int(rc_s2),
                    }
                    (OUT_DIR_16A / "phase16a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
                else:
                    raise RuntimeError(
                        f"phase16a Stage 2 failed (rc={rc_s2}) and Stage 1 partial missing: {out_s2[-800:]}"
                    )
        else:
            rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
                [
                    py_bin,
                    str(JEPA_DIR / "phase16a_eval_pipeline.py"),
                    "--out-dir",
                    str(OUT_DIR_16A),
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
                timeout_s=float(job.get("timeout_s", 14400.0)),
                label=f"phase16a_{mode}",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_ev != 0:
                raise RuntimeError(f"phase16a_eval_pipeline ({mode}) failed (rc={rc_ev}): {out_ev[-800:]}")

        # Flush VRAM trace snapshot before preview rendering & manifest SHA-256 hashing
        _stop_vram_logger(vram_log)

        if mode != "peg_only":
            report_in = (
                OUT_DIR_16A / "phase16a_report.json"
                if (OUT_DIR_16A / "phase16a_report.json").is_file()
                else OUT_DIR_16A / "phase16a_7axis_partial.json"
            )
            preview_cmd = [
                py_bin,
                str(JEPA_DIR / "phase16a_make_preview.py"),
                "--report",
                str(report_in),
                "--out",
                str(OUT_DIR_16A / "phase16a_3layer_preview.png"),
            ]
            if vram_json_path.is_file():
                preview_cmd.extend(["--vram-json", str(vram_json_path)])
            run_cmd_streaming_hb(
                preview_cmd,
                timeout_s=120.0,
                label="phase16a_preview",
                env=env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )

        meta = {
            "phase": "16A",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "elapsed_s": round(dt_ev, 2),
            "base_sha256": base_sha,
            "env_meta": env_meta,
            "peg_rl_steps": peg_rl_steps,
            "backoff_schedule_s": list(RATE_LIMIT_BACKOFF_SCHEDULE_16A),
            "inter_file_pace_s": INTER_FILE_PACE_S_16A,
        }
        (OUT_DIR_16A / "phase16a_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        succeeded = True
        return 0
    finally:
        try:
            _stop_vram_logger(vram_log)
        except Exception as exc_v:
            print(f"[p16a_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            up_res = _upload_16a(cli, OUT_DIR_16A)
            upload_ok = True
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p16a_colab] Final upload FAILED: {exc_u}", flush=True)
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
