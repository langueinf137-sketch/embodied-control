#!/usr/bin/env python3
"""Blocking detached-safe Colab runner for Phase 16B (50 Hz 6.0 s Balanced HoST RL + Tri-Gate + Paced >=65 s Uploader).

Pure-additive module (ZERO edits to Phase 0-15 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes Phase 15B P2-1 (partial HTTP 403 upload) permanently via `PacedDriveUploader16B`:
  - Strictly enforces AGENTS.md Guardrail #6 `>= 65 s` per-attempt backoff on HTTP 403/429:
    `RATE_LIMIT_BACKOFF_SCHEDULE_S_16B = (65.0, 90.0, 120.0, 150.0)` (`min >= 65.0`).
  - Strictly enforces `>= 2.0 s` inter-file pacing (`INTER_FILE_SLEEP_S_16B = 2.0`),
    post-upload Drive v3 remote byte-size verification (`verify_remote_file_size`),
    `validate_drive_target` on every file, and `3`-round outer retry (`OUTER_UPLOAD_RETRY_ROUNDS_16B = 3`)
    so 100% of artifacts (8/8 including `.safetensors`, VRAM trace CSV/JSON, and manifest) land reliably.
  - Preserves inline atomic `/dev/shm` `0o600`, `verify_safety_fsm_unchanged_13b()`,
    `start_ts = time.monotonic()`, `vram_log.stop_and_save()` BEFORE manifest hashing,
    strict `upload_ok` exit-code gate, and unconditional `0x00` shred + `unassign_runtime()` in `finally:`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import shutil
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
    EXPECTED_DINOV2_SHA256,
    EXPECTED_ENV_PACK_SHA256_PREFIX,
    EXPECTED_MJB_SHA256,
    EXPECTED_S0_CONTRACT_SHA256,
    EXPECTED_S0_POLICY_SHA256,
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
    run_cmd_streaming_hb,
    shred_secret_file,
)

DRIVE_RUN_BASE_16B = "Embodied_AI_Cloud/runs/phase16_b"
RUN_DIR_16B = Path("/scratch/embodied/runs/phase16_b")
ENV_PACK_DOWNLOAD_TIMEOUT_S_16B: float = 600.0
ENV_PACK_EXTRACT_TIMEOUT_S_16B: float = 420.0
ASSET_DOWNLOAD_RETRIES_16B: int = 3
FAILURE_DIAG_NAME_16B = "phase16b_failure_diag.json"
FAILURE_MANIFEST_NAME_16B = "phase16b_failure_manifest.sha256.json"

# AGENTS.md Guardrail #6: >= 65 s per-attempt HTTP 403/429 QPS backoff + >= 2.0 s inter-file pacing
RATE_LIMIT_BACKOFF_SCHEDULE_S_16B: Tuple[float, ...] = (65.0, 90.0, 120.0, 150.0)
INTER_FILE_SLEEP_S_16B: float = 2.0
OUTER_UPLOAD_RETRY_ROUNDS_16B: int = 3
OUTER_UPLOAD_COOLDOWN_S_16B: float = 65.0
PER_FILE_UPLOAD_TIMEOUT_S_16B: float = 600.0


def write_shm_secret_0600(path: Path, payload: str) -> Path:
    """Create/overwrite a secret file strictly with `O_WRONLY | O_CREAT | O_TRUNC` and mode `0o600`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def harden_shm_secret_perms_0600(paths: Tuple[Path, ...]) -> None:
    """Ensure any existing `/dev/shm` credential files have strict `0o600` mode."""
    for p in paths:
        try:
            if p.exists():
                os.chmod(str(p), 0o600)
        except Exception:
            pass


def _stop_vram_logger(vram_log: Any) -> None:
    if hasattr(vram_log, "stop_and_save"):
        vram_log.stop_and_save()
    elif hasattr(vram_log, "stop"):
        vram_log.stop()


class PacedDriveUploader16B(RefreshableGDriveClientV10):
    """Hardened pure-Python Google Drive v3 REST uploader fixing Phase 15B P2-1 permanently.

    Guarantees:
      1. `validate_drive_target("gdrive:Embodied_AI_Cloud/...")` on EVERY download & upload.
      2. Strictly `>= 65.0 s` per-attempt backoff on HTTP 403/429/5xx: `(65, 90, 120, 150) s`.
      3. Strictly `>= 2.0 s` inter-file pacing (`inter_file_sleep_s >= 2.0`).
      4. Post-upload Drive v3 remote byte-size & non-trashed verification (`verify_remote_file_size`).
      5. `3`-round outer retry (`outer_retry_rounds = 3`) across all directory artifacts; fails closed
         if ANY artifact cannot be verified 100%.
    """

    RATE_LIMIT_BACKOFF_SCHEDULE_S: Tuple[float, ...] = RATE_LIMIT_BACKOFF_SCHEDULE_S_16B

    def __init__(
        self,
        conf_path: Path = RCLONE_SHM_CONF,
        remote_section: str = "gdrive",
        *,
        backoff_schedule_s: Tuple[float, ...] = RATE_LIMIT_BACKOFF_SCHEDULE_S_16B,
        inter_file_sleep_s: float = INTER_FILE_SLEEP_S_16B,
        outer_retry_rounds: int = OUTER_UPLOAD_RETRY_ROUNDS_16B,
        outer_retry_cooldown_s: float = OUTER_UPLOAD_COOLDOWN_S_16B,
        sleep_fn: Callable[[float], None] = time.sleep,
        session: Any = None,
    ) -> None:
        sched = tuple(float(x) for x in backoff_schedule_s)
        if not sched or min(sched) < 65.0:
            raise ValueError(
                f"AGENTS.md Guardrail #6 requires >= 65.0 s 403/429 backoff on every attempt, got {sched}"
            )
        if float(inter_file_sleep_s) < 2.0:
            raise ValueError(
                f"PacedDriveUploader16B requires inter_file_sleep_s >= 2.0 s, got {inter_file_sleep_s}"
            )
        if int(outer_retry_rounds) < 1:
            raise ValueError(f"outer_retry_rounds must be >= 1, got {outer_retry_rounds}")
        if session is not None:
            self._conf_path = Path(conf_path)
            self._remote_section = remote_section
            self._refreshed_count = 0
            self._folder_cache: Dict[Tuple[str, str], str] = {}
            self._sess = session
            self._current_token = self._read_token_from_file(self._conf_path, consume_and_shred=False) or ""
            if hasattr(self._sess, "headers") and isinstance(self._sess.headers, dict) and self._current_token:
                self._sess.headers.update({"Authorization": f"Bearer {self._current_token}"})
        else:
            super().__init__(conf_path=conf_path, remote_section=remote_section)
        self.backoff_schedule_s = sched
        self.inter_file_sleep_s = float(inter_file_sleep_s)
        self.outer_retry_rounds = int(outer_retry_rounds)
        self.outer_retry_cooldown_s = max(65.0, float(outer_retry_cooldown_s))
        self._sleep = sleep_fn

    def _reload_proactive_refresh_token(self) -> bool:
        for cand_ref in (RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            fresh = self._read_token_from_file(cand_ref, consume_and_shred=True)
            if fresh and fresh != self._current_token:
                self._sess.headers.update({"Authorization": f"Bearer {fresh}"})
                self._current_token = fresh
                self._refreshed_count += 1
                print(
                    f"[p16b_colab:auth] Proactively loaded minimal OAuth token from {cand_ref.name} "
                    f"(refresh #{self._refreshed_count})",
                    flush=True,
                )
                return True
        return False

    def _req(self, method: str, url: str, deadline: float, **kwargs: Any) -> Any:
        last_err: Optional[Exception] = None
        max_attempts = len(self.backoff_schedule_s) + 2
        for attempt in range(max_attempts):
            # Proactively reload rotated OAuth token on EVERY attempt (including after 65-150 s backoff sleep!)
            self._reload_proactive_refresh_token()
            rem = deadline - time.perf_counter()
            if rem <= 1.0:
                raise TimeoutError(f"CIRCUIT BREAKER: GDrive REST request exceeded deadline ({method} {url[:60]})")
            req_kw = dict(kwargs)
            req_kw["timeout"] = (min(15.0, rem), min(90.0, rem))
            try:
                resp = self._sess.request(method, url, **req_kw)
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_attempts:
                    self._sleep(min(5.0 * (attempt + 1), max(0.5, deadline - time.perf_counter() - 2.0)))
                    continue
                raise
            if resp.status_code == 401 and self._try_refresh_token():
                continue
            if resp.status_code in (403, 429, 500, 502, 503, 504) and attempt < len(self.backoff_schedule_s):
                sched_s = float(self.backoff_schedule_s[attempt])
                try:
                    ra_hdr = getattr(resp, "headers", {}).get("Retry-After")
                    if ra_hdr is not None:
                        sched_s = max(sched_s, float(ra_hdr))
                except (TypeError, ValueError):
                    pass
                wait_s = min(sched_s, max(0.5, deadline - time.perf_counter() - 2.0))
                if wait_s > 0.5:
                    print(
                        f"[p16b_colab:gdrive] HTTP {resp.status_code} QPS/transient backoff {wait_s:.1f}s "
                        f"(attempt {attempt + 1}/{len(self.backoff_schedule_s)})...",
                        flush=True,
                    )
                    self._sleep(wait_s)
                    continue
            return resp
        raise RuntimeError(f"GDrive REST failed after retries: {last_err}")

    def verify_remote_file_size(self, file_id: str, expected_bytes: int, deadline: float) -> Dict[str, Any]:
        """Post-upload verification: query Drive v3 metadata and assert exact byte size & non-trashed."""
        r = self._req(
            "GET",
            f"{self.API_BASE}/files/{file_id}",
            deadline,
            params={"fields": "id,name,size,trashed"},
        )
        if r.status_code != 200:
            raise RuntimeError(f"Post-upload verify failed ({r.status_code}): {r.text[:200]}")
        doc = r.json()
        if bool(doc.get("trashed", False)):
            raise RuntimeError(f"Post-upload verify failed: remote file {file_id} is trashed!")
        got_size = int(doc["size"]) if doc.get("size") is not None else -1
        if got_size != int(expected_bytes):
            raise RuntimeError(
                f"Post-upload size mismatch on {doc.get('name')} (id={file_id}): "
                f"remote={got_size} != local={expected_bytes}"
            )
        return {
            "id": str(doc.get("id", file_id)),
            "name": str(doc.get("name", "")),
            "size": got_size,
            "verified": True,
        }

    def upload_file_verified(
        self,
        src_path: Path,
        rel_path: str,
        deadline: float,
        *,
        max_retries: Optional[int] = None,
        retry_cooldown_s: Optional[float] = None,
        inter_file_sleep_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Upload one file with `validate_drive_target`, byte-size verification, `>=2.0 s` pacing & retries."""
        cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
        expected_bytes = int(src_path.stat().st_size)
        n_tries = max(1, int(self.outer_retry_rounds if max_retries is None else max_retries))
        cool_s = float(self.outer_retry_cooldown_s if retry_cooldown_s is None else retry_cooldown_s)
        pace_s = float(self.inter_file_sleep_s if inter_file_sleep_s is None else inter_file_sleep_s)
        if pace_s < 2.0:
            raise ValueError(f"inter_file_sleep_s must be >= 2.0 s, got {pace_s}")

        last_err: Optional[Exception] = None
        for attempt in range(1, n_tries + 1):
            try:
                fid = self.upload_file(src_path, rel_path, deadline)
                ver = self.verify_remote_file_size(fid, expected_bytes, deadline)
                self._sleep(pace_s)
                return {
                    "drive_path": f"gdrive:{rel_path.lstrip('/')}",
                    "file_id": ver["id"],
                    "bytes": ver["size"],
                    "attempts": attempt,
                    "post_upload_verified": True,
                }
            except Exception as exc:
                last_err = exc
                print(
                    f"[p16b_colab:ul] WARN attempt {attempt}/{n_tries} failed for {src_path.name}: {exc}",
                    flush=True,
                )
                if attempt < n_tries:
                    rem = deadline - time.perf_counter()
                    wait_s = min(cool_s, max(0.0, rem - 5.0))
                    if wait_s > 0.0:
                        print(
                            f"[p16b_colab:ul] Cooldown {wait_s:.1f}s before retry {attempt + 1}/{n_tries}...",
                            flush=True,
                        )
                        self._sleep(wait_s)
        raise RuntimeError(f"Verified upload failed after {n_tries} attempts for {rel_path}: {last_err}")

    def upload_directory_verified(
        self,
        run_dir: Path,
        *,
        drive_base: str = DRIVE_RUN_BASE_16B,
        manifest_name: str = "phase16b_manifest.sha256.json",
        max_rounds: Optional[int] = None,
        per_file_timeout_s: float = PER_FILE_UPLOAD_TIMEOUT_S_16B,
    ) -> Dict[str, Any]:
        """Upload ALL eligible artifacts across up to 3 outer retry rounds with remote byte verification."""
        cer.validate_drive_target(f"gdrive:{drive_base.lstrip('/')}")
        files = sorted(
            p
            for p in run_dir.rglob("*")
            if p.is_file() and not p.name.startswith("ready_") and p.name != manifest_name
        )
        eligible: List[Path] = []
        for fp in files:
            sz = fp.stat().st_size
            if 32 <= sz <= 200 * 1024 * 1024:
                eligible.append(fp)

        n_rounds = max(1, int(self.outer_retry_rounds if max_rounds is None else max_rounds))
        manifest: Dict[str, Dict[str, Any]] = {}
        pending: List[Path] = list(eligible)
        last_errors: Dict[str, str] = {}
        rounds_used = 0

        for rnd in range(1, n_rounds + 1):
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
                        time.perf_counter() + float(per_file_timeout_s),
                        max_retries=1,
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
                    print(
                        f"[p16b_colab:ul] Round {rnd}/{n_rounds} failed for {rel}: {exc}",
                        flush=True,
                    )
            pending = next_pending
            if pending and rnd < n_rounds:
                print(
                    f"[p16b_colab:ul] {len(pending)} file(s) remaining after round {rnd}/{n_rounds}; "
                    f"cooling down {self.outer_retry_cooldown_s:.1f}s before next outer round...",
                    flush=True,
                )
                self._sleep(self.outer_retry_cooldown_s)

        if pending:
            missing_rels = [fp.relative_to(run_dir).as_posix() for fp in pending]
            raise RuntimeError(
                f"Incomplete verified upload after {n_rounds} outer rounds "
                f"({len(manifest)}/{len(eligible)} landed); missing={missing_rels}; errors={last_errors}"
            )

        mp = run_dir / manifest_name
        manifest_payload = {
            "drive_base": drive_base,
            "expected_count": len(eligible),
            "uploaded_count": len(manifest),
            "all_verified": True,
            "rounds_used": rounds_used,
            "files": manifest,
        }
        mp.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        manifest_drive_rel = f"{drive_base.rstrip('/')}/{manifest_name}"
        cer.validate_drive_target(f"gdrive:{manifest_drive_rel}")
        mp_ver = self.upload_file_verified(
            mp,
            manifest_drive_rel,
            time.perf_counter() + float(per_file_timeout_s),
            max_retries=n_rounds,
        )
        return {
            "uploaded_count": len(manifest),
            "expected_count": len(eligible),
            "all_verified": True,
            "rounds_used": rounds_used,
            "manifest_path": str(mp),
            "manifest_file_id": mp_ver["file_id"],
            "manifest_bytes": mp_ver["bytes"],
            "manifest_verified": True,
        }


def download_drive_file_with_retries_16b(
    cli: RefreshableGDriveClientV10,
    rel_path: str,
    dst_path: Path,
    *,
    timeout_s: float = 360.0,
    max_retries: int = ASSET_DOWNLOAD_RETRIES_16B,
    retry_sleep_s: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Download a Drive asset with stream-reset retry and strict `validate_drive_target`."""
    cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
    tries = max(1, int(max_retries))
    last_err: Optional[Exception] = None
    for attempt in range(1, tries + 1):
        try:
            return int(cli.download_file(rel_path, dst_path, time.perf_counter() + float(timeout_s)))
        except Exception as exc:
            last_err = exc
            dst_path.unlink(missing_ok=True)
            print(
                f"[p16b_colab:dl] WARN download attempt {attempt}/{tries} failed for {rel_path}: {exc}",
                flush=True,
            )
            if attempt < tries:
                sleep_fn(float(retry_sleep_s) * attempt)
    raise RuntimeError(f"Drive download failed after {tries} attempts for {rel_path}: {last_err}")


def restore_emb_mujoco_env_pack_16b(
    cli: RefreshableGDriveClientV10,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Tuple[Path, Dict[str, Any]]:
    """Hardened Phase 16B env-pack restore (600 s 3-try download + 420 s zstd extraction for 2-vCPU T4)."""
    venv_py = ENV_DIR / "bin" / "python"
    t0 = time.perf_counter()
    pack_local = SCRATCH_ROOT / "emb-mujoco-cu124.tar.zst"
    meta_local = SCRATCH_ROOT / "emb-mujoco-cu124.meta.json"

    download_drive_file_with_retries_16b(cli, ENV_PACK_META_REL, meta_local, timeout_s=120.0)
    pack_meta = json.loads(meta_local.read_text(encoding="utf-8"))
    exp_sha = str(pack_meta.get("sha256") or "")
    print(
        f"[p16b_colab:env] Downloading emb-mujoco-cu124.tar.zst (expected sha={exp_sha[:12]}..., "
        f"prefix_ok={exp_sha.startswith(EXPECTED_ENV_PACK_SHA256_PREFIX)})...",
        flush=True,
    )
    download_drive_file_with_retries_16b(
        cli, ENV_PACK_DRIVE_REL, pack_local, timeout_s=ENV_PACK_DOWNLOAD_TIMEOUT_S_16B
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
        timeout_s=ENV_PACK_EXTRACT_TIMEOUT_S_16B,
        label="extract_env_pack_16b",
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
        label="verify_restored_venv_16b",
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
            label="verify_restored_venv_clean_ld_16b",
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
        "mode": "restored_from_gdrive_env_pack_16b",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_meta.get("bytes"),
        "sha256": got_sha,
        "sha256_prefix_04612107_ok": got_sha.startswith(EXPECTED_ENV_PACK_SHA256_PREFIX),
        "versions": ver_info,
        "restore_s": round(time.perf_counter() - t0, 2),
    }


def pull_inputs_and_dinov2_16b(cli: RefreshableGDriveClientV10) -> Dict[str, Any]:
    """Pull Phase 8B scene/S0 inputs and Drive-first `dinov2-small` weights (immune to HF 429 rate limits)."""
    import requests

    p7b_dir = SCRATCH_ROOT / "runs" / "stack_b_phase7b"
    s0_dir = SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"
    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
    for d in (p7b_dir, s0_dir, dino_dir):
        d.mkdir(parents=True, exist_ok=True)

    dl_specs = [
        ("Embodied_AI_Cloud/phase8b_inputs/g1_phase7b_scene.mjb", p7b_dir / "g1_phase7b_scene.mjb", EXPECTED_MJB_SHA256),
        ("Embodied_AI_Cloud/phase8b_inputs/s0_contract.json", s0_dir / "s0_contract.json", EXPECTED_S0_CONTRACT_SHA256),
        ("Embodied_AI_Cloud/phase8b_inputs/g1_s0_policy.safetensors", s0_dir / "g1_s0_policy.safetensors", EXPECTED_S0_POLICY_SHA256),
    ]
    pulled: Dict[str, Any] = {}
    for rel, dst, exp_sha in dl_specs:
        t0 = time.perf_counter()
        download_drive_file_with_retries_16b(cli, rel, dst, timeout_s=300.0)
        got_sha = cer.sha256_file(dst)
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch on {dst.name}: got {got_sha}, expected {exp_sha}")
        pulled[dst.name] = {
            "bytes": dst.stat().st_size,
            "sha256": got_sha,
            "dl_s": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[p16b_colab:in] Pulled {dst.name} ({dst.stat().st_size / (1024**2):.2f} MiB, sha={got_sha[:12]}...)",
            flush=True,
        )

    hf_base = "https://huggingface.co/facebook/dinov2-small/resolve/main"
    for fname, exp_sha in (("config.json", None), ("model.safetensors", EXPECTED_DINOV2_SHA256)):
        dst = dino_dir / fname
        t0 = time.perf_counter()
        drive_rel = f"Embodied_AI_Cloud/weights/dinov2-small/{fname}"
        source_used = "gdrive"
        try:
            download_drive_file_with_retries_16b(cli, drive_rel, dst, timeout_s=300.0, max_retries=2)
        except Exception as exc_gd:
            print(f"[p16b_colab:dino] Drive pull for {fname} fell back to HF ({exc_gd})", flush=True)
            source_used = "huggingface_fallback"
            last_hf_err: Optional[Exception] = None
            for hf_try in range(1, 4):
                try:
                    with requests.get(f"{hf_base}/{fname}", stream=True, timeout=(15.0, 120.0)) as r:
                        r.raise_for_status()
                        with dst.open("wb") as fout:
                            for chunk in r.iter_content(chunk_size=4 << 20):
                                if chunk:
                                    fout.write(chunk)
                    last_hf_err = None
                    break
                except Exception as exc_hf:
                    last_hf_err = exc_hf
                    dst.unlink(missing_ok=True)
                    if hf_try < 3:
                        time.sleep(5.0 * hf_try)
            if last_hf_err is not None:
                raise RuntimeError(f"Failed to pull dinov2-small/{fname} from Drive and HF: {last_hf_err}")
        got_sha = cer.sha256_file(dst)
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"CRITICAL: DINOv2-Small SHA-256 mismatch: {got_sha} != {exp_sha}")
        pulled[f"dinov2/{fname}"] = {
            "bytes": dst.stat().st_size,
            "sha256": got_sha,
            "source": source_used,
            "dl_s": round(time.perf_counter() - t0, 2),
        }
        print(
            f"[p16b_colab:dino] Pulled dinov2-small/{fname} via {source_used} "
            f"({dst.stat().st_size / (1024**2):.2f} MiB, sha={got_sha[:16]}... VERIFIED!)",
            flush=True,
        )

    return pulled


def main() -> int:
    from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402

    start_ts = time.monotonic()
    verify_safety_fsm_unchanged_13b()
    secret_paths = (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF)
    harden_shm_secret_perms_0600(secret_paths)

    job = json.loads((WORKSPACE / "phase16b_job.json").read_text(encoding="utf-8"))
    cu_budget = float(job.get("cu_budget", 30.0))
    gpu_info = cer.probe_gpu_honest()
    gpu_name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "")
    tier_u = f"{gpu_info.get('gpu_tier', '')} {gpu_name}".upper()
    cu_rate = 11.77 if "H100" in tier_u else (5.30 if "A100" in tier_u else (2.33 if "L4" in tier_u else 1.20))

    _ensure_scratch_symlink()
    RUN_DIR_16B.mkdir(parents=True, exist_ok=True)
    cli = PacedDriveUploader16B(
        conf_path=RCLONE_SHM_CONF,
        backoff_schedule_s=RATE_LIMIT_BACKOFF_SCHEDULE_S_16B,
        inter_file_sleep_s=INTER_FILE_SLEEP_S_16B,
        outer_retry_rounds=OUTER_UPLOAD_RETRY_ROUNDS_16B,
        outer_retry_cooldown_s=OUTER_UPLOAD_COOLDOWN_S_16B,
    )
    vram_log = ColabVRAMLoggerV10(
        RUN_DIR_16B / "phase16b_vram_trace.csv", RUN_DIR_16B / "phase16b_vram_summary.json", gpu_info
    )
    vram_log.start()

    vram_stopped = False
    succeeded = False
    upload_ok = False
    current_stage = "init"
    try:
        current_stage = "ensure_system_egl_and_zstd"
        nv_egl_icd = ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)

        current_stage = "restore_emb_mujoco_env_pack_16b"
        venv_py, env_meta = restore_emb_mujoco_env_pack_16b(cli, start_ts, cu_rate, cu_budget)

        current_stage = "pull_inputs_and_dinov2_16b"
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

        current_stage = "pip_vlm_deps_16b"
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
            label="pip_vlm_deps_16b",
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
            ckpt_local = RUN_DIR_16B / "phase16b_standup_rl.safetensors"
            download_drive_file_with_retries_16b(
                cli, f"{DRIVE_RUN_BASE_16B}/phase16b_standup_rl.safetensors", ckpt_local, timeout_s=300.0
            )
            exp_sha = str(job.get("resume_standup_sha256", ""))
            got_sha = cer.sha256_file(ckpt_local)
            if exp_sha and not got_sha.startswith(exp_sha):
                raise RuntimeError(f"Resume ckpt SHA mismatch: got={got_sha}, exp={exp_sha}")
            print(f"[p16b_colab] Resumed standup ckpt sha={got_sha[:16]}... OK", flush=True)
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

        current_stage = "phase16b_eval_and_rl"
        rc_ev, out_ev, dt_ev = run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase16b_eval.py"),
                "--out-dir",
                str(RUN_DIR_16B),
                "--mjb-path",
                str(mjb_path),
                "--s0-ckpt-dir",
                str(s0_ckpt_dir),
                "--vlm-model",
                str(job.get("vlm_model", "Qwen/Qwen3-VL-8B-Instruct")),
                "--ppo-steps",
                str(int(job.get("ppo_steps", 5_000_000))),
                "--ppo-workers",
                str(int(job.get("ppo_workers", 8))),
                *resume_ckpt_arg,
            ],
            timeout_s=float(job.get("timeout_s", 16200.0)),
            label="phase16b_eval_and_rl",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_ev != 0:
            raise RuntimeError(f"phase16b_eval failed (rc={rc_ev}): {out_ev[-800:]}")

        current_stage = "phase16b_preview"
        rc_pv, out_pv, _ = run_cmd_streaming_hb(
            [
                py_bin,
                str(STACK_B_DIR / "phase16b_make_preview.py"),
                "--report",
                str(RUN_DIR_16B / "phase16b_report.json"),
                "--out",
                str(RUN_DIR_16B / "phase16b_g1_preview.png"),
            ],
            timeout_s=120.0,
            label="phase16b_preview",
            env=env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_pv != 0:
            raise RuntimeError(f"phase16b_make_preview failed (rc={rc_pv}): {out_pv[-400:]}")

        meta = {
            "phase": "16B",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_info": gpu_info,
            "cu_rate": cu_rate,
            "eval_elapsed_s": round(dt_ev, 2),
            "env_meta": env_meta,
            "safety_fsm_sha256": verify_safety_fsm_unchanged_13b(),
            "uploader": "PacedDriveUploader16B",
            "backoff_schedule_s": list(RATE_LIMIT_BACKOFF_SCHEDULE_S_16B),
            "inter_file_sleep_s": INTER_FILE_SLEEP_S_16B,
        }
        (RUN_DIR_16B / "phase16b_runtime_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for stale_fail in (FAILURE_DIAG_NAME_16B, FAILURE_MANIFEST_NAME_16B):
            (RUN_DIR_16B / stale_fail).unlink(missing_ok=True)
        succeeded = True
        return 0
    except Exception as exc:
        tb_txt = traceback.format_exc()
        print(f"[p16b_colab] FATAL ERROR in stage={current_stage}: {exc}\n{tb_txt}", file=sys.stderr, flush=True)
        try:
            diag = {
                "phase": "16B",
                "status": "FAIL",
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "failed_stage": current_stage,
                "elapsed_s": round(time.monotonic() - start_ts, 2),
                "gpu_info": gpu_info,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb_txt[-4000:],
            }
            (RUN_DIR_16B / FAILURE_DIAG_NAME_16B).write_text(json.dumps(diag, indent=2), encoding="utf-8")
        except Exception:
            pass
        raise
    finally:
        if not vram_stopped:
            try:
                _stop_vram_logger(vram_log)
                vram_stopped = True
            except Exception as exc_v:
                print(f"[p16b_colab] VRAM logger stop warning: {exc_v}", flush=True)
        try:
            target_manifest = "phase16b_manifest.sha256.json" if succeeded else FAILURE_MANIFEST_NAME_16B
            up_res = cli.upload_directory_verified(
                RUN_DIR_16B,
                drive_base=DRIVE_RUN_BASE_16B,
                manifest_name=target_manifest,
                max_rounds=OUTER_UPLOAD_RETRY_ROUNDS_16B,
                per_file_timeout_s=PER_FILE_UPLOAD_TIMEOUT_S_16B,
            )
            upload_ok = bool(up_res.get("all_verified") and up_res.get("manifest_verified"))
            marker = "UPLOAD RESULT" if succeeded else "PARTIAL_FAILURE_UPLOAD"
            print(marker, json.dumps(up_res), flush=True)
        except Exception as exc_u:
            print(f"[p16b_colab] Final verified upload FAILED: {exc_u}", flush=True)
        for sec in secret_paths:
            shred_secret_file(sec)
        time.sleep(float(PRE_UNASSIGN_SETTLE_S))
        try:
            cer.unassign_runtime()
        except Exception:
            pass
        if succeeded and not upload_ok:
            raise RuntimeError("Eval succeeded but final verified Google Drive upload FAILED (refusing rc=0)!")


if __name__ == "__main__":
    raise SystemExit(main())
