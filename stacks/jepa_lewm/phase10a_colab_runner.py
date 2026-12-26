#!/usr/bin/env python3
"""Phase 10A Blocking Foreground Colab Runner (A100 Standard / L4 >= 20 GiB Honest Tier; no __file__ safe).

Executes the complete Phase 10A Real 3D BG-Rand + Shard-Sequential GPU-Local Super-Batching +
Augmented-View-Consistent Dense 80-Token V-JEPA 2-AC 1.32B Distillation pipeline on Google Colab:
  1. Honest `>= 20 GiB` VRAM Gate (`assert_phase10a_vram_20gib(gpu_info)`): accepts A100 (40/80 GiB)
     OR L4 (22 GiB) cleanly — honestly logging actual GPU name/tier/VRAM (NEVER mislabeling L4 as
     A100!) — and fails fast BEFORE downloading packs/weights/datasets if `< 20 GiB`!
  2. Registers NVIDIA EGL (`10_nvidia.json`) & Vulkan (`nvidia_icd.json`) ICD manifests + `zstd`.
  3. Reuses all verified Stage M2 assets strictly via pure-Python Google Drive v3 REST (ZERO `rclone`
     binary, ZERO Drive FUSE, `validate_drive_target` blocking forbidden Drive roots, `>= 135 s` backoff,
     RAM-only `/dev/shm/.rclone_refresh.json` token refresh):
       - `env_packs/noble/emb-ms3-cu124.tar.zst` (`db94fd89...`)
       - `weights/dinov2-small/{config.json,model.safetensors}` (`ae1e99fc...`)
       - `weights/vjepa2/vjepa2-ac-vitg.pt` (`0b5e3c4b...`)
       - All `8/8` `datasets/*.h5.zst` + `.sha256.json` decompressed via `zstd -d` and SHA-256 verified!
  4. Runs `test_phase10a.py` preflight, `phase10a_vjepa2_spatial_4task.py` (`--shards-dir /content/scratch/p10a_shards`),
     and `phase10a_make_preview.py` (`jepa_v10_phase10a_preview.png`), writes `phase10a_manifest.sha256.json`,
     and uploads ALL artifacts with **3-try `30 s` cooldown + `1.5 s` pacing + post-upload size verification**
     to `gdrive:Embodied_AI_Cloud/runs/jepa_v10_4task/`.
  5. Unconditional `finally:` zero-shreds ALL secret files (`0x00` + `fsync` + `unlink`, NEVER gated on
     `auto_unassign`), sleeps `25.0 s` pre-unassign settle, and invokes `runtime.unassign()`!
"""

from __future__ import annotations

import configparser
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

SCRATCH_ROOT = Path("/content/scratch")
RCLONE_SHM_CONF = Path(os.environ.get("RCLONE_CONFIG", "/dev/shm/rclone.conf"))
RCLONE_REFRESH_CONF = Path("/dev/shm/.rclone_refresh.json")
FALLBACK_REFRESH_CONF = SCRATCH_ROOT / ".rclone_refresh.json"
DEFAULT_DRIVE_REMOTE = os.environ.get("EMBODIED_DRIVE_REMOTE", "gdrive:Embodied_AI_Cloud")
DEFAULT_RUN_DRIVE_REL = "Embodied_AI_Cloud/runs/jepa_v10_4task"

# Cumulative >= 135.0s QPS backoff on 403/429/5xx
RATE_LIMIT_BACKOFF_SCHEDULE_S: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 30.0)
MIN_VRAM_BYTES: int = 20 * (1024 ** 3)  # Accepts A100 (40/80 GiB) & L4 (22 GiB); rejects T4 (15 GiB) & CPU
UPLOAD_MAX_RETRIES: int = 3
UPLOAD_RETRY_COOLDOWN_S: float = 30.0
UPLOAD_INTER_FILE_PACE_S: float = 1.5
PRE_UNASSIGN_SETTLE_S: float = 25.0

ENV_DIR = SCRATCH_ROOT / "envs" / "emb-ms3-cu124"
ENV_PACK_DRIVE_REL = "Embodied_AI_Cloud/env_packs/noble/emb-ms3-cu124.tar.zst"
EXPECTED_ENV_PACK_SHA256 = "db94fd89453ad4cb24ebc8c9fada0b9e3dcc22873f9c3bbe22c75607a57ec72a"
EXPECTED_ENV_PACK_BYTES = 2889814132

EXPECTED_DINOV2_CONFIG_SHA256 = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"
EXPECTED_DINOV2_MODEL_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
EXPECTED_VJEPA2_VITG_SHA256 = "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b"
EXPECTED_VJEPA2_VITG_BYTES = 11760743310

CORE_4TASK_DATASETS: Tuple[str, ...] = (
    "jepa_ms3_stackcube_demos_p7_400_224.h5",
    "jepa_ms3_stackcube_forks_p6_224.h5",
    "jepa_ms3_pickcube_demos_p4_224.h5",
    "jepa_ms3_pickcube_forks_p4_224.h5",
    "jepa_ms3_pushcube_demos_p6_dv_224.h5",
    "jepa_ms3_pushcube_forks_p6_dv_224.h5",
    "jepa_ms3_pullcube_demos_p6_dv_224.h5",
    "jepa_ms3_pullcube_forks_p6_dv_224.h5",
)


def assert_phase10a_vram_20gib(gpu_info: Dict[str, Any]) -> Dict[str, Any]:
    """Honest >= 20 GiB VRAM gate (supports A100 Standard & L4 22 GiB; never mislabels L4 as A100!)."""
    vram_bytes = int(gpu_info.get("vram_bytes") or 0)
    gpu_avail = bool(gpu_info.get("gpu_available", False))
    if (not gpu_avail) or (vram_bytes < MIN_VRAM_BYTES):
        raise RuntimeError(
            f"PHASE 10A VRAM GATE FAIL-FAST: requires >= 20 GiB GPU (A100 or L4), "
            f"got gpu_name={gpu_info.get('gpu_name')!r}, tier={gpu_info.get('gpu_tier')!r}, "
            f"vram_gib={gpu_info.get('vram_gib')}, vram_bytes={vram_bytes}"
        )
    # Re-derive honest tier directly from gpu_name + vram_bytes so L4 can NEVER be mislabeled as A100!
    gpu_name = str(gpu_info.get("gpu_name") or "UNKNOWN_GPU")
    up = gpu_name.upper()
    vram_gib = round(vram_bytes / (1024.0 ** 3), 2)
    if "A100" in up and vram_gib >= 75.0:
        honest_tier = "A100_80GB"
    elif "A100" in up:
        honest_tier = "A100_40GB"
    elif "L4" in up:
        honest_tier = "L4"
    elif "H100" in up and vram_gib >= 75.0:
        honest_tier = "H100_80GB"
    else:
        honest_tier = str(gpu_info.get("gpu_tier") or f"OTHER_{gpu_name}")
    return {
        "gpu_name": gpu_name,
        "gpu_tier": honest_tier,
        "vram_gib": vram_gib,
        "vram_bytes": vram_bytes,
    }


def _ensure_scratch_symlink() -> None:
    """Bind `/scratch/embodied -> /content/scratch` so immutable default paths resolve cleanly on Colab."""
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    p_scratch = Path("/scratch")
    p_scratch.mkdir(parents=True, exist_ok=True)
    link = p_scratch / "embodied"
    if link.is_symlink():
        if os.readlink(link) != str(SCRATCH_ROOT):
            link.unlink()
            link.symlink_to(SCRATCH_ROOT)
    elif not link.exists():
        link.symlink_to(SCRATCH_ROOT)


def shred_secret_file(path: Path) -> bool:
    """Zero-overwrite (`0x00`) + fsync + unlink a secret file unconditionally."""
    try:
        if not path.exists():
            return False
        size = path.stat().st_size
        if size > 0:
            with path.open("r+b") as f:
                f.seek(0)
                f.write(b"\x00" * size)
                f.flush()
                os.fsync(f.fileno())
        path.unlink(missing_ok=True)
        return True
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        return False


class Phase10AGDriveClient(cer.GDriveV3Client):
    """Hardened pure-Python Drive v3 REST client for Phase 10A.

    Enforces:
      - `cer.validate_drive_target` on EVERY `download_file`, `upload_file`, and `upload_file_verified`
        (strictly `gdrive:Embodied_AI_Cloud/*`; blocks forbidden Drive roots with zero HTTP calls!).
      - Proactive RAM-only OAuth `access_token` reload from `/dev/shm/.rclone_refresh.json` with immediate zero-shred.
      - Cumulative `>= 135 s` 403/429/5xx backoff.
      - `3-try` with `30.0 s` cooldown + `1.5 s` inter-file pacing + post-upload remote byte-size verification!
    """

    def __init__(self, conf_path: Path = RCLONE_SHM_CONF, remote_section: str = "gdrive"):
        super().__init__(conf_path=conf_path, remote_section=remote_section)
        self._conf_path = conf_path
        self._remote_section = remote_section
        self._refreshed_count = 0
        self._current_token = self._read_token_from_file(conf_path, consume_and_shred=False) or ""

    def _read_token_from_file(self, path: Path, *, consume_and_shred: bool = False) -> Optional[str]:
        try:
            if not path.is_file() or path.stat().st_size == 0:
                return None
            try:
                os.chmod(path, 0o600)
            except Exception:
                pass
            raw = path.read_text(encoding="utf-8").strip()
            at = ""
            if raw.startswith("{"):
                tok = json.loads(raw)
                at = str(tok.get("access_token") or "").strip()
            else:
                cfg = configparser.ConfigParser()
                cfg.read_string(raw)
                if self._remote_section in cfg:
                    tok = json.loads(cfg[self._remote_section]["token"])
                    at = str(tok.get("access_token") or "").strip()
            if consume_and_shred:
                shred_secret_file(path)
            return at or None
        except Exception:
            if consume_and_shred:
                shred_secret_file(path)
            return None

    def _try_refresh_token(self) -> bool:
        for attempt in range(18):
            for candidate, do_shred in (
                (RCLONE_REFRESH_CONF, True),
                (FALLBACK_REFRESH_CONF, True),
                (self._conf_path, False),
            ):
                new_at = self._read_token_from_file(candidate, consume_and_shred=do_shred)
                if new_at and new_at != self._current_token:
                    self._sess.headers.update({"Authorization": f"Bearer {new_at}"})
                    self._current_token = new_at
                    self._refreshed_count += 1
                    print(
                        f"[p10a_colab:auth] Reloaded fresh minimal access_token from {candidate.name} "
                        f"(refresh #{self._refreshed_count})",
                        flush=True,
                    )
                    return True
            if attempt == 0:
                print("[p10a_colab:auth] HTTP 401 received; waiting up to 90s for Mac minimal token refresh...", flush=True)
            time.sleep(5.0)
        return False

    def _req(self, method: str, url: str, deadline: float, **kwargs: Any) -> Any:
        for cand_ref in (RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            fresh = self._read_token_from_file(cand_ref, consume_and_shred=True)
            if fresh and fresh != self._current_token:
                self._sess.headers.update({"Authorization": f"Bearer {fresh}"})
                self._current_token = fresh
                self._refreshed_count += 1
                print(
                    f"[p10a_colab:auth] Proactively loaded fresh minimal access_token (refresh #{self._refreshed_count})",
                    flush=True,
                )
                break

        last_err: Optional[Exception] = None
        max_attempts = len(RATE_LIMIT_BACKOFF_SCHEDULE_S) + 2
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
                    time.sleep(min(2.0 * (attempt + 1), max(0.5, deadline - time.perf_counter() - 2.0)))
                    continue
                raise
            if resp.status_code == 401 and self._try_refresh_token():
                continue
            if resp.status_code in (403, 429, 500, 502, 503, 504) and attempt < len(RATE_LIMIT_BACKOFF_SCHEDULE_S):
                wait_s = min(RATE_LIMIT_BACKOFF_SCHEDULE_S[attempt], max(0.5, deadline - time.perf_counter() - 2.0))
                if wait_s > 0.5:
                    print(
                        f"[p10a_colab:gdrive] HTTP {resp.status_code} backoff {wait_s:.1f}s "
                        f"(attempt {attempt + 1}/{len(RATE_LIMIT_BACKOFF_SCHEDULE_S)})...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
            return resp
        raise RuntimeError(f"GDrive REST failed after retries: {last_err}")

    def download_file(self, rel_path: str, dst_path: Path, deadline: float) -> int:
        cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
        return super().download_file(rel_path, dst_path, deadline)

    def verify_remote_file_size(self, file_id: str, expected_bytes: int, deadline: float) -> Dict[str, Any]:
        """Post-upload verification: query Drive v3 metadata and assert exact byte size & non-trashed state."""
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
        got_size = int(doc.get("size", -1))
        if got_size != int(expected_bytes):
            raise RuntimeError(
                f"Post-upload size mismatch on {doc.get('name')} (id={file_id}): "
                f"remote={got_size} != local={expected_bytes}"
            )
        return {"id": str(doc.get("id", file_id)), "name": str(doc.get("name", "")), "size": got_size, "verified": True}

    def upload_file(self, src_path: Path, rel_path: str, deadline: float, chunk_mib: int = 128) -> str:
        """Resumable upload with paced 128 MiB chunks & strict `validate_drive_target`."""
        cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
        parts = [p for p in rel_path.strip("/").split("/") if p]
        parent = self._ensure_folder(parts[:-1], deadline)
        name = parts[-1]
        existing_id = self._find_child(parent, name, deadline, folder_only=False)
        total_size = src_path.stat().st_size

        if existing_id:
            init_url = f"{self.UPLOAD_BASE}/files/{existing_id}?uploadType=resumable"
            init_method = "PATCH"
            meta: Dict[str, Any] = {"name": name}
        else:
            init_url = f"{self.UPLOAD_BASE}/files?uploadType=resumable"
            init_method = "POST"
            meta = {"name": name, "parents": [parent]}

        r_init = self._req(
            init_method,
            init_url,
            deadline,
            json=meta,
            headers={"X-Upload-Content-Length": str(total_size)},
        )
        if r_init.status_code not in (200, 201) or "Location" not in r_init.headers:
            raise RuntimeError(f"GDrive resumable init failed ({r_init.status_code}): {r_init.text[:200]}")
        upload_uri = r_init.headers["Location"]

        chunk_size = max(16, int(chunk_mib)) << 20
        t0 = time.perf_counter()
        last_hb = t0
        offset = 0
        with src_path.open("rb") as fin:
            if total_size == 0:
                r_up = self._req("PUT", upload_uri, deadline, data=b"", headers={"Content-Length": "0"})
                if r_up.status_code not in (200, 201):
                    raise RuntimeError(f"GDrive empty upload failed ({r_up.status_code}): {r_up.text[:200]}")
                return str(r_up.json().get("id", ""))
            while offset < total_size:
                if time.perf_counter() >= deadline:
                    raise TimeoutError(f"CIRCUIT BREAKER: GDrive upload exceeded deadline ({name})")
                buf = fin.read(chunk_size)
                end = offset + len(buf) - 1
                hdrs = {
                    "Content-Length": str(len(buf)),
                    "Content-Range": f"bytes {offset}-{end}/{total_size}",
                }
                r_up = self._req("PUT", upload_uri, deadline, data=buf, headers=hdrs)
                if r_up.status_code in (200, 201):
                    dt = max(time.perf_counter() - t0, 1e-3)
                    print(
                        f"[p10a_colab:ul] DONE {name} ({total_size / (1024**2):.1f} MiB in {dt:.1f}s = "
                        f"{(total_size / (1024**2)) / dt:.1f} MiB/s)",
                        flush=True,
                    )
                    return str(r_up.json().get("id", ""))
                if r_up.status_code == 308:
                    offset += len(buf)
                    now = time.perf_counter()
                    if now - last_hb >= 5.0:
                        mb_done = offset / (1024**2)
                        mb_tot = total_size / (1024**2)
                        spd = mb_done / max(now - t0, 1e-3)
                        print(
                            f"[p10a_colab:hb] gdrive_ul {name} ({mb_done:.1f}/{mb_tot:.1f} MiB, {spd:.1f} MiB/s)...",
                            flush=True,
                        )
                        last_hb = now
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"GDrive chunk upload failed ({r_up.status_code}): {r_up.text[:200]}")
        raise RuntimeError(f"GDrive upload ended without 200/201 for {name}")

    def upload_file_verified(
        self,
        src_path: Path,
        rel_path: str,
        deadline: float,
        *,
        chunk_mib: int = 128,
        max_retries: int = UPLOAD_MAX_RETRIES,
        retry_cooldown_s: float = UPLOAD_RETRY_COOLDOWN_S,
        inter_file_pace_s: float = UPLOAD_INTER_FILE_PACE_S,
    ) -> Dict[str, Any]:
        """Upload with strict `validate_drive_target`, 3-try `30s` cooldown, post-upload size check, & `1.5s` pacing."""
        cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
        expected_bytes = int(src_path.stat().st_size)
        last_err: Optional[Exception] = None
        for attempt in range(1, max(1, int(max_retries)) + 1):
            try:
                fid = self.upload_file(src_path, rel_path, deadline, chunk_mib=chunk_mib)
                ver = self.verify_remote_file_size(fid, expected_bytes, deadline)
                if float(inter_file_pace_s) > 0.0:
                    time.sleep(float(inter_file_pace_s))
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
                    f"[p10a_colab:ul] WARN attempt {attempt}/{max_retries} failed for {src_path.name}: {exc}",
                    flush=True,
                )
                if attempt < int(max_retries):
                    rem = deadline - time.perf_counter()
                    wait_s = min(float(retry_cooldown_s), max(0.0, rem - 5.0))
                    if wait_s > 0.0:
                        print(f"[p10a_colab:ul] Cooldown {wait_s:.1f}s before retry {attempt + 1}/{max_retries}...", flush=True)
                        time.sleep(wait_s)
        raise RuntimeError(f"Verified upload failed after {max_retries} attempts for {rel_path}: {last_err}")


def run_cmd_streaming_hb(
    cmd: List[str],
    *,
    timeout_s: float,
    label: str,
    env: Optional[Dict[str, str]] = None,
    heartbeat_s: float = 5.0,
    start_ts: float = 0.0,
    cu_rate: float = 13.08,
    cu_budget: float = 35.0,
) -> Tuple[int, str, float]:
    """Stream subprocess stdout/stderr with 5s IOPub heartbeats, hard timeout, & CU budget cap."""
    t0 = time.perf_counter()
    last_emit = t0
    tail_lines: List[str] = []
    q: "queue.Queue[Optional[str]]" = queue.Queue()

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line.rstrip("\r\n"))
        q.put(None)

    rt = threading.Thread(target=_reader, daemon=True)
    rt.start()

    eof = False
    while True:
        try:
            item = q.get(timeout=0.5)
            if item is None:
                eof = True
            else:
                print(item, flush=True)
                tail_lines.append(item)
                if len(tail_lines) > 120:
                    tail_lines.pop(0)
                last_emit = time.perf_counter()
        except queue.Empty:
            pass

        now = time.perf_counter()
        if start_ts > 0.0:
            cu_now = ((time.monotonic() - start_ts) / 3600.0) * cu_rate
            if cu_now >= cu_budget:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                raise RuntimeError(f"CU BUDGET CAP REACHED during '{label}': {cu_now:.3f} >= {cu_budget:.3f} CU")

        if (now - t0) >= timeout_s:
            proc.kill()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            raise TimeoutError(f"CIRCUIT BREAKER KILLED '{label}' after {timeout_s}s")

        if (now - last_emit) >= heartbeat_s:
            cu_est = ((time.monotonic() - start_ts) / 3600.0) * cu_rate if start_ts > 0.0 else 0.0
            print(f"[p10a_colab:hb] {label} running ({now - t0:.1f}s, est {cu_est:.3f} CU)...", flush=True)
            last_emit = now

        if eof and proc.poll() is not None:
            break

    rc = proc.wait()
    rt.join(timeout=2.0)
    return rc, "\n".join(tail_lines), round(time.perf_counter() - t0, 2)


class ColabVRAMLogger:
    """Honest 1 Hz nvidia-smi VRAM logger (always records actual GPU name/tier without A100 spoofing!)."""

    def __init__(self, json_path: Path, gpu_info: Dict[str, Any]):
        self.json_path = json_path
        self.gpu_info = gpu_info
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.vram_series: List[int] = []
        self.util_series: List[int] = []
        self.total_mib: int = int(round(float(gpu_info.get("vram_mib") or 0)))

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip().splitlines()[0]
                u_s, t_s, g_s = [x.strip() for x in out.split(",")]
                self.total_mib = int(t_s)
                self.vram_series.append(int(u_s))
                self.util_series.append(int(g_s))
            except Exception:
                pass
            self._stop.wait(1.0)

    def stop_and_save(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        tier_str = str(self.gpu_info.get("gpu_tier") or "UNKNOWN")
        name_str = str(self.gpu_info.get("gpu_name") or "UNKNOWN_GPU")
        summary = {
            "platform": f"colab_{tier_str.lower()}",
            "gpu_name": name_str,
            "gpu_tier": tier_str,
            "samples": len(self.vram_series),
            "gpu_total_mib": self.total_mib,
            "gpu_peak_mib": max(self.vram_series) if self.vram_series else 0,
            "gpu_mean_mib": round(sum(self.vram_series) / max(len(self.vram_series), 1), 1),
            "gpu_util_mean_pct": round(sum(self.util_series) / max(len(self.util_series), 1), 1),
        }
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def setup_system_vulkan_and_egl(start_ts: float, cu_rate: float, cu_budget: float) -> Dict[str, Any]:
    """Install zstd/Vulkan/EGL runtime libs & register NVIDIA EGL (`10_nvidia.json`) + Vulkan (`nvidia_icd.json`) ICDs."""
    pkgs = [
        "zstd", "libvulkan1", "vulkan-tools", "libegl1", "libgl1",
        "libgles2", "libglvnd0", "libglib2.0-0", "libsm6", "libxext6", "libxrender1",
    ]
    print(f"[p10a_colab:sys] Ensuring Vulkan/EGL/zstd libs: {pkgs}", flush=True)
    rc, out, _ = run_cmd_streaming_hb(
        ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq " + " ".join(pkgs)],
        timeout_s=180.0,
        label="apt_vulkan_egl_zstd",
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc != 0:
        raise RuntimeError(f"apt-get install failed (rc={rc}): {out[-400:]}")

    egl_so = next(
        (p for p in (Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"), Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0")) if p.exists()),
        None,
    )
    egl_icd_path = None
    if egl_so is not None:
        icd_dir = Path("/usr/share/glvnd/egl_vendor.d")
        icd_dir.mkdir(parents=True, exist_ok=True)
        egl_icd = icd_dir / "10_nvidia.json"
        egl_icd.write_text(
            json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(egl_so)}}, indent=4) + "\n",
            encoding="utf-8",
        )
        egl_icd_path = str(egl_icd)

    existing_vk_icds = [
        str(p) for d in (Path("/etc/vulkan/icd.d"), Path("/usr/share/vulkan/icd.d"))
        if d.is_dir()
        for p in sorted(d.glob("*.json"))
    ]
    glx_so = next(
        (p for p in (Path("/usr/lib64-nvidia/libGLX_nvidia.so.0"), Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")) if p.exists()),
        None,
    )
    vk_icd_path = None
    for cand in existing_vk_icds:
        if "nvidia" in Path(cand).name.lower():
            vk_icd_path = cand
            break
    if vk_icd_path is None and glx_so is not None:
        vk_dir = Path("/usr/share/vulkan/icd.d")
        vk_dir.mkdir(parents=True, exist_ok=True)
        vk_icd = vk_dir / "nvidia_icd.json"
        vk_icd.write_text(
            json.dumps(
                {"file_format_version": "1.0.0", "ICD": {"library_path": str(glx_so), "api_version": "1.3.280"}},
                indent=4,
            ) + "\n",
            encoding="utf-8",
        )
        vk_icd_path = str(vk_icd)

    return {
        "egl_so": str(egl_so) if egl_so else None,
        "egl_icd_path": egl_icd_path,
        "glx_so": str(glx_so) if glx_so else None,
        "vk_icd_path": vk_icd_path,
    }


def _sanitize_ld_library_path(env: Dict[str, str]) -> Dict[str, str]:
    out = dict(env)
    ld = out.get("LD_LIBRARY_PATH", "")
    if ld:
        out["LD_LIBRARY_PATH"] = ":".join(p for p in ld.split(":") if p and "/usr/local/cuda" not in p)
    return out


def restore_ms3_env_pack(
    cli: Phase10AGDriveClient,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Tuple[Path, Dict[str, Any]]:
    """Download, verify SHA-256 (`db94fd89...`), and unpack Stage M2 `emb-ms3-cu124.tar.zst`."""
    t0 = time.perf_counter()
    venv_py = ENV_DIR / "bin" / "python"
    if not venv_py.is_file():
        pack_local = SCRATCH_ROOT / "emb-ms3-cu124.tar.zst"
        print(f"[p10a_colab:env] Downloading {ENV_PACK_DRIVE_REL}...", flush=True)
        cli.download_file(ENV_PACK_DRIVE_REL, pack_local, time.perf_counter() + 480.0)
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
            timeout_s=240.0,
            label="extract_emb_ms3_env",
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
        "sys.path.insert(0, '/content/scratch/repos/vjepa2')\n"
        "from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant\n"
        "assert torch.cuda.is_available(), 'CUDA unavailable in emb-ms3-cu124'\n"
        "print('__P10A_VENV_OK__:' + json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
        "'mani_skill': mani_skill.__version__, 'timm': timm.__version__, 'gpu': torch.cuda.get_device_name(0)}), flush=True)\n"
    )
    ver_env = os.environ.copy()
    rc_v, out_v, _ = run_cmd_streaming_hb(
        [str(venv_py), "-c", probe_code],
        timeout_s=60.0,
        label="verify_emb_ms3_venv",
        env=ver_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    sanitized_ld = False
    if rc_v != 0:
        ver_env = _sanitize_ld_library_path(ver_env)
        rc_v, out_v, _ = run_cmd_streaming_hb(
            [str(venv_py), "-c", probe_code],
            timeout_s=60.0,
            label="verify_emb_ms3_venv_clean_ld",
            env=ver_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        sanitized_ld = True
    if rc_v != 0:
        raise RuntimeError(f"emb-ms3-cu124 verification failed: {out_v[-500:]}")
    ok_line = [ln for ln in out_v.splitlines() if ln.startswith("__P10A_VENV_OK__:")][-1]
    info = json.loads(ok_line.split(":", 1)[1])
    info["env_pack_sha256"] = EXPECTED_ENV_PACK_SHA256
    info["sanitized_ld_library_path"] = sanitized_ld
    info["restore_s"] = round(time.perf_counter() - t0, 2)
    return venv_py, info


def restore_weights_and_datasets(
    cli: Phase10AGDriveClient,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Dict[str, Any]:
    """Download & SHA-256 verify Stage M2 DINOv2-Small, V-JEPA 2-AC ViT-g, and all 8/8 4-task HDF5s."""
    t0 = time.perf_counter()
    report: Dict[str, Any] = {"weights": {}, "datasets": {}}

    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
    dino_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in (
        ("config.json", EXPECTED_DINOV2_CONFIG_SHA256),
        ("model.safetensors", EXPECTED_DINOV2_MODEL_SHA256),
    ):
        dst = dino_dir / fname
        if not (dst.is_file() and cer.sha256_file(dst) == exp_sha):
            cli.download_file(f"Embodied_AI_Cloud/weights/dinov2-small/{fname}", dst, time.perf_counter() + 240.0)
            got_sha = cer.sha256_file(dst)
            if got_sha != exp_sha:
                dst.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch on dinov2-small/{fname}: {got_sha} != {exp_sha}")
        report["weights"][f"dinov2-small/{fname}"] = {"path": str(dst), "sha256": exp_sha, "verified": True}

    vj_dst = SCRATCH_ROOT / "torch_cache" / "hub" / "checkpoints" / "vjepa2-ac-vitg.pt"
    vj_dst.parent.mkdir(parents=True, exist_ok=True)
    if not (vj_dst.is_file() and vj_dst.stat().st_size == EXPECTED_VJEPA2_VITG_BYTES and cer.sha256_file(vj_dst) == EXPECTED_VJEPA2_VITG_SHA256):
        print("[p10a_colab:w] Downloading vjepa2-ac-vitg.pt (11.76 GB) from Drive...", flush=True)
        cli.download_file("Embodied_AI_Cloud/weights/vjepa2/vjepa2-ac-vitg.pt", vj_dst, time.perf_counter() + 900.0)
        if vj_dst.stat().st_size != EXPECTED_VJEPA2_VITG_BYTES or cer.sha256_file(vj_dst) != EXPECTED_VJEPA2_VITG_SHA256:
            vj_dst.unlink(missing_ok=True)
            raise ValueError("vjepa2-ac-vitg.pt byte/SHA-256 mismatch!")
    report["weights"]["vjepa2-ac-vitg.pt"] = {
        "path": str(vj_dst),
        "bytes": EXPECTED_VJEPA2_VITG_BYTES,
        "sha256": EXPECTED_VJEPA2_VITG_SHA256,
        "verified": True,
    }

    ds_dir = SCRATCH_ROOT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    for fname in CORE_4TASK_DATASETS:
        h5_dst = ds_dir / fname
        meta_local = ds_dir / f"{fname}.zst.sha256.json"
        zst_local = ds_dir / f"{fname}.zst"
        cli.download_file(f"Embodied_AI_Cloud/datasets/{fname}.zst.sha256.json", meta_local, time.perf_counter() + 90.0)
        mdoc = json.loads(meta_local.read_text(encoding="utf-8"))
        exp_raw_sha = str(mdoc["raw_h5_sha256"]).lower()
        exp_zst_sha = str(mdoc.get("zst_sha256", "")).lower()

        if not (h5_dst.is_file() and cer.sha256_file(h5_dst) == exp_raw_sha):
            cli.download_file(f"Embodied_AI_Cloud/datasets/{fname}.zst", zst_local, time.perf_counter() + 480.0)
            if exp_zst_sha and cer.sha256_file(zst_local) != exp_zst_sha:
                zst_local.unlink(missing_ok=True)
                raise ValueError(f"{fname}.zst SHA-256 mismatch!")
            rc_d, out_d, _ = run_cmd_streaming_hb(
                ["zstd", "-d", "-f", "-T0", str(zst_local), "-o", str(h5_dst)],
                timeout_s=240.0,
                label=f"zstd_decompress_{fname}",
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            zst_local.unlink(missing_ok=True)
            if rc_d != 0 or not h5_dst.is_file():
                raise RuntimeError(f"zstd -d failed for {fname} (rc={rc_d}): {out_d[-400:]}")
            if cer.sha256_file(h5_dst) != exp_raw_sha:
                h5_dst.unlink(missing_ok=True)
                raise ValueError(f"Decompressed {fname} raw_h5_sha256 mismatch!")

        meta_local.unlink(missing_ok=True)
        report["datasets"][fname] = {
            "path": str(h5_dst),
            "bytes": int(h5_dst.stat().st_size),
            "raw_h5_sha256": exp_raw_sha,
            "verified": True,
        }

    report["total_restore_s"] = round(time.perf_counter() - t0, 2)
    return report


def _write_run_manifest(out_dir: Path, files: Sequence[Path]) -> Path:
    entries: Dict[str, Dict[str, Any]] = {}
    for fp in files:
        if fp.is_file():
            rel = str(fp.relative_to(out_dir)) if fp.is_relative_to(out_dir) else fp.name
            entries[rel] = {
                "bytes": int(fp.stat().st_size),
                "sha256": cer.sha256_file(fp),
            }
    mpath = out_dir / "phase10a_manifest.sha256.json"
    mpath.write_text(
        json.dumps(
            {
                "schema": "phase10a_manifest_sha256_v1",
                "phase": "10A",
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "files": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return mpath


def main() -> int:
    job_path = WORKSPACE / "phase10a_job.json"
    job = json.loads(job_path.read_text(encoding="utf-8")) if job_path.is_file() else {}
    session_name = str(job.get("session", "emb_p10a"))
    cu_budget = float(job.get("cu_budget_limit", 35.0))
    auto_unassign = bool(job.get("auto_unassign", True))
    quick_mode = bool(job.get("quick", False))
    flow_epochs = int(job.get("flow_epochs", 100))
    num_shards = int(job.get("num_shards", 8))
    drive_remote = cer.validate_drive_target(str(job.get("drive_remote", DEFAULT_DRIVE_REMOTE)))
    run_drive_rel = str(job.get("run_drive_rel", DEFAULT_RUN_DRIVE_REL)).strip("/")
    cer.validate_drive_target(f"gdrive:{run_drive_rel}")

    _ensure_scratch_symlink()
    run_dir = SCRATCH_ROOT / "runs" / "jepa_v10_4task"
    run_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = SCRATCH_ROOT / "p10a_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    start_ts = time.monotonic()
    gpu_info = cer.probe_gpu_honest()
    tier = str(gpu_info["gpu_tier"]) if gpu_info.get("gpu_available") else "CPU"
    cu_rate = float(
        job.get("cu_rate_per_hour")
        or {"H100_80GB": 18.0, "A100_80GB": 13.08, "A100_40GB": 10.0, "L4": 2.33, "T4": 1.17, "CPU": 0.26}.get(tier, 10.0)
    )

    vram_logger = ColabVRAMLogger(run_dir / "colab_vram_phase10a.json", gpu_info)
    if gpu_info.get("gpu_available"):
        vram_logger.start()

    report: Dict[str, Any] = {
        "status": "FAIL",
        "phase": "10A_Colab_4Task_Real3DBG_AugVJEPA2",
        "ts_start_utc": datetime.now(timezone.utc).isoformat(),
        "session": session_name,
        "gpu": gpu_info,
        "cu_budget_limit": cu_budget,
        "cu_rate_est_per_hr": cu_rate,
        "drive_remote": drive_remote,
        "run_drive_rel": f"gdrive:{run_drive_rel}",
        "steps": {},
        "error": None,
    }

    cli: Optional[Phase10AGDriveClient] = None
    try:
        # 1. Honest >= 20 GiB VRAM Gate BEFORE any downloads/installs (accepts A100 OR L4 honestly!)
        honest_hw = assert_phase10a_vram_20gib(gpu_info)
        report["honest_gpu_verified"] = honest_hw
        tier = honest_hw["gpu_tier"]
        print(
            f"[p10a_colab] START session={session_name} | HW={honest_hw['gpu_name']} "
            f"({honest_hw['vram_gib']} GiB, tier={tier}) | budget={cu_budget} CU @ {cu_rate} CU/hr",
            flush=True,
        )

        cli = Phase10AGDriveClient(RCLONE_SHM_CONF)

        def _publish_stage_progress(stage_name: str, extra: Optional[Dict[str, Any]] = None) -> None:
            prog = {
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "session": session_name,
                "stage": stage_name,
                "elapsed_s": round(time.monotonic() - start_ts, 2),
                "cu_spent_est": round(((time.monotonic() - start_ts) / 3600.0) * cu_rate, 4),
                "gpu_name": honest_hw["gpu_name"],
                "gpu_tier": tier,
                "vram_gib": honest_hw["vram_gib"],
            }
            if extra:
                prog["extra"] = extra
            p_loc = run_dir / "phase10a_stage_progress.json"
            p_loc.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")
            try:
                cli.upload_file_verified(
                    p_loc, f"{run_drive_rel}/phase10a_stage_progress.json", time.perf_counter() + 180.0, chunk_mib=128,
                )
            except Exception as _exc:
                print(f"[p10a_colab:prog] WARN stage upload '{stage_name}' failed: {_exc}", flush=True)

        # 2. Register NVIDIA EGL & Vulkan ICDs + zstd
        sys_gfx = setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)
        report["steps"]["system_vulkan_egl"] = sys_gfx

        # 3. Restore Stage M2 verified emb-ms3-cu124.tar.zst env pack
        venv_py, env_info = restore_ms3_env_pack(cli, start_ts, cu_rate, cu_budget)
        report["steps"]["env_pack"] = env_info
        _publish_stage_progress("env_pack_ready", {"timm": env_info.get("timm"), "restore_s": env_info.get("restore_s")})

        # 4. Restore Stage M2 verified DINOv2-Small, V-JEPA 2-AC ViT-g, and all 8/8 4-task HDF5s
        assets_info = restore_weights_and_datasets(cli, start_ts, cu_rate, cu_budget)
        report["steps"]["assets"] = assets_info
        _publish_stage_progress("assets_ready", {"total_restore_s": assets_info.get("total_restore_s")})

        run_env = os.environ.copy()
        if env_info.get("sanitized_ld_library_path"):
            run_env = _sanitize_ld_library_path(run_env)
        if sys_gfx.get("vk_icd_path"):
            run_env["VK_ICD_FILENAMES"] = sys_gfx["vk_icd_path"]
        if sys_gfx.get("egl_icd_path"):
            run_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = sys_gfx["egl_icd_path"]
        run_env["MPLBACKEND"] = "Agg"
        run_env["PYTHONUNBUFFERED"] = "1"
        run_env["PYTHONPATH"] = str(JEPA_DIR)

        # 5. Blocking preflight: full CPU torch test suite `test_phase10a.py` inside `emb-ms3-cu124` Python!
        rc_t10, out_t10, dt_t10 = run_cmd_streaming_hb(
            [str(venv_py), "-B", str(JEPA_DIR / "test_phase10a.py")],
            timeout_s=300.0,
            label="preflight_test_phase10a",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        report["steps"]["preflight_test_phase10a"] = {"rc": rc_t10, "elapsed_s": dt_t10}
        if rc_t10 != 0:
            raise RuntimeError(f"test_phase10a.py preflight FAILED (rc={rc_t10}): {out_t10[-2000:]}")
        _publish_stage_progress("preflight_passed", {"elapsed_s": dt_t10})

        # 6. Execute Phase 10A full pipeline
        p10a_cmd = [
            str(venv_py), "-B", str(JEPA_DIR / "phase10a_vjepa2_spatial_4task.py"),
            "--ds-dir", "/scratch/embodied/datasets",
            "--dinov2-dir", "/scratch/embodied/hf_cache/dinov2-small",
            "--vjepa2-ckpt", "/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt",
            "--shards-dir", str(shards_dir),
            "--out-dir", str(run_dir),
            "--num-shards", str(num_shards),
            "--flow-epochs", str(flow_epochs),
        ]
        if quick_mode:
            p10a_cmd.append("--quick")
        for extra_k, flag in (
            ("batch_size", "--batch-size"),
            ("lr", "--lr"),
            ("ode_steps", "--ode-steps"),
            ("lambda_invar", "--lambda-invar"),
            ("lambda_vjepa2", "--lambda-vjepa2"),
            ("seed", "--seed"),
        ):
            if extra_k in job and job[extra_k] is not None:
                p10a_cmd.extend([flag, str(job[extra_k])])

        rc_p10, out_p10, dt_p10 = run_cmd_streaming_hb(
            p10a_cmd,
            timeout_s=18000.0,
            label="phase10a_vjepa2_spatial_4task",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        report["steps"]["phase10a_pipeline"] = {"rc": rc_p10, "elapsed_s": dt_p10}
        if rc_p10 != 0:
            raise RuntimeError(f"phase10a_vjepa2_spatial_4task.py FAILED (rc={rc_p10}): {out_p10[-4000:]}")
        _publish_stage_progress("pipeline_complete", {"elapsed_s": dt_p10})

        rep10_path = run_dir / "phase10a_4task_vjepa2_report.json"
        if not rep10_path.is_file():
            raise FileNotFoundError(f"Expected Phase 10A report missing: {rep10_path}")

        # 7. Generate 4-panel publication-grade preview PNG (`jepa_v10_phase10a_preview.png`, < 1 MB)
        preview_png = run_dir / "jepa_v10_phase10a_preview.png"
        rc_pv, out_pv, dt_pv = run_cmd_streaming_hb(
            [
                str(venv_py), "-B", str(JEPA_DIR / "phase10a_make_preview.py"),
                "--report-10a", str(rep10_path),
                "--out-png", str(preview_png),
            ],
            timeout_s=120.0,
            label="phase10a_make_preview",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        report["steps"]["phase10a_make_preview"] = {"rc": rc_pv, "elapsed_s": dt_pv}
        if rc_pv != 0 or not preview_png.is_file():
            raise RuntimeError(f"phase10a_make_preview.py FAILED (rc={rc_pv}): {out_pv[-400:]}")

        report["vram_telemetry"] = vram_logger.stop_and_save()

        # 8. Build `phase10a_manifest.sha256.json` & upload ALL artifacts with 3-try 30s cooldown + 1.5s pace + post-upload verification!
        artifact_files: List[Path] = [
            rep10_path,
            preview_png,
            run_dir / "colab_vram_phase10a.json",
        ]
        sf_dir = run_dir / "spatial_flow_models"
        if sf_dir.is_dir():
            artifact_files.extend(sorted(sf_dir.glob("*.safetensors")))
        manifest_path = _write_run_manifest(run_dir, artifact_files)
        artifact_files.append(manifest_path)

        uploaded: Dict[str, Any] = {}
        for fp in artifact_files:
            if not fp.is_file():
                continue
            rel_sub = str(fp.relative_to(run_dir)).replace("\\", "/")
            dst_rel = f"{run_drive_rel}/{rel_sub}"
            uploaded[rel_sub] = cli.upload_file_verified(
                fp,
                dst_rel,
                time.perf_counter() + 600.0,
                chunk_mib=128,
                max_retries=UPLOAD_MAX_RETRIES,
                retry_cooldown_s=UPLOAD_RETRY_COOLDOWN_S,
                inter_file_pace_s=UPLOAD_INTER_FILE_PACE_S,
            )
        report["steps"]["uploaded_artifacts"] = uploaded
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        print(f"[p10a_colab] FATAL ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        if "vram_telemetry" not in report:
            try:
                report["vram_telemetry"] = vram_logger.stop_and_save()
            except Exception:
                pass
        elapsed_s = round(time.monotonic() - start_ts, 2)
        report["ts_end_utc"] = datetime.now(timezone.utc).isoformat()
        report["elapsed_s"] = elapsed_s
        report["cu_spent_est"] = round((elapsed_s / 3600.0) * cu_rate, 4)

        final_local = SCRATCH_ROOT / f"{session_name}_final_report.json"
        final_part = final_local.with_suffix(".json.tmp")
        final_part.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        if cli is not None:
            try:
                cli.upload_file_verified(
                    final_part,
                    f"{run_drive_rel}/phase10a_colab_runner_report.json",
                    time.perf_counter() + 240.0,
                    chunk_mib=128,
                    max_retries=UPLOAD_MAX_RETRIES,
                    retry_cooldown_s=UPLOAD_RETRY_COOLDOWN_S,
                    inter_file_pace_s=UPLOAD_INTER_FILE_PACE_S,
                )
            except Exception as exc:
                print(f"[p10a_colab] WARN: runner report upload failed: {exc}", file=sys.stderr, flush=True)

        # UNCONDITIONAL zero-overwrite + fsync + unlink ALL secret paths (NEVER gated on auto_unassign!)
        for secret_p in (
            RCLONE_SHM_CONF,
            RCLONE_REFRESH_CONF,
            FALLBACK_REFRESH_CONF,
            SCRATCH_ROOT / ".rclone_refresh.conf",
        ):
            shred_secret_file(secret_p)

        report["auto_unassign_invoked"] = auto_unassign
        final_part.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        final_part.replace(final_local)
        print("__EMBODIED_COLAB_FINAL__:" + json.dumps(report, ensure_ascii=False), flush=True)
        sys.stdout.flush()
        if auto_unassign:
            # 25.0s pre-unassign settle (> launcher's 20s HTTP REST poll cadence)
            time.sleep(PRE_UNASSIGN_SETTLE_S)
            cer.unassign_runtime()

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    _rc = main()
    if _rc != 0 or "__file__" in globals():
        raise SystemExit(_rc)
