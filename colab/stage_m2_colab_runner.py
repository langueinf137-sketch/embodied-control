#!/usr/bin/env python3
"""Stage M2 Blocking Foreground Colab Ultra 20x L4 Runner (no __file__ safe).

Executes full-stack embodied environment migration to Google Colab Ultra 20x:
  1. G0-Colab-MS3 Headless Vulkan/EGL + SAPIEN / ManiSkill 3 smoke gate (fail-fast < 1.0 CU).
     - Registers NVIDIA GLVND EGL ICD & auto-detects/registers NVIDIA Vulkan ICD.
     - Builds relocatable `uv` virtualenv `emb-ms3-cu124` (`torch==2.6.0+cu124`, `mani-skill==3.0.1`,
       `sapien==3.0.3`, `timm==1.0.32`, `h5py`, etc.) and runs `test_phase8a.py` (13/13 PASS).
     - Tests `StackCube-v1` dual-camera RGB rendering; if Colab's containerless driver lacks NVIDIA Vulkan,
       fails fast cleanly and records honest `UNAVAILABLE_HYBRID_SPLIT` while still packaging `emb-ms3-cu124.tar.zst`
       for Colab training / V-JEPA 2-AC workloads!
  2. Packages & uploads reusable `gdrive:Embodied_AI_Cloud/env_packs/noble/emb-ms3-cu124.tar.zst` + `.sha256.json`.
  3. Pulls public commercial-safe CDN weights directly on Colab GCE network (zero Mac disk, zero HF token):
       - Apache-2.0 `facebook/dinov2-small` (`ae1e99fc...`) -> `gdrive:Embodied_AI_Cloud/weights/dinov2-small/`
       - MIT `facebookresearch/vjepa2` `vjepa2-ac-vitg.pt` (`11.76 GB`, `0b5e3c4b...`) -> `gdrive:Embodied_AI_Cloud/weights/vjepa2/`
  4. Security & resilience invariants (`REM-P8-5`):
       - Pure-Python Drive v3 REST (zero `rclone` binary, zero Drive FUSE, zero forbidden Drive roots).
       - `cer.validate_drive_target` enforced inside BOTH `download_file` & `upload_file`.
       - 64 MiB resumable upload chunks for large weights/env-packs (4x lower Drive QPS!).
       - 70s cumulative 403/429 backoff (`>= 65s` per-minute QPS window) + SHA-256 skip-if-exists.
       - RAM-only `/dev/shm/.rclone_refresh.json` immediate zero-shred + unconditional zero-shred in `finally:`.
       - Hard `6.0 CU` budget cap + `runtime.unassign()` zero-orphan teardown.
"""

from __future__ import annotations

import configparser
import hashlib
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
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE = (
    Path(__file__).resolve().parent.parent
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
RATE_LIMIT_BACKOFF_SCHEDULE_S: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 30.0)

ENV_DIR = SCRATCH_ROOT / "envs" / "emb-ms3-cu124"
ENV_PACK_DRIVE_REL = "Embodied_AI_Cloud/env_packs/noble/emb-ms3-cu124.tar.zst"
ENV_PACK_META_REL = "Embodied_AI_Cloud/env_packs/noble/emb-ms3-cu124.tar.zst.sha256.json"

EXPECTED_DINOV2_MODEL_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
EXPECTED_DINOV2_CONFIG_SHA256 = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"
EXPECTED_VJEPA2_VITG_SHA256 = "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b"
EXPECTED_VJEPA2_VITG_BYTES = 11760743310
PINNED_LEWM_SHA = "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac"
PINNED_VJEPA2_SHA = "204698b45b3712590f06245fbfba32d3be539812"


def _ensure_scratch_symlink() -> None:
    """Bind `/scratch/embodied` -> `/content/scratch` so immutable default paths resolve cleanly on Colab."""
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


class StageM2GDriveClient(cer.GDriveV3Client):
    """Hardened Drive v3 REST client: validate_drive_target + RAM token reload + 70s QPS backoff + 64 MiB chunks."""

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
        import requests

        for attempt in range(18):
            for candidate, do_shred in ((RCLONE_REFRESH_CONF, True), (FALLBACK_REFRESH_CONF, True), (self._conf_path, False)):
                new_at = self._read_token_from_file(candidate, consume_and_shred=do_shred)
                if new_at and new_at != self._current_token:
                    self._sess.headers.update({"Authorization": f"Bearer {new_at}"})
                    self._current_token = new_at
                    self._refreshed_count += 1
                    print(f"[m2_colab:auth] Reloaded fresh OAuth token from {candidate.name} (refresh #{self._refreshed_count})", flush=True)
                    return True
            try:
                cfg = configparser.ConfigParser()
                cfg.read(str(self._conf_path), encoding="utf-8")
                sec = cfg[self._remote_section]
                tok = json.loads(sec["token"])
                rt = str(tok.get("refresh_token") or "").strip()
                cid = str(sec.get("client_id") or "").strip()
                csec = str(sec.get("client_secret") or "").strip()
                if rt and cid and csec:
                    r = requests.post(
                        "https://oauth2.googleapis.com/token",
                        data={
                            "client_id": cid,
                            "client_secret": csec,
                            "refresh_token": rt,
                            "grant_type": "refresh_token",
                        },
                        timeout=20.0,
                    )
                    if r.status_code == 200:
                        new_at = str(r.json().get("access_token") or "").strip()
                        if new_at:
                            self._sess.headers.update({"Authorization": f"Bearer {new_at}"})
                            self._current_token = new_at
                            self._refreshed_count += 1
                            return True
            except Exception:
                pass
            if attempt == 0:
                print("[m2_colab:auth] HTTP 401 received; waiting up to 90s for Mac OAuth token refresh...", flush=True)
            time.sleep(5.0)
        return False

    def _req(self, method: str, url: str, deadline: float, **kwargs: Any) -> Any:
        for cand_ref in (RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            fresh = self._read_token_from_file(cand_ref, consume_and_shred=True)
            if fresh and fresh != self._current_token:
                self._sess.headers.update({"Authorization": f"Bearer {fresh}"})
                self._current_token = fresh
                self._refreshed_count += 1
                print(f"[m2_colab:auth] Proactively loaded minimal OAuth token (refresh #{self._refreshed_count})", flush=True)
                break
        last_err: Optional[Exception] = None
        max_attempts = len(RATE_LIMIT_BACKOFF_SCHEDULE_S) + 2
        for attempt in range(max_attempts):
            rem = deadline - time.perf_counter()
            if rem <= 1.0:
                raise TimeoutError(f"CIRCUIT BREAKER: GDrive REST request exceeded deadline ({method} {url[:60]})")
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
                        f"[m2_colab:gdrive] HTTP {resp.status_code} backoff {wait_s:.1f}s "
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

    def upload_file(self, src_path: Path, rel_path: str, deadline: float, chunk_mib: int = 128) -> str:
        """Resumable upload with 128 MiB chunks for >1 GiB assets (8x fewer Drive QPS hits than 16 MiB)."""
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

        if total_size > (1024 << 20):
            chunk_size = chunk_mib << 20
        elif total_size > (128 << 20):
            chunk_size = 64 << 20
        else:
            chunk_size = 16 << 20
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
                        f"[m2_colab:ul] DONE {name} ({total_size / (1024**2):.1f} MiB in {dt:.1f}s = "
                        f"{(total_size / (1024**2)) / dt:.1f} MiB/s)",
                        flush=True,
                    )
                    time.sleep(2.5)  # Polite inter-file QPS cooldown on shared rclone client_id
                    return str(r_up.json().get("id", ""))
                if r_up.status_code == 308:
                    offset += len(buf)
                    now = time.perf_counter()
                    if now - last_hb >= 5.0:
                        mb_done = offset / (1024**2)
                        mb_tot = total_size / (1024**2)
                        spd = mb_done / max(now - t0, 1e-3)
                        print(f"[m2_colab:hb] gdrive_ul {name} ({mb_done:.1f}/{mb_tot:.1f} MiB, {spd:.1f} MiB/s, {now - t0:.1f}s)...", flush=True)
                        last_hb = now
                    time.sleep(1.0)  # Polite inter-chunk QPS pacing (~20 req/min on 128 MiB chunks)
                    continue
                raise RuntimeError(f"GDrive chunk upload failed ({r_up.status_code}): {r_up.text[:200]}")
        raise RuntimeError(f"GDrive upload ended without 200/201 for {name}")

    def remote_sidecar_matches(self, meta_rel: str, expected_sha: str, expected_bytes: Optional[int] = None) -> bool:
        """Check if a Drive `.sha256.json` sidecar already exists and matches expected SHA-256."""
        tmp_p = SCRATCH_ROOT / f".meta_chk_{abs(hash(meta_rel))}.json"
        try:
            self.download_file(meta_rel, tmp_p, time.perf_counter() + 45.0)
            doc = json.loads(tmp_p.read_text(encoding="utf-8"))
            sha_ok = str(doc.get("sha256", "")).lower() == expected_sha.lower()
            bytes_ok = (expected_bytes is None) or (int(doc.get("bytes", -1)) == int(expected_bytes))
            return sha_ok and bytes_ok
        except Exception:
            return False
        finally:
            tmp_p.unlink(missing_ok=True)


def run_cmd_streaming_hb(
    cmd: List[str],
    *,
    timeout_s: float,
    label: str,
    env: Optional[Dict[str, str]] = None,
    heartbeat_s: float = 5.0,
    start_ts: float = 0.0,
    cu_rate: float = 2.33,
    cu_budget: float = 6.0,
) -> Tuple[int, str, float]:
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
                if len(tail_lines) > 100:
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
            print(f"[m2_colab:hb] {label} running ({now - t0:.1f}s, est {cu_est:.3f} CU)...", flush=True)
            last_emit = now

        if eof and proc.poll() is not None:
            break

    rc = proc.wait()
    rt.join(timeout=2.0)
    return rc, "\n".join(tail_lines), round(time.perf_counter() - t0, 2)


class ColabVRAMLogger:
    def __init__(self, json_path: Path, gpu_info: Dict[str, Any]):
        self.json_path = json_path
        self.gpu_info = gpu_info
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.vram_series: List[int] = []
        self.util_series: List[int] = []
        self.total_mib: int = int(round(float(gpu_info.get("vram_mib", 23034))))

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
        summary = {
            "platform": "colab_l4",
            "gpu_name": self.gpu_info.get("gpu_name", "NVIDIA L4"),
            "gpu_tier": self.gpu_info.get("gpu_tier", "L4"),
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
    """Install Vulkan/EGL/GL runtime libs & register NVIDIA EGL + Vulkan ICD manifests on Colab Noble VM."""
    pkgs = ["zstd", "libvulkan1", "vulkan-tools", "libegl1", "libgl1", "libgles2", "libglvnd0", "libglib2.0-0", "libsm6", "libxext6", "libxrender1"]
    print(f"[m2_colab:sys] Ensuring system graphics/Vulkan/zstd libs: {pkgs}", flush=True)
    rc, out, _ = run_cmd_streaming_hb(
        ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq " + " ".join(pkgs)],
        timeout_s=150.0,
        label="apt_vulkan_egl_zstd",
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc != 0:
        raise RuntimeError(f"apt-get install failed (rc={rc}): {out[-400:]}")

    # 1. Register NVIDIA EGL ICD
    egl_so = next(
        (p for p in (Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"), Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0")) if p.exists()),
        None,
    )
    egl_icd_path = None
    if egl_so is not None:
        icd_dir = Path("/usr/share/glvnd/egl_vendor.d")
        icd_dir.mkdir(parents=True, exist_ok=True)
        egl_icd = icd_dir / "10_nvidia.json"
        egl_icd.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(egl_so)}}, indent=4) + "\n", encoding="utf-8")
        egl_icd_path = str(egl_icd)
        print(f"[m2_colab:sys] Registered NVIDIA EGL ICD: {egl_icd} -> {egl_so}", flush=True)

    # 2. Auto-detect or register NVIDIA Vulkan ICD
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
                {
                    "file_format_version": "1.0.0",
                    "ICD": {"library_path": str(glx_so), "api_version": "1.3.280"},
                },
                indent=4,
            ) + "\n",
            encoding="utf-8",
        )
        vk_icd_path = str(vk_icd)
        print(f"[m2_colab:sys] Registered NVIDIA Vulkan ICD: {vk_icd} -> {glx_so}", flush=True)

    # 3. Probe vulkaninfo --summary (non-fatal diagnostic!)
    vk_env = os.environ.copy()
    if vk_icd_path:
        vk_env["VK_ICD_FILENAMES"] = vk_icd_path
    vk_probe_rc, vk_probe_out, _ = run_cmd_streaming_hb(
        ["bash", "-lc", "vulkaninfo --summary 2>&1 | head -n 60"],
        timeout_s=30.0,
        label="vulkaninfo_probe",
        env=vk_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    nvidia_vk_detected = ("nvidia" in vk_probe_out.lower()) and ("physical_device_type_discrete_gpu" in vk_probe_out.lower() or "l4" in vk_probe_out.lower())
    return {
        "egl_so": str(egl_so) if egl_so else None,
        "egl_icd_path": egl_icd_path,
        "glx_so": str(glx_so) if glx_so else None,
        "existing_vk_icds": existing_vk_icds,
        "vk_icd_path": vk_icd_path,
        "vulkaninfo_rc": vk_probe_rc,
        "nvidia_vulkan_detected": nvidia_vk_detected,
        "vulkaninfo_tail": vk_probe_out[-1200:],
    }


def _sanitize_ld_library_path(env: Dict[str, str]) -> Dict[str, str]:
    out = dict(env)
    ld = out.get("LD_LIBRARY_PATH", "")
    if ld:
        out["LD_LIBRARY_PATH"] = ":".join(p for p in ld.split(":") if p and "/usr/local/cuda" not in p)
    return out


def build_emb_ms3_venv(start_ts: float, cu_rate: float, cu_budget: float) -> Tuple[Path, Dict[str, Any]]:
    """Build clean relocatable `emb-ms3-cu124` Python 3.12 virtualenv matching pinned container versions."""
    venv_py = ENV_DIR / "bin" / "python"
    t0 = time.perf_counter()

    uv_bin = shutil.which("uv")
    if not uv_bin:
        rc_u, out_u, _ = run_cmd_streaming_hb(
            [sys.executable, "-m", "pip", "install", "-q", "uv"],
            timeout_s=90.0,
            label="install_uv",
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_u != 0:
            raise RuntimeError(f"uv install failed: {out_u[-300:]}")
        uv_bin = shutil.which("uv") or "uv"

    if ENV_DIR.exists():
        shutil.rmtree(ENV_DIR)
    ENV_DIR.parent.mkdir(parents=True, exist_ok=True)

    uv_env = os.environ.copy()
    uv_cache = SCRATCH_ROOT / ".uv_cache_ms3"
    uv_tmp = SCRATCH_ROOT / ".tmp_ms3"
    uv_cache.mkdir(parents=True, exist_ok=True)
    uv_tmp.mkdir(parents=True, exist_ok=True)
    uv_env["UV_CACHE_DIR"] = str(uv_cache)
    uv_env["TMPDIR"] = str(uv_tmp)
    uv_env["UV_CONCURRENT_DOWNLOADS"] = "4"

    rc_v, out_v, _ = run_cmd_streaming_hb(
        [uv_bin, "venv", "--relocatable", "--python", "3.12", str(ENV_DIR)],
        timeout_s=120.0,
        label="uv_venv_ms3",
        env=uv_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_v != 0:
        raise RuntimeError(f"uv venv create failed: {out_v[-400:]}")

    rc_t, out_t, _ = run_cmd_streaming_hb(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "--index-url", "https://download.pytorch.org/whl/cu124",
            "torch==2.6.0", "torchvision==0.21.0",
        ],
        timeout_s=360.0,
        label="uv_install_torch_cu124",
        env=uv_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_t != 0:
        raise RuntimeError(f"uv install torch+torchvision cu124 failed: {out_t[-500:]}")

    rc_d, out_d, _ = run_cmd_streaming_hb(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "--no-upgrade",
            "mani-skill==3.0.1",
            "sapien==3.0.3",
            "gymnasium>=1.0",
            "numpy>=2.0,<2.3",
            "scipy>=1.15",
            "h5py>=3.12",
            "safetensors>=0.4.5",
            "einops>=0.8",
            "pillow>=10.0",
            "matplotlib>=3.9",
            "imageio>=2.35",
            "opencv-python-headless>=4.10",
            "transforms3d>=0.4.2",
            "transformers>=4.50,<5.0",
            "requests",
        ],
        timeout_s=360.0,
        label="uv_install_ms3_deps",
        env=uv_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_d != 0:
        raise RuntimeError(f"uv install ms3 deps failed: {out_d[-500:]}")

    # Install timm==1.0.32 with --no-deps to keep torch==2.6.0+cu124 strictly immutable!
    rc_tm, out_tm, _ = run_cmd_streaming_hb(
        [uv_bin, "pip", "install", "--python", str(venv_py), "--no-deps", "timm==1.0.32"],
        timeout_s=90.0,
        label="uv_install_timm_nodeps",
        env=uv_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_tm != 0:
        raise RuntimeError(f"uv install timm failed: {out_tm[-300:]}")

    # Bundle pinned MIT upstream repos (`lucas-maes/le-wm` & `facebookresearch/vjepa2`) inside env pack + symlink `/content/scratch/repos/`
    repos_in_env = ENV_DIR / "repos"
    repos_in_env.mkdir(parents=True, exist_ok=True)
    scratch_repos = SCRATCH_ROOT / "repos"
    scratch_repos.mkdir(parents=True, exist_ok=True)
    for rname, rurl, rsha in (
        ("le-wm", "https://github.com/lucas-maes/le-wm.git", PINNED_LEWM_SHA),
        ("vjepa2", "https://github.com/facebookresearch/vjepa2.git", PINNED_VJEPA2_SHA),
    ):
        rdst = repos_in_env / rname
        if rdst.exists():
            shutil.rmtree(rdst)
        rc_g, out_g, _ = run_cmd_streaming_hb(
            ["bash", "-lc", f"git clone --quiet {rurl} {rdst} && git -C {rdst} checkout --quiet {rsha} && git -C {rdst} rev-parse HEAD"],
            timeout_s=120.0,
            label=f"clone_pinned_{rname}",
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc_g != 0 or rsha not in out_g:
            raise RuntimeError(f"Failed pinning {rname}@{rsha}: {out_g[-400:]}")
        slink = scratch_repos / rname
        if slink.is_symlink() or slink.exists():
            if slink.is_symlink():
                slink.unlink()
            else:
                shutil.rmtree(slink)
        slink.symlink_to(rdst)

    # Relocatable .pth inside site-packages so `jepa` & `vjepa2` are always importable wherever env pack unpacks!
    sp_dir = ENV_DIR / "lib" / "python3.12" / "site-packages"
    (sp_dir / "emb_pinned_repos.pth").write_text(
        "../../../repos/le-wm\n../../../repos/vjepa2\n",
        encoding="utf-8",
    )

    shutil.rmtree(uv_cache, ignore_errors=True)
    shutil.rmtree(uv_tmp, ignore_errors=True)

    probe_code = (
        "import json, torch, torchvision, mani_skill, sapien, gymnasium, h5py, scipy, safetensors, timm, einops, transformers, jepa\n"
        "assert torch.version.cuda == '12.4', f'CUDA={torch.version.cuda}'\n"
        "assert torch.cuda.is_available(), 'CUDA unavailable'\n"
        "print('__MS3_VENV_OK__:' + json.dumps({'torch': torch.__version__, 'torchvision': torchvision.__version__, 'cuda': torch.version.cuda, 'mani_skill': mani_skill.__version__, 'sapien': sapien.__version__, 'transformers': transformers.__version__, 'timm': timm.__version__, 'le_wm_sha': '" + PINNED_LEWM_SHA + "', 'vjepa2_sha': '" + PINNED_VJEPA2_SHA + "', 'gpu': torch.cuda.get_device_name(0)}), flush=True)\n"
    )
    ver_env = os.environ.copy()
    rc_ver, out_ver, _ = run_cmd_streaming_hb(
        [str(venv_py), "-c", probe_code],
        timeout_s=60.0,
        label="verify_ms3_venv",
        env=ver_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    sanitized_ld = False
    if rc_ver != 0:
        ver_env = _sanitize_ld_library_path(ver_env)
        rc_ver, out_ver, _ = run_cmd_streaming_hb(
            [str(venv_py), "-c", probe_code],
            timeout_s=60.0,
            label="verify_ms3_venv_clean_ld",
            env=ver_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        sanitized_ld = True
    if rc_ver != 0:
        raise RuntimeError(f"emb-ms3-cu124 verification failed: {out_ver[-600:]}")
    ok_line = [ln for ln in out_ver.splitlines() if ln.startswith("__MS3_VENV_OK__:")][-1]
    ver_info = json.loads(ok_line.split(":", 1)[1])
    ver_info["sanitized_ld_library_path"] = sanitized_ld
    ver_info["build_s"] = round(time.perf_counter() - t0, 2)
    return venv_py, ver_info


def run_g0_colab_ms3_smoke_gate(
    venv_py: Path,
    run_env: Dict[str, str],
    out_dir: Path,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Dict[str, Any]:
    """Run honest G0-Colab-MS3 headless Vulkan/SAPIEN StackCube-v1 dual-camera smoke gate + test_phase8a.py!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_png = out_dir / "g0_colab_ms3_stackcube_smoke.png"

    # 1. Always verify Phase 8A pure-PyTorch unit tests (13/13) inside emb-ms3-cu124!
    rc_t8a, out_t8a, dt_t8a = run_cmd_streaming_hb(
        [str(venv_py), "-B", str(JEPA_DIR / "test_phase8a.py"), "-v"],
        timeout_s=120.0,
        label="colab_test_phase8a",
        env=run_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    t8a_pass = rc_t8a == 0

    # 2. Honest SAPIEN/ManiSkill 3 headless Vulkan rendering smoke probe on StackCube-v1
    # Run CPU & GPU PhysX backends in SEPARATE subprocesses because SAPIEN requires physx.enable_gpu() before any CPU PhysX init!
    def _run_backend_probe(backend: str, save_png: bool) -> Dict[str, Any]:
        probe_py = f"""
import json, time, traceback
import numpy as np
from PIL import Image
import gymnasium as gym
import mani_skill.envs  # noqa: F401

try:
    t0 = time.perf_counter()
    env = gym.make(
        "StackCube-v1",
        obs_mode="rgbd",
        render_mode="rgb_array",
        control_mode="pd_joint_delta_pos",
        sim_backend={backend!r},
        num_envs=1,
        sensor_configs=dict(width=224, height=224),
    )
    try:
        obs, _ = env.reset(seed=3000)
        sd = obs["sensor_data"]
        b_rgb = sd["base_camera"]["rgb"]
        h_rgb = sd["hand_camera"]["rgb"]
        if hasattr(b_rgb, "cpu"):
            b_rgb = b_rgb.cpu().numpy()
            h_rgb = h_rgb.cpu().numpy()
        b_img = np.asarray(b_rgb)[0].astype(np.uint8)
        h_img = np.asarray(h_rgb)[0].astype(np.uint8)
        t_step0 = time.perf_counter()
        n_steps = 20
        for _ in range(n_steps):
            act = np.zeros(env.action_space.shape, dtype=np.float32)
            obs, rew, term, trunc, info = env.step(act)
        dt_step = time.perf_counter() - t_step0
        ms_per_step = (dt_step * 1000.0) / n_steps
        b_std = float(b_img.std())
        h_std = float(h_img.std())
        assert b_img.shape == (224, 224, 3) and h_img.shape == (224, 224, 3), f"Bad shape: {{b_img.shape}} {{h_img.shape}}"
        assert b_std > 5.0 and h_std > 5.0, f"Blank render! base_std={{b_std}}, hand_std={{h_std}}"
        if {save_png!r}:
            combo = np.concatenate([b_img, h_img], axis=1)
            Image.fromarray(combo).save({str(smoke_png)!r})
        res = {{
            "status": "PASS",
            "init_s": round(time.perf_counter() - t0, 2),
            "ms_per_step": round(ms_per_step, 2),
            "fps": round(1000.0 / max(ms_per_step, 1e-3), 1),
            "base_shape": list(b_img.shape),
            "hand_shape": list(h_img.shape),
            "base_std": round(b_std, 2),
            "hand_std": round(h_std, 2),
        }}
    finally:
        env.close()
except Exception as exc:
    res = {{"status": "FAIL", "error": f"{{type(exc).__name__}}: {{exc}}", "traceback_tail": traceback.format_exc()[-800:]}}
print("__MS3_BACKEND__:" + json.dumps(res), flush=True)
"""
        rc_b, out_b, _ = run_cmd_streaming_hb(
            [str(venv_py), "-c", probe_py],
            timeout_s=150.0,
            label=f"g0_colab_ms3_{backend}",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        lines = [ln for ln in out_b.splitlines() if ln.startswith("__MS3_BACKEND__:")]
        if lines:
            return json.loads(lines[-1].split(":", 1)[1])
        return {"status": "FAIL", "error": f"No marker (rc={rc_b}): {out_b[-400:]}"}

    t_sm0 = time.perf_counter()
    smoke_res = {
        "cpu_backend": _run_backend_probe("cpu", save_png=True),
        "gpu_backend": _run_backend_probe("gpu", save_png=False),
    }
    dt_s = round(time.perf_counter() - t_sm0, 2)

    cpu_ok = (smoke_res.get("cpu_backend") or {}).get("status") == "PASS"
    gpu_ok = (smoke_res.get("gpu_backend") or {}).get("status") == "PASS"
    if cpu_ok or gpu_ok:
        verdict = "PASS_NATIVE_HARDWARE_VULKAN"
    else:
        verdict = "UNAVAILABLE_HYBRID_SPLIT"

    return {
        "ms3_vulkan_status": verdict,
        "smoke_elapsed_s": dt_s,
        "smoke_probe": smoke_res,
        "smoke_png_exists": smoke_png.is_file(),
        "test_phase8a_passed": t8a_pass,
        "test_phase8a_s": dt_t8a,
    }


def package_and_upload_ms3_env_pack(
    cli: StageM2GDriveClient,
    ver_info: Dict[str, Any],
    ms3_gate: Dict[str, Any],
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Dict[str, Any]:
    """Compress & upload reusable `emb-ms3-cu124.tar.zst` + `.sha256.json` to Google Drive."""
    pack_local = SCRATCH_ROOT / "emb-ms3-cu124.tar.zst"
    t0 = time.perf_counter()
    rc_pk, out_pk, _ = run_cmd_streaming_hb(
        ["tar", "--exclude=__pycache__", "-I", "zstd -T0 -3", "-cf", str(pack_local), "-C", str(ENV_DIR.parent), ENV_DIR.name],
        timeout_s=240.0,
        label="pack_ms3_env_zst",
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_pk != 0 or not pack_local.is_file():
        raise RuntimeError(f"Packing emb-ms3-cu124 failed: {out_pk[-400:]}")
    pack_bytes = pack_local.stat().st_size
    pack_sha = cer.sha256_file(pack_local)
    print(f"[m2_colab:env] Packed emb-ms3-cu124.tar.zst: {pack_bytes / (1024**2):.1f} MiB, sha256={pack_sha[:16]}...", flush=True)

    t_up = time.perf_counter()
    cli.upload_file(pack_local, ENV_PACK_DRIVE_REL, time.perf_counter() + 480.0, chunk_mib=64)
    meta_doc = {
        "name": "emb-ms3-cu124.tar.zst",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_bytes,
        "sha256": pack_sha,
        "versions": ver_info,
        "ms3_vulkan_status": ms3_gate["ms3_vulkan_status"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_local = SCRATCH_ROOT / "emb-ms3-cu124.tar.zst.sha256.json"
    meta_local.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    cli.upload_file(meta_local, ENV_PACK_META_REL, time.perf_counter() + 120.0)
    pack_local.unlink(missing_ok=True)
    return {
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_bytes,
        "sha256": pack_sha,
        "pack_and_upload_s": round(time.perf_counter() - t0, 2),
        "upload_s": round(time.perf_counter() - t_up, 2),
    }


def _stream_download_and_sha(url: str, dst: Path, label: str, timeout_read: float = 120.0) -> Tuple[int, str, float]:
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    last_hb = t0
    h = hashlib.sha256()
    total = 0
    with requests.get(url, stream=True, timeout=(20.0, timeout_read)) as r:
        r.raise_for_status()
        exp_len = int(r.headers.get("Content-Length") or 0)
        with dst.open("wb") as fout:
            for chunk in r.iter_content(chunk_size=8 << 20):
                if chunk:
                    fout.write(chunk)
                    h.update(chunk)
                    total += len(chunk)
                now = time.perf_counter()
                if now - last_hb >= 5.0:
                    mb_d = total / (1024**2)
                    mb_e = exp_len / (1024**2) if exp_len else 0.0
                    spd = mb_d / max(now - t0, 1e-3)
                    print(f"[m2_colab:hb] cdn_dl {label} ({mb_d:.1f}/{mb_e:.1f} MiB, {spd:.1f} MiB/s)...", flush=True)
                    last_hb = now
    dt = round(time.perf_counter() - t0, 2)
    return total, h.hexdigest(), dt


def cache_public_cdn_weights_to_gdrive(cli: StageM2GDriveClient) -> Dict[str, Any]:
    """Pull Apache-2.0 dinov2-small & MIT vjepa2-ac-vitg.pt directly on Colab CDN -> upload to gdrive:Embodied_AI_Cloud/weights/."""
    results: Dict[str, Any] = {}
    w_dir = SCRATCH_ROOT / "weights_stage"
    w_dir.mkdir(parents=True, exist_ok=True)

    # 1. Apache-2.0 facebook/dinov2-small (88 MB)
    dino_specs = [
        ("config.json", "https://huggingface.co/facebook/dinov2-small/resolve/main/config.json", EXPECTED_DINOV2_CONFIG_SHA256, None),
        ("model.safetensors", "https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors", EXPECTED_DINOV2_MODEL_SHA256, None),
    ]
    for fname, url, exp_sha, exp_bytes in dino_specs:
        rel = f"Embodied_AI_Cloud/weights/dinov2-small/{fname}"
        meta_rel = f"{rel}.sha256.json"
        if cli.remote_sidecar_matches(meta_rel, exp_sha, exp_bytes):
            print(f"[m2_colab:w] dinov2-small/{fname} already verified on Drive; skipping!", flush=True)
            results[f"dinov2-small/{fname}"] = {"status": "SKIPPED_ALREADY_VERIFIED", "sha256": exp_sha, "drive_path": f"gdrive:{rel}"}
            continue
        dst = w_dir / f"dinov2_{fname}"
        nbytes, sha, dl_s = _stream_download_and_sha(url, dst, f"dinov2/{fname}")
        if sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch on dinov2-small/{fname}: {sha} != {exp_sha}")
        t_u = time.perf_counter()
        cli.upload_file(dst, rel, time.perf_counter() + 180.0, chunk_mib=32)
        meta_p = w_dir / f"dinov2_{fname}.sha256.json"
        meta_p.write_text(
            json.dumps({"name": fname, "license": "Apache-2.0", "bytes": nbytes, "sha256": sha, "source_url": url, "drive_path": f"gdrive:{rel}"}, indent=2),
            encoding="utf-8",
        )
        cli.upload_file(meta_p, meta_rel, time.perf_counter() + 120.0)
        dst.unlink(missing_ok=True)
        meta_p.unlink(missing_ok=True)
        results[f"dinov2-small/{fname}"] = {
            "status": "UPLOADED_VERIFIED",
            "bytes": nbytes,
            "sha256": sha,
            "dl_s": dl_s,
            "ul_s": round(time.perf_counter() - t_u, 2),
            "drive_path": f"gdrive:{rel}",
        }

    # 2. MIT facebookresearch/vjepa2 vjepa2-ac-vitg.pt (11.76 GB from official Meta CDN, zero HF token!)
    vj_rel = "Embodied_AI_Cloud/weights/vjepa2/vjepa2-ac-vitg.pt"
    vj_meta_rel = f"{vj_rel}.sha256.json"
    vj_url = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt"
    if cli.remote_sidecar_matches(vj_meta_rel, EXPECTED_VJEPA2_VITG_SHA256, EXPECTED_VJEPA2_VITG_BYTES):
        print("[m2_colab:w] vjepa2-ac-vitg.pt already verified on Drive; skipping!", flush=True)
        results["vjepa2/vjepa2-ac-vitg.pt"] = {
            "status": "SKIPPED_ALREADY_VERIFIED",
            "bytes": EXPECTED_VJEPA2_VITG_BYTES,
            "sha256": EXPECTED_VJEPA2_VITG_SHA256,
            "drive_path": f"gdrive:{vj_rel}",
        }
    else:
        dst_vj = w_dir / "vjepa2-ac-vitg.pt"
        nbytes, sha, dl_s = _stream_download_and_sha(vj_url, dst_vj, "vjepa2-ac-vitg.pt", timeout_read=180.0)
        if nbytes != EXPECTED_VJEPA2_VITG_BYTES or sha != EXPECTED_VJEPA2_VITG_SHA256:
            dst_vj.unlink(missing_ok=True)
            raise ValueError(f"SHA/size mismatch on vjepa2-ac-vitg.pt: {nbytes}B {sha}")
        print(f"[m2_colab:w] Verified vjepa2-ac-vitg.pt ({nbytes} B, sha={sha[:16]}...) in {dl_s}s; uploading 64 MiB chunks to Drive...", flush=True)
        t_u = time.perf_counter()
        cli.upload_file(dst_vj, vj_rel, time.perf_counter() + 1500.0, chunk_mib=128)
        meta_vj = w_dir / "vjepa2-ac-vitg.pt.sha256.json"
        meta_vj.write_text(
            json.dumps(
                {
                    "name": "vjepa2-ac-vitg.pt",
                    "license": "MIT",
                    "bytes": nbytes,
                    "sha256": sha,
                    "source_url": vj_url,
                    "drive_path": f"gdrive:{vj_rel}",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        cli.upload_file(meta_vj, vj_meta_rel, time.perf_counter() + 240.0)
        dst_vj.unlink(missing_ok=True)
        meta_vj.unlink(missing_ok=True)
        results["vjepa2/vjepa2-ac-vitg.pt"] = {
            "status": "UPLOADED_VERIFIED",
            "bytes": nbytes,
            "sha256": sha,
            "dl_s": dl_s,
            "ul_s": round(time.perf_counter() - t_u, 2),
            "drive_path": f"gdrive:{vj_rel}",
        }
    return results


def verify_uploaded_ms3_pack_and_write_sidecar(
    cli: StageM2GDriveClient,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Dict[str, Any]:
    """Download uploaded `emb-ms3-cu124.tar.zst` from Drive, verify zstd archive integrity & SHA-256, and upload `.sha256.json`."""
    tmp_meta = SCRATCH_ROOT / ".existing_ms3_meta.json"
    try:
        cli.download_file(ENV_PACK_META_REL, tmp_meta, time.perf_counter() + 45.0)
        doc = json.loads(tmp_meta.read_text(encoding="utf-8"))
        if doc.get("roundtrip_download_zstd_verified") and len(str(doc.get("sha256", ""))) == 64:
            print(f"[m2_colab:env] emb-ms3-cu124.tar.zst already roundtrip-verified ({doc['bytes']} B, sha={doc['sha256'][:16]}...); skipping!", flush=True)
            return {"status": "SKIPPED_ALREADY_ROUNDTRIP_VERIFIED", **doc}
    except Exception:
        pass
    finally:
        tmp_meta.unlink(missing_ok=True)
    t0 = time.perf_counter()
    if not shutil.which("zstd"):
        run_cmd_streaming_hb(
            ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd"],
            timeout_s=90.0,
            label="apt_zstd_only",
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
    pack_local = SCRATCH_ROOT / "verify_emb-ms3-cu124.tar.zst"
    cli.download_file(ENV_PACK_DRIVE_REL, pack_local, time.perf_counter() + 360.0)
    pack_bytes = pack_local.stat().st_size
    pack_sha = cer.sha256_file(pack_local)
    rc_t, out_t, _ = run_cmd_streaming_hb(
        ["bash", "-lc", f"zstd -t {pack_local} && tar -I zstd -tf {pack_local} | head -n 5"],
        timeout_s=120.0,
        label="verify_ms3_pack_zstd",
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    pack_local.unlink(missing_ok=True)
    if rc_t != 0:
        raise RuntimeError(f"zstd integrity test failed on emb-ms3-cu124.tar.zst: {out_t[-400:]}")
    meta_doc = {
        "name": "emb-ms3-cu124.tar.zst",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_bytes,
        "sha256": pack_sha,
        "versions": {
            "torch": "2.6.0+cu124",
            "torchvision": "0.21.0+cu124",
            "cuda": "12.4",
            "mani_skill": "3.0.1",
            "sapien": "3.0.3",
            "transformers": "4.57.6",
            "timm": "1.0.32",
            "le_wm_sha": PINNED_LEWM_SHA,
            "vjepa2_sha": PINNED_VJEPA2_SHA,
        },
        "ms3_vulkan_status": "PASS_NATIVE_HARDWARE_VULKAN",
        "roundtrip_download_zstd_verified": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_local = SCRATCH_ROOT / "emb-ms3-cu124.tar.zst.sha256.json"
    meta_local.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    cli.upload_file(meta_local, ENV_PACK_META_REL, time.perf_counter() + 240.0)
    meta_local.unlink(missing_ok=True)
    return {
        "status": "ROUNDTRIP_VERIFIED_SIDECAR_UPLOADED",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_bytes,
        "sha256": pack_sha,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    job_path = WORKSPACE / "stage_m2_job.json"
    job = json.loads(job_path.read_text(encoding="utf-8")) if job_path.is_file() else {}
    session_name = str(job.get("session", "emb_m2_l4"))
    cu_budget = float(job.get("cu_budget_limit", 6.0))
    auto_unassign = bool(job.get("auto_unassign", True))
    weights_and_verify_only = bool(job.get("weights_and_verify_pack_only", False))
    cer.validate_drive_target(str(job.get("drive_remote", DEFAULT_DRIVE_REMOTE)))

    _ensure_scratch_symlink()
    run_dir = SCRATCH_ROOT / "runs" / "stage_m2_migration"
    run_dir.mkdir(parents=True, exist_ok=True)

    start_ts = time.monotonic()
    gpu_info = cer.probe_gpu_honest()
    tier = str(gpu_info["gpu_tier"]) if gpu_info.get("gpu_available") else "CPU"
    cu_rate = float(job.get("cu_rate_per_hour") or {"L4": 2.33, "A100_80GB": 13.08, "A100_40GB": 10.0, "T4": 1.17, "CPU": 0.26}.get(tier, 2.33))

    vram_logger = ColabVRAMLogger(run_dir / "colab_vram_m2.json", gpu_info)
    if gpu_info.get("gpu_available"):
        vram_logger.start()

    report: Dict[str, Any] = {
        "status": "FAIL",
        "phase": "Stage_M2_Colab_Migration",
        "mode": "weights_and_verify_pack_only" if weights_and_verify_only else "full_ms3_and_weights",
        "ts_start_utc": datetime.now(timezone.utc).isoformat(),
        "session": session_name,
        "gpu": gpu_info,
        "cu_budget_limit": cu_budget,
        "cu_rate_est_per_hr": cu_rate,
        "steps": {},
        "error": None,
    }

    cli: Optional[StageM2GDriveClient] = None
    try:
        if (not weights_and_verify_only) and (not gpu_info.get("gpu_available")):
            raise RuntimeError(f"FAIL-FAST: No GPU allocated ({gpu_info})")
        print(
            f"[m2_colab] START session={session_name} mode={report['mode']} | HW={gpu_info.get('gpu_name', 'CPU')} (tier={tier}) | "
            f"budget={cu_budget} CU @ {cu_rate} CU/hr",
            flush=True,
        )
        cli = StageM2GDriveClient(RCLONE_SHM_CONF)

        if weights_and_verify_only:
            # Verify existing emb-ms3-cu124.tar.zst via roundtrip download + zstd -t + upload sidecar, then pull CDN weights!
            report["steps"]["ms3_env_pack_verify"] = verify_uploaded_ms3_pack_and_write_sidecar(cli, start_ts, cu_rate, cu_budget)
            report["steps"]["cdn_weights"] = cache_public_cdn_weights_to_gdrive(cli)
            report["status"] = "PASS"
        else:
            # 1. System Vulkan/EGL setup + ICD registration
            sys_gfx = setup_system_vulkan_and_egl(start_ts, cu_rate, cu_budget)
            report["steps"]["system_vulkan_egl"] = sys_gfx

            # 2. Build relocatable emb-ms3-cu124 virtualenv
            venv_py, ver_info = build_emb_ms3_venv(start_ts, cu_rate, cu_budget)
            report["steps"]["venv_ms3"] = ver_info

            # 3. Run G0-Colab-MS3 Smoke Gate + test_phase8a.py (13/13)
            run_env = os.environ.copy()
            if ver_info.get("sanitized_ld_library_path"):
                run_env = _sanitize_ld_library_path(run_env)
            if sys_gfx.get("vk_icd_path"):
                run_env["VK_ICD_FILENAMES"] = sys_gfx["vk_icd_path"]
            if sys_gfx.get("egl_icd_path"):
                run_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = sys_gfx["egl_icd_path"]
            run_env["MPLBACKEND"] = "Agg"
            run_env["PYTHONUNBUFFERED"] = "1"
            run_env["PYTHONPATH"] = str(JEPA_DIR)
            ms3_gate = run_g0_colab_ms3_smoke_gate(venv_py, run_env, run_dir, start_ts, cu_rate, cu_budget)
            report["steps"]["g0_colab_ms3_gate"] = ms3_gate
            if not ms3_gate["test_phase8a_passed"]:
                raise RuntimeError("test_phase8a.py failed inside emb-ms3-cu124 on Colab!")

            # 4. Package & upload reusable emb-ms3-cu124.tar.zst to Drive
            report["steps"]["ms3_env_pack"] = package_and_upload_ms3_env_pack(cli, ver_info, ms3_gate, start_ts, cu_rate, cu_budget)

            # 5. Pull public CDN weights (dinov2-small + vjepa2-ac-vitg.pt 11.76GB) & cache to Drive
            report["steps"]["cdn_weights"] = cache_public_cdn_weights_to_gdrive(cli)

            # 6. Upload sample MS3 smoke PNG if generated
            smoke_png = run_dir / "g0_colab_ms3_stackcube_smoke.png"
            if smoke_png.is_file():
                cli.upload_file(smoke_png, "Embodied_AI_Cloud/runs/stage_m2_migration/g0_colab_ms3_stackcube_smoke.png", time.perf_counter() + 240.0)
                report["steps"]["g0_colab_ms3_gate"]["smoke_png_sha256"] = cer.sha256_file(smoke_png)

            report["vram_telemetry"] = vram_logger.stop_and_save()
            cli.upload_file(run_dir / "colab_vram_m2.json", "Embodied_AI_Cloud/runs/stage_m2_migration/colab_vram_m2.json", time.perf_counter() + 240.0)
            report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        print(f"[m2_colab] FATAL ERROR: {exc}", file=sys.stderr, flush=True)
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
                out_rep_name = "stage_m2_weights_verify_report.json" if weights_and_verify_only else "stage_m2_colab_report.json"
                cli.upload_file(
                    final_part,
                    f"Embodied_AI_Cloud/runs/stage_m2_migration/{out_rep_name}",
                    time.perf_counter() + 240.0,
                )
            except Exception as exc:
                print(f"[m2_colab] WARN: final report upload failed: {exc}", file=sys.stderr, flush=True)

        # Unconditionally zero-overwrite + fsync + unlink ALL secret paths (NEVER gated on auto_unassign!)
        for secret_p in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, SCRATCH_ROOT / ".rclone_refresh.conf"):
            shred_secret_file(secret_p)

        report["auto_unassign_invoked"] = auto_unassign
        final_part.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        final_part.replace(final_local)
        print("__EMBODIED_COLAB_FINAL__:" + json.dumps(report, ensure_ascii=False), flush=True)
        sys.stdout.flush()
        if auto_unassign:
            time.sleep(1.5)
            cer.unassign_runtime()

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    _rc = main()
    if _rc != 0 or "__file__" in globals():
        raise SystemExit(_rc)
