#!/usr/bin/env python3
"""Blocking foreground Colab L4 IPython kernel runner for Phase 8B Stage M1 (no __file__ safe).

Executed inside Colab Ultra 20x L4 via `phase8b_colab_launch.py` -> `colab exec -s <session> --timeout 0 -f ...`.
Strictly reuses `GDriveV3Client`, `probe_gpu_honest`, `check_budget_and_idle`, `unassign_runtime`, `sha256_file`,
and `validate_drive_target` from `/content/embodied-workspace/bin/colab_embodied_runner.py` (never executes `rclone`
binary inside Colab, never mounts Drive FUSE, never touches forbidden Drive roots).

Key guarantees:
  1. Honest GPU hardware reporting (`L4` ~22.5 GiB VRAM; never misreported as A100 80GB).
  2. Reusable relocatable `uv` virtualenv (`torch==2.6.0+cu124`, `mujoco==3.11.0`, etc.) packaged and uploaded to
     `gdrive:Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst` with exact SHA-256!
  3. Direct HuggingFace Apache-2.0 `facebook/dinov2-small` download with hard-asserted SHA-256 `ae1e99fc...`.
  4. Fail-fast (< 0.1 CU) EGL offscreen dual-camera MuJoCo + ZMQ + `test_phase8b.py` preflight gate.
  5. Full Phase 8B pipeline (Step 8B-0a/0b -> Step 8B-1 -> Step 8B-2 -> Step 8B-3 preview) with 5s IOPub
     heartbeats, 1 Hz L4 VRAM telemetry, 180s Drive circuit breaker, and 20.0 CU hard cap.
  6. Unconditional `finally`: uploads final report, shreds `/dev/shm/rclone.conf`, and calls `runtime.unassign()`.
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

SCRATCH_ROOT = Path("/content/scratch")
RCLONE_SHM_CONF = Path(os.environ.get("RCLONE_CONFIG", "/dev/shm/rclone.conf"))
DEFAULT_DRIVE_REMOTE = os.environ.get("EMBODIED_DRIVE_REMOTE", "gdrive:Embodied_AI_Cloud")
DRIVE_TIMEOUT_S = 180.0
EXPECTED_DINOV2_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
EXPECTED_MJB_SHA256 = "d5b84dd0b38ef3b2a93b9d7bfb31d008b466249a028fc0b02936b5f34f5798dd"
EXPECTED_S0_CONTRACT_SHA256 = "8f623513189968421ce03bae0c89516161fe1ef91f0d6bff21ed698e9c4272f7"
EXPECTED_S0_POLICY_SHA256 = "7c6013b131985814c64e1c767c20e912ec97f6a030688e58273429320730e87b"
ENV_PACK_DRIVE_REL = "Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst"
ENV_PACK_META_REL = "Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst.sha256.json"
ENV_DIR = SCRATCH_ROOT / "envs" / "emb-mujoco-cu124"


# Strictly RAM-backed tmpfs primary refresh path (`0600`); fallback path immediately consumed & zero-shredded!
RCLONE_REFRESH_CONF = Path("/dev/shm/.rclone_refresh.json")
FALLBACK_REFRESH_CONF = SCRATCH_ROOT / ".rclone_refresh.json"
LEGACY_SCRATCH_REFRESH_CONF = SCRATCH_ROOT / ".rclone_refresh.conf"
# Cumulative backoff schedule > 60s Google Drive per-minute QPS window (`5+10+15+20+20 = 70s >= 65s`)
RATE_LIMIT_BACKOFF_SCHEDULE_S: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 20.0)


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


class RefreshableGDriveClient(cer.GDriveV3Client):
    """Hardened `GDriveV3Client` with RAM-only token reload, `validate_drive_target` guard, & >=65s 403/429 backoff."""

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
                    print(f"[p8b_colab:auth] Reloaded fresh OAuth access_token from {candidate.name} (refresh #{self._refreshed_count})", flush=True)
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
                print("[p8b_colab:auth] HTTP 401 received; waiting up to 90s for Mac OAuth token refresh...", flush=True)
            time.sleep(5.0)
        return False

    def _req(self, method: str, url: str, deadline: float, **kwargs: Any) -> Any:
        for cand_ref in (RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            fresh = self._read_token_from_file(cand_ref, consume_and_shred=True)
            if fresh and fresh != self._current_token:
                self._sess.headers.update({"Authorization": f"Bearer {fresh}"})
                self._current_token = fresh
                self._refreshed_count += 1
                print(f"[p8b_colab:auth] Proactively loaded minimal OAuth token from {cand_ref.name} (refresh #{self._refreshed_count})", flush=True)
                break
        last_err: Optional[Exception] = None
        max_attempts = len(RATE_LIMIT_BACKOFF_SCHEDULE_S) + 2
        for attempt in range(max_attempts):
            rem = deadline - time.perf_counter()
            if rem <= 1.0:
                raise TimeoutError(f"CIRCUIT BREAKER: GDrive REST request exceeded deadline ({method} {url[:60]})")
            req_kw = dict(kwargs)
            req_kw["timeout"] = (min(15.0, rem), min(60.0, rem))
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
                        f"[p8b_colab:gdrive] HTTP {resp.status_code} QPS/transient backoff {wait_s:.1f}s "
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

    def upload_file(self, src_path: Path, rel_path: str, deadline: float) -> str:
        cer.validate_drive_target(f"gdrive:{rel_path.lstrip('/')}")
        return super().upload_file(src_path, rel_path, deadline)


def _ensure_scratch_symlink() -> None:
    """Bind `/scratch/embodied` -> `/content/scratch` so all immutable default paths live inside `/content/scratch`."""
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


def run_cmd_streaming_hb(
    cmd: List[str],
    *,
    timeout_s: float,
    label: str,
    env: Optional[Dict[str, str]] = None,
    heartbeat_s: float = 5.0,
    start_ts: float = 0.0,
    cu_rate: float = 2.33,
    cu_budget: float = 20.0,
) -> Tuple[int, str, float]:
    """Run subprocess streaming live lines with 5s IOPub heartbeats & live CU budget enforcement."""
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
                if len(tail_lines) > 80:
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
            print(f"[p8b_colab:hb] {label} running ({now - t0:.1f}s, est {cu_est:.3f} CU)...", flush=True)
            last_emit = now

        if eof and proc.poll() is not None:
            break

    rc = proc.wait()
    rt.join(timeout=2.0)
    return rc, "\n".join(tail_lines), round(time.perf_counter() - t0, 2)


class ColabVRAMLogger:
    """1 Hz honest NVIDIA GPU VRAM & utilization telemetry thread inside Colab L4 VM."""

    def __init__(self, csv_path: Path, json_path: Path, gpu_info: Dict[str, Any]):
        self.csv_path = csv_path
        self.json_path = json_path
        self.gpu_info = gpu_info
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.vram_series: List[int] = []
        self.util_series: List[int] = []
        self.total_mib: int = int(round(float(gpu_info.get("vram_mib", 23034))))

    def start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.write_text("ts,gpu_vram_mib,gpu_total_mib,gpu_util_pct\n", encoding="utf-8")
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
                used_s, tot_s, util_s = [x.strip() for x in out.split(",")]
                used_i, tot_i, util_i = int(used_s), int(tot_s), int(util_s)
                self.total_mib = tot_i
                self.vram_series.append(used_i)
                self.util_series.append(util_i)
                ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                with self.csv_path.open("a", encoding="utf-8") as f:
                    f.write(f"{ts},{used_i},{tot_i},{util_i}\n")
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
            "gpu_vram_gib": self.gpu_info.get("vram_gib", 22.49),
            "samples": len(self.vram_series),
            "gpu_total_mib": self.total_mib,
            "gpu_peak_mib": max(self.vram_series) if self.vram_series else 0,
            "gpu_mean_mib": round(sum(self.vram_series) / max(len(self.vram_series), 1), 1),
            "gpu_util_mean_pct": round(sum(self.util_series) / max(len(self.util_series), 1), 1),
            "series_mib": {
                "gpu_vram_mib": self.vram_series,
                "gpu_util_pct": self.util_series,
            },
        }
        self.json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def ensure_system_egl_and_zstd(start_ts: float, cu_rate: float, cu_budget: float) -> Optional[Path]:
    """Ensure headless NVIDIA EGL ICD registration, GL libs, and zstd are installed on Colab VM."""
    need = []
    if not shutil.which("zstd"):
        need.append("zstd")
    if not any(Path(p).exists() for p in ("/usr/lib/x86_64-linux-gnu/libEGL.so.1", "/usr/lib/x86_64-linux-gnu/libEGL.so")):
        need.extend(["libegl1", "libglvnd0"])
    if not any(Path(p).exists() for p in ("/usr/lib/x86_64-linux-gnu/libGL.so.1", "/usr/lib/x86_64-linux-gnu/libGL.so")):
        need.append("libgl1")
    if not any(Path(p).exists() for p in ("/usr/lib/x86_64-linux-gnu/libGLESv2.so.2", "/usr/lib/x86_64-linux-gnu/libGLESv2.so")):
        need.append("libgles2")
    if need:
        need = sorted(set(need))
        print(f"[p8b_colab:sys] Installing system packages: {need}", flush=True)
        rc, out, _ = run_cmd_streaming_hb(
            ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq " + " ".join(need)],
            timeout_s=120.0,
            label="apt_egl_zstd",
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc != 0:
            raise RuntimeError(f"apt-get install failed (rc={rc}): {out[-400:]}")

    # CRITICAL COLAB FIX: Colab Noble images ship libEGL_nvidia.so.0 in /usr/lib64-nvidia/
    # WITHOUT registering /usr/share/glvnd/egl_vendor.d/10_nvidia.json, causing MuJoCo EGL
    # to silently fall back to Mesa CPU llvmpipe (333 ms/frame instead of ~1 ms/frame on L4!).
    nvidia_egl_candidates = [
        Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),
        Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
    ]
    nv_egl_so = next((p for p in nvidia_egl_candidates if p.exists()), None)
    icd_path: Optional[Path] = None
    if nv_egl_so is not None:
        icd_dir = Path("/usr/share/glvnd/egl_vendor.d")
        icd_dir.mkdir(parents=True, exist_ok=True)
        icd_path = icd_dir / "10_nvidia.json"
        icd_doc = {
            "file_format_version": "1.0.0",
            "ICD": {"library_path": str(nv_egl_so)},
        }
        icd_path.write_text(json.dumps(icd_doc, indent=4) + "\n", encoding="utf-8")
        print(f"[p8b_colab:sys] Registered NVIDIA GLVND EGL ICD: {icd_path} -> {nv_egl_so}", flush=True)
    else:
        print("[p8b_colab:sys] WARN: libEGL_nvidia.so.0 not found; EGL may fall back to Mesa!", flush=True)
    return icd_path


def _sanitize_ld_library_path(env: Dict[str, str]) -> Dict[str, str]:
    """Strip host /usr/local/cuda* paths that can clash with cu124 venv wheels while preserving NVIDIA driver libs."""
    out = dict(env)
    ld = out.get("LD_LIBRARY_PATH", "")
    if ld:
        kept = [p for p in ld.split(":") if p and "/usr/local/cuda" not in p]
        out["LD_LIBRARY_PATH"] = ":".join(kept)
    return out


def ensure_emb_mujoco_env_pack(
    cli: RefreshableGDriveClient,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Tuple[Path, Dict[str, Any]]:
    """Restore or build+upload relocatable `emb-mujoco-cu124.tar.zst` to `gdrive:Embodied_AI_Cloud/env_packs/noble/`."""
    venv_py = ENV_DIR / "bin" / "python"
    t0 = time.perf_counter()

    # 1. Check if reusable env pack already exists on Drive
    pack_local = SCRATCH_ROOT / "emb-mujoco-cu124.tar.zst"
    restored = False
    try:
        meta_local = SCRATCH_ROOT / "emb-mujoco-cu124.meta.json"
        cli.download_file(ENV_PACK_META_REL, meta_local, time.perf_counter() + 45.0)
        pack_meta = json.loads(meta_local.read_text(encoding="utf-8"))
        print("[p8b_colab:env] Found existing emb-mujoco-cu124.tar.zst on Drive; downloading...", flush=True)
        cli.download_file(ENV_PACK_DRIVE_REL, pack_local, time.perf_counter() + max(DRIVE_TIMEOUT_S, 240.0))
        got_sha = cer.sha256_file(pack_local)
        if got_sha == pack_meta.get("sha256"):
            ENV_DIR.parent.mkdir(parents=True, exist_ok=True)
            rc_x, out_x, _ = run_cmd_streaming_hb(
                ["tar", "-I", "zstd -T0", "-xf", str(pack_local), "-C", str(ENV_DIR.parent)],
                timeout_s=120.0,
                label="extract_env_pack",
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc_x == 0 and venv_py.is_file():
                restored = True
                pack_local.unlink(missing_ok=True)
                return venv_py, {
                    "mode": "restored_from_gdrive_env_pack",
                    "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
                    "bytes": pack_meta.get("bytes"),
                    "sha256": got_sha,
                    "restore_s": round(time.perf_counter() - t0, 2),
                }
        pack_local.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"[p8b_colab:env] Env pack restore skipped ({exc}); building fresh...", flush=True)
        pack_local.unlink(missing_ok=True)

    # 2. Build clean relocatable uv venv (`torch==2.6.0+cu124`, `mujoco==3.11.0`, zero mjlab/warp build!)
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
            raise RuntimeError(f"Failed to install uv: {out_u[-300:]}")
        uv_bin = shutil.which("uv") or "uv"

    if ENV_DIR.exists():
        shutil.rmtree(ENV_DIR)
    ENV_DIR.parent.mkdir(parents=True, exist_ok=True)

    uv_env = os.environ.copy()
    uv_cache = SCRATCH_ROOT / ".uv_cache"
    uv_tmp = SCRATCH_ROOT / ".tmp"
    uv_cache.mkdir(parents=True, exist_ok=True)
    uv_tmp.mkdir(parents=True, exist_ok=True)
    uv_env["UV_CACHE_DIR"] = str(uv_cache)
    uv_env["TMPDIR"] = str(uv_tmp)
    uv_env["UV_CONCURRENT_DOWNLOADS"] = "4"

    print(f"[p8b_colab:env] Creating relocatable uv venv at {ENV_DIR} (Py3.12 + torch 2.6.0+cu124 + mujoco 3.11.0)...", flush=True)
    rc_v, out_v, _ = run_cmd_streaming_hb(
        [uv_bin, "venv", "--relocatable", "--python", "3.12", str(ENV_DIR)],
        timeout_s=120.0,
        label="uv_venv_create",
        env=uv_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_v != 0:
        raise RuntimeError(f"uv venv create failed (rc={rc_v}): {out_v[-500:]}")

    rc_t, out_t, _ = run_cmd_streaming_hb(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "--index-url", "https://download.pytorch.org/whl/cu124",
            "torch==2.6.0",
        ],
        timeout_s=300.0,
        label="uv_install_torch_cu124",
        env=uv_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_t != 0:
        raise RuntimeError(f"uv install torch==2.6.0+cu124 failed (rc={rc_t}): {out_t[-500:]}")

    rc_d, out_d, _ = run_cmd_streaming_hb(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "--no-upgrade",
            "mujoco==3.11.0",
            "numpy>=2.0,<2.3",
            "scipy>=1.15",
            "pyzmq>=25.0",
            "msgpack>=1.0",
            "websockets>=12.0",
            "onnxruntime>=1.19.0,<1.22",
            "safetensors>=0.4.5",
            "pillow>=10.0",
            "matplotlib>=3.9",
            "requests",
            "pyopengl",
        ],
        timeout_s=240.0,
        label="uv_install_mujoco_deps",
        env=uv_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_d != 0:
        raise RuntimeError(f"uv install mujoco deps failed (rc={rc_d}): {out_d[-500:]}")

    shutil.rmtree(uv_cache, ignore_errors=True)

    # Verify exact versions inside the isolated venv (streaming full stdout+stderr so nothing is ever swallowed!)
    verify_code = (
        "import json, os, sys, traceback\n"
        "print('[venv_probe] LD_LIBRARY_PATH=' + os.environ.get('LD_LIBRARY_PATH', ''), flush=True)\n"
        "mods = ['torch', 'mujoco', 'zmq', 'msgpack', 'safetensors', 'onnxruntime', 'websockets', 'scipy', 'matplotlib', 'PIL', 'requests']\n"
        "for m in mods:\n"
        "    try:\n"
        "        __import__(m)\n"
        "    except Exception:\n"
        "        print(f'[venv_probe] IMPORT FAILED: {m}', flush=True)\n"
        "        traceback.print_exc()\n"
        "        sys.exit(2)\n"
        "import torch, mujoco\n"
        "print(f'[venv_probe] torch={torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()} mujoco={mujoco.__version__}', flush=True)\n"
        "assert torch.version.cuda == '12.4', f'CUDA={torch.version.cuda}'\n"
        "assert mujoco.__version__ == '3.11.0', f'MJ={mujoco.__version__}'\n"
        "assert torch.cuda.is_available(), 'CUDA unavailable in venv'\n"
        "print('__VENV_OK__:' + json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'mujoco': mujoco.__version__, 'gpu': torch.cuda.get_device_name(0)}), flush=True)\n"
    )
    verify_env = os.environ.copy()
    verify_env["MUJOCO_GL"] = "egl"
    verify_env["PYOPENGL_PLATFORM"] = "egl"
    verify_env["MPLBACKEND"] = "Agg"
    rc_ver, out_ver, _ = run_cmd_streaming_hb(
        [str(venv_py), "-c", verify_code],
        timeout_s=60.0,
        label="verify_venv_cu124",
        env=verify_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    sanitized_ld = False
    if rc_ver != 0:
        print("[p8b_colab:env] Retrying venv verify with sanitized LD_LIBRARY_PATH (stripping host /usr/local/cuda*)...", flush=True)
        verify_env = _sanitize_ld_library_path(verify_env)
        rc_ver, out_ver, _ = run_cmd_streaming_hb(
            [str(venv_py), "-c", verify_code],
            timeout_s=60.0,
            label="verify_venv_cu124_clean_ld",
            env=verify_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        sanitized_ld = True
    if rc_ver != 0:
        raise RuntimeError(f"Isolated venv verification failed (rc={rc_ver}): {out_ver[-800:]}")
    ok_lines = [ln for ln in out_ver.splitlines() if ln.startswith("__VENV_OK__:")]
    if not ok_lines:
        raise RuntimeError(f"Missing __VENV_OK__ marker in venv probe output: {out_ver[-500:]}")
    ver_info = json.loads(ok_lines[-1].split(":", 1)[1])
    ver_info["sanitized_ld_library_path"] = sanitized_ld
    print(f"[p8b_colab:env] Verified isolated venv: {ver_info}", flush=True)

    # 3. Package & upload reusable relocatable env pack to gdrive:Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst
    t_pk = time.perf_counter()
    rc_pk, out_pk, _ = run_cmd_streaming_hb(
        ["tar", "--exclude=__pycache__", "-I", "zstd -T0 -3", "-cf", str(pack_local), "-C", str(ENV_DIR.parent), ENV_DIR.name],
        timeout_s=180.0,
        label="pack_env_zst",
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_pk != 0 or not pack_local.is_file():
        raise RuntimeError(f"Packing env pack failed (rc={rc_pk}): {out_pk[-400:]}")
    pack_bytes = pack_local.stat().st_size
    pack_sha = cer.sha256_file(pack_local)
    print(
        f"[p8b_colab:env] Packed {pack_local.name}: {pack_bytes / (1024**2):.1f} MiB, sha256={pack_sha[:16]}... "
        f"({time.perf_counter() - t_pk:.1f}s); uploading to Drive...",
        flush=True,
    )

    t_up = time.perf_counter()
    cli.upload_file(pack_local, ENV_PACK_DRIVE_REL, time.perf_counter() + DRIVE_TIMEOUT_S)
    meta_doc = {
        "name": "emb-mujoco-cu124.tar.zst",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_bytes,
        "sha256": pack_sha,
        "versions": ver_info,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_local = SCRATCH_ROOT / "emb-mujoco-cu124.tar.zst.sha256.json"
    meta_local.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    cli.upload_file(meta_local, ENV_PACK_META_REL, time.perf_counter() + 60.0)
    pack_local.unlink(missing_ok=True)
    print(f"[p8b_colab:env] Uploaded env pack to gdrive:{ENV_PACK_DRIVE_REL} in {time.perf_counter() - t_up:.1f}s!", flush=True)

    return venv_py, {
        "mode": "built_and_uploaded_env_pack",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_bytes,
        "sha256": pack_sha,
        "versions": ver_info,
        "bootstrap_and_upload_s": round(time.perf_counter() - t0, 2),
    }


def pull_inputs_and_dinov2(cli: RefreshableGDriveClient) -> Dict[str, Any]:
    """Pull compact immutable inputs (~73 MB) from Drive + Apache-2.0 facebook/dinov2-small (88 MB) from HF CDN."""
    import requests

    p7b_dir = SCRATCH_ROOT / "runs" / "stack_b_phase7b"
    s0_dir = SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"
    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
    for d in (p7b_dir, s0_dir, dino_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Pull compact immutable inputs from gdrive:Embodied_AI_Cloud/phase8b_inputs/
    dl_specs = [
        ("Embodied_AI_Cloud/phase8b_inputs/g1_phase7b_scene.mjb", p7b_dir / "g1_phase7b_scene.mjb", EXPECTED_MJB_SHA256),
        ("Embodied_AI_Cloud/phase8b_inputs/s0_contract.json", s0_dir / "s0_contract.json", EXPECTED_S0_CONTRACT_SHA256),
        ("Embodied_AI_Cloud/phase8b_inputs/g1_s0_policy.safetensors", s0_dir / "g1_s0_policy.safetensors", EXPECTED_S0_POLICY_SHA256),
    ]
    pulled: Dict[str, Any] = {}
    for rel, dst, exp_sha in dl_specs:
        t0 = time.perf_counter()
        cli.download_file(rel, dst, time.perf_counter() + DRIVE_TIMEOUT_S)
        got_sha = cer.sha256_file(dst)
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch on {dst.name}: got {got_sha}, expected {exp_sha}")
        pulled[dst.name] = {"bytes": dst.stat().st_size, "sha256": got_sha, "dl_s": round(time.perf_counter() - t0, 2)}
        print(f"[p8b_colab:in] Pulled {dst.name} ({dst.stat().st_size / (1024**2):.2f} MiB, sha={got_sha[:12]}...)", flush=True)

    # 2. Pull Apache-2.0 facebook/dinov2-small directly from HuggingFace CDN & hard-assert exact SHA-256!
    hf_base = "https://huggingface.co/facebook/dinov2-small/resolve/main"
    for fname, exp_sha in (("config.json", None), ("model.safetensors", EXPECTED_DINOV2_SHA256)):
        dst = dino_dir / fname
        t0 = time.perf_counter()
        with requests.get(f"{hf_base}/{fname}", stream=True, timeout=(15.0, 90.0)) as r:
            r.raise_for_status()
            with dst.open("wb") as fout:
                for chunk in r.iter_content(chunk_size=4 << 20):
                    if chunk:
                        fout.write(chunk)
        got_sha = cer.sha256_file(dst)
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"CRITICAL: DINOv2-Small SHA-256 mismatch: {got_sha} != {exp_sha}")
        pulled[f"dinov2/{fname}"] = {"bytes": dst.stat().st_size, "sha256": got_sha, "dl_s": round(time.perf_counter() - t0, 2)}
        print(f"[p8b_colab:hf] Pulled dinov2-small/{fname} ({dst.stat().st_size / (1024**2):.2f} MiB, sha={got_sha[:16]}... VERIFIED!)", flush=True)

    return pulled


def run_fail_fast_egl_and_unit_tests(
    venv_py: Path,
    run_env: Dict[str, str],
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Dict[str, Any]:
    """Fail-fast (< 0.1 CU) verify HARDWARE NVIDIA EGL dual-camera rendering (<25ms/frame) + ZMQ + 13/13 tests!"""
    egl_probe = (
        "import json, time, mujoco, numpy as np, zmq\n"
        "from OpenGL import GL\n"
        "m = mujoco.MjModel.from_binary_path('/content/scratch/runs/stack_b_phase7b/g1_phase7b_scene.mjb')\n"
        "d = mujoco.MjData(m)\n"
        "mujoco.mj_forward(m, d)\n"
        "r = mujoco.Renderer(m, height=224, width=224)\n"
        "r_ext = mujoco.Renderer(m, height=360, width=480)\n"
        "r._gl_context.make_current()\n"
        "gl_vendor = (GL.glGetString(GL.GL_VENDOR) or b'').decode('utf-8', 'replace')\n"
        "gl_renderer = (GL.glGetString(GL.GL_RENDERER) or b'').decode('utf-8', 'replace')\n"
        "r.update_scene(d, camera='head_rgb_cam'); img_h = r.render()\n"
        "r.update_scene(d, camera='chest_wide_cam'); img_c = r.render()\n"
        "t0 = time.perf_counter()\n"
        "for _ in range(20):\n"
        "    r.update_scene(d, camera='head_rgb_cam'); r.render()\n"
        "    r.update_scene(d, camera='chest_wide_cam'); r.render()\n"
        "ms_per_frame = (time.perf_counter() - t0) * 1000.0 / 40.0\n"
        "r_ext.update_scene(d); img_ext = r_ext.render()\n"
        "r.close(); r_ext.close()\n"
        "assert 'nvidia' in gl_vendor.lower(), f'FAIL-FAST: EGL fell back to software renderer! vendor={gl_vendor} renderer={gl_renderer}'\n"
        "assert ms_per_frame < 25.0, f'FAIL-FAST: EGL render too slow ({ms_per_frame:.2f} ms/frame >= 25 ms)'\n"
        "assert img_h.shape == (224, 224, 3) and float(img_h.std()) > 5.0, f'Bad head render std={img_h.std()}'\n"
        "assert img_c.shape == (224, 224, 3) and float(img_c.std()) > 5.0, f'Bad chest render std={img_c.std()}'\n"
        "assert img_ext.shape == (360, 480, 3) and float(img_ext.std()) > 5.0, f'Bad ext render std={img_ext.std()}'\n"
        "ctx = zmq.Context.instance()\n"
        "rep = ctx.socket(zmq.REP); port = rep.bind_to_random_port('tcp://127.0.0.1')\n"
        "req = ctx.socket(zmq.REQ); req.connect(f'tcp://127.0.0.1:{port}')\n"
        "req.send(b'ping'); assert rep.recv() == b'ping'; rep.send(b'pong'); assert req.recv() == b'pong'\n"
        "req.close(0); rep.close(0)\n"
        "print('__EGL_OK__:' + json.dumps({'egl_ok': True, 'gl_vendor': gl_vendor, 'gl_renderer': gl_renderer, 'ms_per_frame': round(ms_per_frame, 3), 'head_std': round(float(img_h.std()), 2), 'chest_std': round(float(img_c.std()), 2), 'zmq_ok': True}), flush=True)\n"
    )
    rc_e, out_e, dt_e = run_cmd_streaming_hb(
        [str(venv_py), "-c", egl_probe],
        timeout_s=60.0,
        label="fail_fast_egl_zmq_probe",
        env=run_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_e != 0:
        raise RuntimeError(f"FAIL-FAST EGL/ZMQ PROBE FAILED (rc={rc_e}): {out_e[-600:]}")
    egl_lines = [ln for ln in out_e.splitlines() if ln.startswith("__EGL_OK__:")]
    egl_res = json.loads(egl_lines[-1].split(":", 1)[1])

    rc_t, out_t, dt_t = run_cmd_streaming_hb(
        [str(venv_py), "-m", "unittest", "-v", str(STACK_B_DIR / "test_phase8b.py")],
        timeout_s=120.0,
        label="colab_test_phase8b",
        env=run_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_t != 0:
        raise RuntimeError(f"test_phase8b.py FAILED on Colab L4 (rc={rc_t}): {out_t[-600:]}")
    return {"egl_zmq": egl_res, "egl_probe_s": dt_e, "unit_tests_passed": True, "unit_tests_s": dt_t}


def upload_phase8b_outputs(
    cli: RefreshableGDriveClient,
    run_dir: Path,
    p7b_dir: Path,
    *,
    already_uploaded_hashes: Optional[Dict[str, str]] = None,
    inter_file_pause_s: float = 0.6,
) -> Dict[str, Any]:
    """Upload all final Phase 8B artifacts + SHA-256 manifest with SHA-256 dedup, pacing, & per-file retry."""
    drive_base = "Embodied_AI_Cloud/runs/stack_b_phase8b"
    artifact_files: List[Path] = []
    patterns = [
        "*.json",
        "*.safetensors",
        "jepa_v8_phase8b_preview.png",
        "colab_vram_p8b.csv",
        "sample_bg_*.png",
    ]
    seen = set()
    for pat in patterns:
        for fp in sorted(run_dir.glob(pat)):
            if fp.is_file() and fp.name not in seen and not fp.name.startswith("ready_"):
                seen.add(fp.name)
                artifact_files.append(fp)

    # Also copy Phase 7B collection verification report (proving G1-0 >= 95% & rollback_err == 0.0 on Colab L4)
    p7_col_rep = p7b_dir / "g1_phase7b_collection_report.json"
    if p7_col_rep.is_file():
        dst_rep = run_dir / "g1_phase7b_collection_report_colab_l4.json"
        shutil.copy2(p7_col_rep, dst_rep)
        if dst_rep.name not in seen:
            artifact_files.append(dst_rep)

    uploaded_cache = dict(already_uploaded_hashes or {})
    manifest_files: Dict[str, Any] = {}
    failed_files: Dict[str, str] = {}
    skipped_dedup = 0
    t0 = time.perf_counter()
    for fp in artifact_files:
        f_sha = cer.sha256_file(fp)
        f_bytes = fp.stat().st_size
        if uploaded_cache.get(fp.name) == f_sha:
            skipped_dedup += 1
            manifest_files[fp.name] = {
                "bytes": f_bytes,
                "sha256": f_sha,
                "drive_path": f"gdrive:{drive_base}/{fp.name}",
                "dedup_skipped": True,
            }
            print(f"[p8b_colab:ul] Skipped unchanged {fp.name} (already uploaded mid-run, sha={f_sha[:12]}...)", flush=True)
            continue
        try:
            cli.upload_file(fp, f"{drive_base}/{fp.name}", time.perf_counter() + DRIVE_TIMEOUT_S)
            uploaded_cache[fp.name] = f_sha
            manifest_files[fp.name] = {
                "bytes": f_bytes,
                "sha256": f_sha,
                "drive_path": f"gdrive:{drive_base}/{fp.name}",
            }
            print(f"[p8b_colab:ul] Uploaded {fp.name} ({f_bytes / (1024**2):.2f} MiB, sha={f_sha[:12]}...)", flush=True)
            if inter_file_pause_s > 0.0:
                time.sleep(inter_file_pause_s)
        except Exception as exc_f:
            failed_files[fp.name] = str(exc_f)
            print(f"[p8b_colab:ul] WARN: upload failed for {fp.name} ({exc_f}); continuing remaining files!", flush=True)

    manifest = {
        "schema": "phase8b_colab_manifest_v1",
        "drive_base": f"gdrive:{drive_base}",
        "files": manifest_files,
        "failed_files": failed_files,
    }
    man_path = run_dir / "phase8b_manifest.sha256.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cli.upload_file(man_path, f"{drive_base}/{man_path.name}", time.perf_counter() + DRIVE_TIMEOUT_S)
    return {
        "drive_base": f"gdrive:{drive_base}",
        "num_files": len(manifest_files) + 1,
        "skipped_dedup": skipped_dedup,
        "failed_files": failed_files,
        "upload_elapsed_s": round(time.perf_counter() - t0, 2),
        "manifest_sha256": cer.sha256_file(man_path),
        "files": manifest_files,
    }


def main() -> int:
    job_path = WORKSPACE / "phase8b_job.json"
    job = json.loads(job_path.read_text(encoding="utf-8")) if job_path.is_file() else {}
    session_name = str(job.get("session", "emb_p8b_l4"))
    cu_budget = float(job.get("cu_budget_limit", 20.0))
    auto_unassign = bool(job.get("auto_unassign", True))
    drive_remote = cer.validate_drive_target(str(job.get("drive_remote", DEFAULT_DRIVE_REMOTE)))

    _ensure_scratch_symlink()
    p7b_dir = SCRATCH_ROOT / "runs" / "stack_b_phase7b"
    run_dir = SCRATCH_ROOT / "runs" / "stack_b_phase8b"
    s0_dir = SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"
    run_dir.mkdir(parents=True, exist_ok=True)
    p7b_dir.mkdir(parents=True, exist_ok=True)

    start_ts = time.monotonic()
    gpu_info = cer.probe_gpu_honest()
    tier = str(gpu_info["gpu_tier"])
    cu_rate = float(job.get("cu_rate_per_hour") or {"L4": 2.33, "A100_80GB": 13.08, "A100_40GB": 10.0, "T4": 1.17}.get(tier, 2.33))

    vram_logger = ColabVRAMLogger(
        csv_path=run_dir / "colab_vram_p8b.csv",
        json_path=run_dir / "colab_vram_telemetry_p8b.json",
        gpu_info=gpu_info,
    )
    vram_logger.start()

    report: Dict[str, Any] = {
        "status": "FAIL",
        "phase": "8B_Stage_M1_Colab_L4",
        "ts_start_utc": datetime.now(timezone.utc).isoformat(),
        "session": session_name,
        "gpu": gpu_info,
        "cu_budget_limit": cu_budget,
        "cu_rate_est_per_hr": cu_rate,
        "steps": {},
        "error": None,
    }

    cli: Optional[RefreshableGDriveClient] = None
    try:
        if not gpu_info.get("gpu_available"):
            raise RuntimeError(f"FAIL-FAST: No GPU allocated on Colab session ({gpu_info})")
        print(
            f"[p8b_colab] START session={session_name} | GPU={gpu_info['gpu_name']} ({gpu_info['vram_gib']} GiB, tier={tier}) | "
            f"budget={cu_budget} CU @ {cu_rate} CU/hr",
            flush=True,
        )

        cli = RefreshableGDriveClient(RCLONE_SHM_CONF)
        nv_egl_icd = ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)

        # 1. Env pack bootstrap/restore + upload (`emb-mujoco-cu124.tar.zst`)
        venv_py, env_pack_info = ensure_emb_mujoco_env_pack(cli, start_ts, cu_rate, cu_budget)
        report["steps"]["env_pack"] = env_pack_info

        # 2. Pull compact immutable inputs (~73 MB) + Apache-2.0 facebook/dinov2-small (88 MB)
        report["steps"]["inputs_and_dinov2"] = pull_inputs_and_dinov2(cli)

        # Shared subprocess env for all Phase 7B/8B scripts
        run_env = os.environ.copy()
        if env_pack_info.get("versions", {}).get("sanitized_ld_library_path"):
            run_env = _sanitize_ld_library_path(run_env)
        run_env["MUJOCO_GL"] = "egl"
        run_env["PYOPENGL_PLATFORM"] = "egl"
        run_env["MUJOCO_EGL_DEVICE_ID"] = "0"
        if nv_egl_icd is not None and nv_egl_icd.is_file():
            run_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nv_egl_icd)
        run_env["MPLBACKEND"] = "Agg"
        run_env["PYTHONUNBUFFERED"] = "1"
        run_env["PYTHONPATH"] = str(STACK_B_DIR)
        run_env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
        run_env["GPU_EXEC_HOST_INDICES"] = f"colab_{tier}"

        # 3. Fail-fast (< 0.1 CU) EGL + ZMQ + 13/13 CPU/Env unit-test preflight!
        report["steps"]["preflight_egl_and_tests"] = run_fail_fast_egl_and_unit_tests(
            venv_py, run_env, start_ts, cu_rate, cu_budget
        )

        # 4. Step 8B-0a: Deterministic Dual-Camera Demos (120, G1-0 >= 95%) & 512 K=4 Forks (rollback_err == 0.0)
        print("[p8b_colab] === STEP 8B-0a: phase7b_collect_data.py (120 demos + 512 forks on L4) ===", flush=True)
        rc0a, out0a, dt0a = run_cmd_streaming_hb(
            [
                str(venv_py), str(STACK_B_DIR / "phase7b_collect_data.py"),
                "--out-dir", str(p7b_dir),
                "--ckpt-dir", str(s0_dir),
                "--num-demos", "120",
                "--num-forks", "512",
                "--skip-if-exists",
            ],
            timeout_s=1200.0,
            label="step_8b0a_collect_demos_forks",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc0a != 0:
            raise RuntimeError(f"Step 8B-0a failed (rc={rc0a}): {out0a[-600:]}")
        c7_rep = json.loads((p7b_dir / "g1_phase7b_collection_report.json").read_text(encoding="utf-8"))
        assert c7_rep["g1_0_expert_gate"]["passed"] is True, f"G1-0 gate failed: {c7_rep['g1_0_expert_gate']}"
        assert float(c7_rep["forks"]["rollback_max_abs_err"]) == 0.0
        report["steps"]["step_8b0a_base_demos_forks"] = {
            "elapsed_s": dt0a,
            "g1_0_expert_gate": c7_rep["g1_0_expert_gate"],
            "rollback_max_abs_err": c7_rep["forks"]["rollback_max_abs_err"],
            "demos_sha256": c7_rep["demos"]["sha256"],
            "forks_sha256": c7_rep["forks"]["sha256"],
        }

        # 5. Step 8B-0b: Native MuJoCo 3D Procedural Cross-BG Pairs (Train 3000..3099 K=3 & Val 3100..3119 n=80)
        print("[p8b_colab] === STEP 8B-0b: phase8b_collect_bg_pairs.py (MuJoCo Cross-BG Pairs) ===", flush=True)
        rc0b, out0b, dt0b = run_cmd_streaming_hb(
            [
                str(venv_py), str(STACK_B_DIR / "phase8b_collect_bg_pairs.py"),
                "--data-dir", str(p7b_dir),
                "--out-dir", str(run_dir),
                "--ckpt-dir", str(s0_dir),
                "--k-bg-train", "3",
                "--num-val-forks", "80",
                "--skip-if-exists",
            ],
            timeout_s=1200.0,
            label="step_8b0b_collect_bg_pairs",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc0b != 0:
            raise RuntimeError(f"Step 8B-0b failed (rc={rc0b}): {out0b[-600:]}")
        report["steps"]["step_8b0b_bg_pairs"] = {
            "elapsed_s": dt0b,
            "summary": json.loads((run_dir / "phase8b_bg_pairs_report.json").read_text(encoding="utf-8")),
        }

        # 6. Step 8B-1: Train Fair 3-Arm CALI-JEPA-v8 + REM-P4-3 Flow Policies + Anti-BG Probes
        print("[p8b_colab] === STEP 8B-1: phase8b_train_jepa_and_policy.py (3 Fair Arms + Anti-BG Probes) ===", flush=True)
        rc1, out1, dt1 = run_cmd_streaming_hb(
            [
                str(venv_py), str(STACK_B_DIR / "phase8b_train_jepa_and_policy.py"),
                "--data-dir", str(p7b_dir),
                "--out-dir", str(run_dir),
                "--wm-epochs", "55",
                "--policy-epochs", "85",
            ],
            timeout_s=4200.0,
            label="step_8b1_train_cali_jepa_flow",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc1 != 0:
            raise RuntimeError(f"Step 8B-1 failed (rc={rc1}): {out1[-600:]}")
        s1_rep = json.loads((run_dir / "phase8b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
        report["steps"]["step_8b1_train"] = {
            "elapsed_s": dt1,
            "rem_p4_3_same_init_verified": s1_rep["rem_p4_3_same_init_verified"],
            "policy_init_checksum": s1_rep["policy_init_checksum"],
            "peak_torch_vram_mib": s1_rep["peak_torch_vram_mib"],
            "anti_bg_probes": s1_rep["stage1_eval"]["anti_background_override_probes_3100_3119"],
        }

        # Mid-run durable Drive checkpoint of Step 8B-1 weights + report before Step 8B-2 eval starts!
        # Records exact uploaded SHA-256 digests so final upload skips unchanged files (zero QPS burst!).
        print("[p8b_colab] === MID-RUN BACKUP: Uploading Step 8B-1 checkpoints & report to Drive ===", flush=True)
        mid_uploaded_hashes: Dict[str, str] = {}
        try:
            for pat in ("phase8b_stage1_and_policy_report.json", "phase8b_bg_pairs_report.json", "flow_stats_*.json", "*.safetensors"):
                for fp in sorted(run_dir.glob(pat)):
                    if fp.is_file():
                        f_sha = cer.sha256_file(fp)
                        cli.upload_file(fp, f"Embodied_AI_Cloud/runs/stack_b_phase8b/{fp.name}", time.perf_counter() + DRIVE_TIMEOUT_S)
                        mid_uploaded_hashes[fp.name] = f_sha
                        print(f"[p8b_colab:mid_ul] Backed up {fp.name} ({fp.stat().st_size / (1024**2):.2f} MiB)", flush=True)
                        time.sleep(0.6)
        except Exception as exc_mid:
            print(f"[p8b_colab:mid_ul] WARN: mid-run backup skipped ({exc_mid}); continuing to Step 8B-2!", flush=True)

        # 7. Step 8B-2: Zero-Leakage Cal (3100..3119) + 4-Domain Suite A (n=288) + 4-Way Suite B MRC (n=12)
        print("[p8b_colab] === STEP 8B-2: phase8b_closed_loop_eval.py (Cal + 4-Domain Suite A + 4-Way Suite B) ===", flush=True)
        rc2, out2, dt2 = run_cmd_streaming_hb(
            [
                str(venv_py), str(STACK_B_DIR / "phase8b_closed_loop_eval.py"),
                "--run-dir", str(run_dir),
                "--scene-mjb", str(p7b_dir / "g1_phase7b_scene.mjb"),
                "--ckpt-dir", str(s0_dir),
                "--code-dir", str(STACK_B_DIR),
            ],
            timeout_s=3600.0,
            label="step_8b2_closed_loop_eval",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc2 != 0:
            raise RuntimeError(f"Step 8B-2 failed (rc={rc2}): {out2[-600:]}")
        report["steps"]["step_8b2_closed_loop_eval"] = {"elapsed_s": dt2}

        # 8. Stop 1 Hz VRAM logger & embed honest Colab L4 telemetry into closed-loop eval JSON before rendering preview!
        vram_summary = vram_logger.stop_and_save()
        eval_json_p = run_dir / "phase8b_closed_loop_eval.json"
        eval_doc = json.loads(eval_json_p.read_text(encoding="utf-8"))
        eval_doc["colab_vram_telemetry"] = {k: v for k, v in vram_summary.items() if k != "series_mib"}
        eval_json_p.write_text(json.dumps(eval_doc, indent=2), encoding="utf-8")
        report["vram_telemetry"] = eval_doc["colab_vram_telemetry"]

        # 9. Step 8B-3: Render < 1 MB Composite Preview PNG
        print("[p8b_colab] === STEP 8B-3: phase8b_make_preview.py (<1 MB Preview PNG) ===", flush=True)
        rc3, out3, dt3 = run_cmd_streaming_hb(
            [
                str(venv_py), str(STACK_B_DIR / "phase8b_make_preview.py"),
                "--run-dir", str(run_dir),
                "--out-png", str(run_dir / "jepa_v8_phase8b_preview.png"),
            ],
            timeout_s=120.0,
            label="step_8b3_preview_png",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc3 != 0:
            raise RuntimeError(f"Step 8B-3 preview failed (rc={rc3}): {out3[-600:]}")
        report["steps"]["step_8b3_preview"] = {
            "elapsed_s": dt3,
            "bytes": (run_dir / "jepa_v8_phase8b_preview.png").stat().st_size,
            "sha256": cer.sha256_file(run_dir / "jepa_v8_phase8b_preview.png"),
        }

        # 10. Upload ALL final artifacts to gdrive:Embodied_AI_Cloud/runs/stack_b_phase8b/
        print("[p8b_colab] === STEP M1-5: Uploading Phase 8B Artifacts to gdrive:Embodied_AI_Cloud/runs/stack_b_phase8b/ ===", flush=True)
        ul_summary = upload_phase8b_outputs(cli, run_dir, p7b_dir, already_uploaded_hashes=mid_uploaded_hashes)
        report["steps"]["gdrive_upload"] = ul_summary
        if ul_summary.get("failed_files"):
            raise RuntimeError(f"GDrive upload failed for {len(ul_summary['failed_files'])} file(s): {list(ul_summary['failed_files'].keys())}")
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        print(f"[p8b_colab] FATAL ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        if "vram_telemetry" not in report:
            try:
                vs = vram_logger.stop_and_save()
                report["vram_telemetry"] = {k: v for k, v in vs.items() if k != "series_mib"}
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
                cli.upload_file(
                    final_part,
                    "Embodied_AI_Cloud/runs/stack_b_phase8b/phase8b_colab_final_report.json",
                    time.perf_counter() + 60.0,
                )
            except Exception as exc:
                print(f"[p8b_colab] WARN: final report upload failed: {exc}", file=sys.stderr, flush=True)

        # Unconditionally zero-overwrite + unlink ALL RAM/temp secret files on teardown (NEVER gated on auto_unassign!)
        for secret_p in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF):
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
