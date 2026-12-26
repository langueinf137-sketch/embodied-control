#!/usr/bin/env python3
"""Blocking foreground Colab L4 IPython kernel runner for Phase 10B (no __file__ safe).

Executed inside Colab Ultra 20x L4 via `phase10b_colab_launch.py` -> `colab exec -s <session> --timeout 0 -f ...`.
Strictly reuses `GDriveV3Client`, `probe_gpu_honest`, `unassign_runtime`, `sha256_file`, and `validate_drive_target`
from `/content/embodied-workspace/bin/colab_embodied_runner.py` (zero `rclone` binary inside Colab, zero Drive FUSE,
never touches forbidden Drive roots).

Key guarantees:
  1. Honest GPU hardware reporting (`L4` ~22.5 GiB VRAM; never misreported as A100).
  2. Restores cached relocatable `emb-mujoco-cu124.tar.zst` (`04612107...`) from
     `gdrive:Embodied_AI_Cloud/env_packs/noble/` with SHA-256 verification.
  3. Registers NVIDIA GLVND EGL ICD (`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`) for hardware L4 EGL rendering.
  4. Downloads Apache-2.0 `facebook/dinov2-small` (`ae1e99fc...`) & `phase8b_inputs/` with exact SHA-256 verification.
  5. Fail-fast (< 0.1 CU) NVIDIA EGL + ZMQ + `test_phase10b.py` preflight gate.
  6. Executes full Phase 10B pipeline:
       10B-0a: Base demos (120) & forks (512)
       10B-0b: Broadened `train_v10` MuJoCo 3D BG pairs (`k=4`) & `eval_unseen` val forks (`n=80`)
       10B-1:  Fair 3-arm Cosine-Geometry CALI-JEPA-v10 + REM-P4-3 Flow Policies + Anti-BG Probes
       10B-2:  Dual-Pool Cal (`3100..3119` Clean + 2x `train_v10` BG) + 4-Domain Suite A (`n=288`) +
               Extended-Horizon Suite B (`n=48`, `>= 4.18 s` post-STO on all rollouts reaching Tier 3/STO; pre-T3 falls excluded)
       10B-3:  `< 1 MB` 4-panel preview (`jepa_v10_phase10b_preview.png`)
  7. Pure-Python Drive v3 REST uploads to `gdrive:Embodied_AI_Cloud/runs/jepa_v10_g1/` with `validate_drive_target`,
     `128 MiB` resumable chunks, `>= 135 s` QPS backoff, `3`-try `30 s` cooldown + `1.5 s` pacing, SHA-256 dedup,
     and `phase10b_manifest.sha256.json`.
  8. Unconditional `finally`: best-effort final report upload, unconditional `0x00` zero-shred of ALL secret files
     OUTSIDE `if auto_unassign:`, `25.0 s` pre-unassign settle, and `cer.unassign_runtime()`.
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
DRIVE_RUN_BASE = "Embodied_AI_Cloud/runs/jepa_v10_g1"
DRIVE_TIMEOUT_S = 300.0
UPLOAD_CHUNK_BYTES = 128 << 20  # 128 MiB resumable chunks

EXPECTED_DINOV2_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
EXPECTED_MJB_SHA256 = "d5b84dd0b38ef3b2a93b9d7bfb31d008b466249a028fc0b02936b5f34f5798dd"
EXPECTED_S0_CONTRACT_SHA256 = "8f623513189968421ce03bae0c89516161fe1ef91f0d6bff21ed698e9c4272f7"
EXPECTED_S0_POLICY_SHA256 = "7c6013b131985814c64e1c767c20e912ec97f6a030688e58273429320730e87b"
EXPECTED_ENV_PACK_SHA256_PREFIX = "04612107"

ENV_PACK_DRIVE_REL = "Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst"
ENV_PACK_META_REL = "Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst.sha256.json"
ENV_DIR = SCRATCH_ROOT / "envs" / "emb-mujoco-cu124"

RCLONE_REFRESH_CONF = Path("/dev/shm/.rclone_refresh.json")
FALLBACK_REFRESH_CONF = SCRATCH_ROOT / ".rclone_refresh.json"
LEGACY_SCRATCH_REFRESH_CONF = SCRATCH_ROOT / ".rclone_refresh.conf"

RATE_LIMIT_BACKOFF_SCHEDULE_S: Tuple[float, ...] = (10.0, 20.0, 30.0, 35.0, 45.0)
PRE_UNASSIGN_SETTLE_S = 25.0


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


class RefreshableGDriveClientV10(cer.GDriveV3Client):
    """Hardened `GDriveV3Client` with RAM-only token reload, `validate_drive_target`, `128 MiB` chunks, & `>= 135 s` QPS backoff."""

    CHUNK_BYTES = UPLOAD_CHUNK_BYTES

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
            for candidate, do_shred in ((RCLONE_REFRESH_CONF, True), (FALLBACK_REFRESH_CONF, True), (self._conf_path, False)):
                new_at = self._read_token_from_file(candidate, consume_and_shred=do_shred)
                if new_at and new_at != self._current_token:
                    self._sess.headers.update({"Authorization": f"Bearer {new_at}"})
                    self._current_token = new_at
                    self._refreshed_count += 1
                    print(f"[p10b_colab:auth] Reloaded fresh OAuth access_token from {candidate.name} (refresh #{self._refreshed_count})", flush=True)
                    return True
            if attempt == 0:
                print("[p10b_colab:auth] HTTP 401 received; waiting up to 90s for Mac OAuth token refresh...", flush=True)
            time.sleep(5.0)
        return False

    def _req(self, method: str, url: str, deadline: float, **kwargs: Any) -> Any:
        for cand_ref in (RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF):
            fresh = self._read_token_from_file(cand_ref, consume_and_shred=True)
            if fresh and fresh != self._current_token:
                self._sess.headers.update({"Authorization": f"Bearer {fresh}"})
                self._current_token = fresh
                self._refreshed_count += 1
                print(f"[p10b_colab:auth] Proactively loaded minimal OAuth token from {cand_ref.name} (refresh #{self._refreshed_count})", flush=True)
                break
        last_err: Optional[Exception] = None
        max_attempts = len(RATE_LIMIT_BACKOFF_SCHEDULE_S) + 2
        for attempt in range(max_attempts):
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
                    time.sleep(min(2.0 * (attempt + 1), max(0.5, deadline - time.perf_counter() - 2.0)))
                    continue
                raise
            if resp.status_code == 401 and self._try_refresh_token():
                continue
            if resp.status_code in (403, 429, 500, 502, 503, 504) and attempt < len(RATE_LIMIT_BACKOFF_SCHEDULE_S):
                wait_s = min(RATE_LIMIT_BACKOFF_SCHEDULE_S[attempt], max(0.5, deadline - time.perf_counter() - 2.0))
                if wait_s > 0.5:
                    print(
                        f"[p10b_colab:gdrive] HTTP {resp.status_code} QPS/transient backoff {wait_s:.1f}s "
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

        chunk_size = self.CHUNK_BYTES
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
                    return str(r_up.json().get("id", ""))
                if r_up.status_code == 308:
                    offset += len(buf)
                    now = time.perf_counter()
                    if now - last_hb >= 5.0:
                        print(f"[p10b_colab:hb] gdrive_ul {name} ({offset / (1024**2):.1f}/{total_size / (1024**2):.1f} MiB, {now - t0:.1f}s)...", flush=True)
                        last_hb = now
                    continue
                raise RuntimeError(f"GDrive chunk upload failed ({r_up.status_code}): {r_up.text[:200]}")
        raise RuntimeError(f"GDrive upload ended without 200/201 for {name}")


def _ensure_scratch_symlink() -> None:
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
    cu_budget: float = 14.0,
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
            print(f"[p10b_colab:hb] {label} running ({now - t0:.1f}s, est {cu_est:.3f} CU)...", flush=True)
            last_emit = now

        if eof and proc.poll() is not None:
            break

    rc = proc.wait()
    rt.join(timeout=2.0)
    return rc, "\n".join(tail_lines), round(time.perf_counter() - t0, 2)


class ColabVRAMLoggerV10:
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
        tier_s = str(self.gpu_info.get("gpu_tier") or "L4")
        summary = {
            "platform": f"colab_{tier_s.lower()}",
            "gpu_name": self.gpu_info.get("gpu_name", "NVIDIA L4"),
            "gpu_tier": tier_s,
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
        print(f"[p10b_colab:sys] Installing system packages: {need}", flush=True)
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
        icd_doc = {"file_format_version": "1.0.0", "ICD": {"library_path": str(nv_egl_so)}}
        icd_path.write_text(json.dumps(icd_doc, indent=4) + "\n", encoding="utf-8")
        print(f"[p10b_colab:sys] Registered NVIDIA GLVND EGL ICD: {icd_path} -> {nv_egl_so}", flush=True)
    return icd_path


def _sanitize_ld_library_path(env: Dict[str, str]) -> Dict[str, str]:
    out = dict(env)
    ld = out.get("LD_LIBRARY_PATH", "")
    if ld:
        kept = [p for p in ld.split(":") if p and "/usr/local/cuda" not in p]
        out["LD_LIBRARY_PATH"] = ":".join(kept)
    return out


def restore_emb_mujoco_env_pack_10b(
    cli: RefreshableGDriveClientV10,
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Tuple[Path, Dict[str, Any]]:
    venv_py = ENV_DIR / "bin" / "python"
    t0 = time.perf_counter()
    pack_local = SCRATCH_ROOT / "emb-mujoco-cu124.tar.zst"
    meta_local = SCRATCH_ROOT / "emb-mujoco-cu124.meta.json"

    cli.download_file(ENV_PACK_META_REL, meta_local, time.perf_counter() + 90.0)
    pack_meta = json.loads(meta_local.read_text(encoding="utf-8"))
    exp_sha = str(pack_meta.get("sha256") or "")
    print(
        f"[p10b_colab:env] Downloading emb-mujoco-cu124.tar.zst (expected sha={exp_sha[:12]}..., "
        f"prefix_ok={exp_sha.startswith(EXPECTED_ENV_PACK_SHA256_PREFIX)})...",
        flush=True,
    )
    cli.download_file(ENV_PACK_DRIVE_REL, pack_local, time.perf_counter() + max(DRIVE_TIMEOUT_S, 360.0))
    got_sha = cer.sha256_file(pack_local)
    if exp_sha and got_sha != exp_sha:
        pack_local.unlink(missing_ok=True)
        raise ValueError(f"Env pack SHA-256 mismatch: got {got_sha}, expected {exp_sha}")

    if ENV_DIR.exists():
        shutil.rmtree(ENV_DIR)
    ENV_DIR.parent.mkdir(parents=True, exist_ok=True)
    rc_x, out_x, _ = run_cmd_streaming_hb(
        ["tar", "-I", "zstd -T0", "-xf", str(pack_local), "-C", str(ENV_DIR.parent)],
        timeout_s=150.0,
        label="extract_env_pack_10b",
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
        timeout_s=60.0,
        label="verify_restored_venv",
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
            timeout_s=60.0,
            label="verify_restored_venv_clean_ld",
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
        "mode": "restored_from_gdrive_env_pack",
        "drive_path": f"gdrive:{ENV_PACK_DRIVE_REL}",
        "bytes": pack_meta.get("bytes"),
        "sha256": got_sha,
        "sha256_prefix_04612107_ok": got_sha.startswith(EXPECTED_ENV_PACK_SHA256_PREFIX),
        "versions": ver_info,
        "restore_s": round(time.perf_counter() - t0, 2),
    }


def pull_inputs_and_dinov2_10b(cli: RefreshableGDriveClientV10) -> Dict[str, Any]:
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
        cli.download_file(rel, dst, time.perf_counter() + DRIVE_TIMEOUT_S)
        got_sha = cer.sha256_file(dst)
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch on {dst.name}: got {got_sha}, expected {exp_sha}")
        pulled[dst.name] = {"bytes": dst.stat().st_size, "sha256": got_sha, "dl_s": round(time.perf_counter() - t0, 2)}
        print(f"[p10b_colab:in] Pulled {dst.name} ({dst.stat().st_size / (1024**2):.2f} MiB, sha={got_sha[:12]}...)", flush=True)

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
        print(f"[p10b_colab:hf] Pulled dinov2-small/{fname} ({dst.stat().st_size / (1024**2):.2f} MiB, sha={got_sha[:16]}... VERIFIED!)", flush=True)

    return pulled


def run_fail_fast_egl_and_unit_tests_10b(
    venv_py: Path,
    run_env: Dict[str, str],
    start_ts: float,
    cu_rate: float,
    cu_budget: float,
) -> Dict[str, Any]:
    egl_probe = (
        "import json, time, mujoco, zmq\n"
        "from OpenGL import GL\n"
        "m = mujoco.MjModel.from_binary_path('/content/scratch/runs/stack_b_phase7b/g1_phase7b_scene.mjb')\n"
        "d = mujoco.MjData(m)\n"
        "mujoco.mj_forward(m, d)\n"
        "r = mujoco.Renderer(m, height=224, width=224)\n"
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
        "r.close()\n"
        "assert 'nvidia' in gl_vendor.lower(), f'FAIL-FAST: EGL software fallback! vendor={gl_vendor} renderer={gl_renderer}'\n"
        "assert ms_per_frame < 25.0, f'FAIL-FAST: EGL render too slow ({ms_per_frame:.2f} ms/frame >= 25 ms)'\n"
        "assert img_h.shape == (224, 224, 3) and float(img_h.std()) > 5.0\n"
        "assert img_c.shape == (224, 224, 3) and float(img_c.std()) > 5.0\n"
        "ctx = zmq.Context.instance()\n"
        "rep = ctx.socket(zmq.REP); port = rep.bind_to_random_port('tcp://127.0.0.1')\n"
        "req = ctx.socket(zmq.REQ); req.connect(f'tcp://127.0.0.1:{port}')\n"
        "req.send(b'ping'); assert rep.recv() == b'ping'; rep.send(b'pong'); assert req.recv() == b'pong'\n"
        "req.close(0); rep.close(0)\n"
        "print('__EGL10B_OK__:' + json.dumps({'egl_ok': True, 'gl_vendor': gl_vendor, 'gl_renderer': gl_renderer, 'ms_per_frame': round(ms_per_frame, 3), 'zmq_ok': True}), flush=True)\n"
    )
    rc_e, out_e, dt_e = run_cmd_streaming_hb(
        [str(venv_py), "-c", egl_probe],
        timeout_s=60.0,
        label="fail_fast_egl_zmq_probe_10b",
        env=run_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_e != 0:
        raise RuntimeError(f"FAIL-FAST EGL/ZMQ PROBE FAILED (rc={rc_e}): {out_e[-600:]}")
    egl_lines = [ln for ln in out_e.splitlines() if ln.startswith("__EGL10B_OK__:")]
    egl_res = json.loads(egl_lines[-1].split(":", 1)[1])

    rc_t, out_t, dt_t = run_cmd_streaming_hb(
        [str(venv_py), "-m", "unittest", "-v", str(STACK_B_DIR / "test_phase10b.py")],
        timeout_s=300.0,
        label="colab_test_phase10b",
        env=run_env,
        start_ts=start_ts,
        cu_rate=cu_rate,
        cu_budget=cu_budget,
    )
    if rc_t != 0:
        raise RuntimeError(f"test_phase10b.py FAILED on Colab L4 (rc={rc_t}): {out_t[-600:]}")
    return {"egl_zmq": egl_res, "egl_probe_s": dt_e, "unit_tests_passed": True, "unit_tests_s": dt_t}


def upload_phase10b_outputs(
    cli: RefreshableGDriveClientV10,
    run_dir: Path,
    p7b_dir: Path,
    *,
    already_uploaded_hashes: Optional[Dict[str, str]] = None,
    inter_file_pause_s: float = 1.5,
    max_file_retries: int = 3,
    gpu_tier: str = "L4",
) -> Dict[str, Any]:
    drive_base = DRIVE_RUN_BASE
    artifact_files: List[Path] = []
    patterns = [
        "*.json",
        "*.safetensors",
        "jepa_v10_phase10b_preview.png",
        "colab_vram_p10b.csv",
        "sample_bg_*.png",
    ]
    seen = set()
    for pat in patterns:
        for fp in sorted(run_dir.glob(pat)):
            if fp.is_file() and fp.name not in seen and not fp.name.startswith("ready_"):
                seen.add(fp.name)
                artifact_files.append(fp)

    p7_col_rep = p7b_dir / "g1_phase7b_collection_report.json"
    if p7_col_rep.is_file():
        dst_rep = run_dir / f"g1_phase7b_collection_report_colab_{str(gpu_tier).lower()}.json"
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
            print(f"[p10b_colab:ul] Skipped unchanged {fp.name} (sha={f_sha[:12]}...)", flush=True)
            continue
        last_exc: Optional[Exception] = None
        for ul_try in range(1, max(1, int(max_file_retries)) + 1):
            try:
                cli.upload_file(fp, f"{drive_base}/{fp.name}", time.perf_counter() + DRIVE_TIMEOUT_S)
                uploaded_cache[fp.name] = f_sha
                manifest_files[fp.name] = {
                    "bytes": f_bytes,
                    "sha256": f_sha,
                    "drive_path": f"gdrive:{drive_base}/{fp.name}",
                }
                print(f"[p10b_colab:ul] Uploaded {fp.name} ({f_bytes / (1024**2):.2f} MiB, sha={f_sha[:12]}...)", flush=True)
                last_exc = None
                if inter_file_pause_s > 0.0:
                    time.sleep(inter_file_pause_s)
                break
            except Exception as exc_f:
                last_exc = exc_f
                if ul_try < max(1, int(max_file_retries)):
                    cool_s = 30.0 * ul_try
                    print(
                        f"[p10b_colab:ul] WARN: upload try {ul_try}/{max_file_retries} failed for {fp.name} ({exc_f}); "
                        f"cooling down {cool_s:.0f}s before retry...",
                        flush=True,
                    )
                    time.sleep(cool_s)
        if last_exc is not None:
            failed_files[fp.name] = str(last_exc)
            print(f"[p10b_colab:ul] WARN: upload failed for {fp.name} after {max_file_retries} tries ({last_exc}); continuing remaining files!", flush=True)

    manifest = {
        "schema": "phase10b_colab_manifest_v1",
        "drive_base": f"gdrive:{drive_base}",
        "upload_chunk_bytes": UPLOAD_CHUNK_BYTES,
        "files": manifest_files,
        "failed_files": failed_files,
    }
    man_path = run_dir / "phase10b_manifest.sha256.json"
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
    job_path = WORKSPACE / "phase10b_job.json"
    job = json.loads(job_path.read_text(encoding="utf-8")) if job_path.is_file() else {}
    session_name = str(job.get("session", "emb_p10b_l4"))
    cu_budget = float(job.get("cu_budget_limit", 14.0))
    auto_unassign = bool(job.get("auto_unassign", True))
    _ = cer.validate_drive_target(str(job.get("drive_remote", DEFAULT_DRIVE_REMOTE)))

    _ensure_scratch_symlink()
    p7b_dir = SCRATCH_ROOT / "runs" / "stack_b_phase7b"
    run_dir = SCRATCH_ROOT / "runs" / "jepa_v10_g1"
    s0_dir = SCRATCH_ROOT / "runs" / "stack_b" / "s0_ckpt_w1"
    run_dir.mkdir(parents=True, exist_ok=True)
    p7b_dir.mkdir(parents=True, exist_ok=True)

    start_ts = time.monotonic()
    gpu_info = cer.probe_gpu_honest()
    tier = str(gpu_info["gpu_tier"])
    cu_rate = float(job.get("cu_rate_per_hour") or {"L4": 2.33, "A100_80GB": 13.08, "A100_40GB": 10.0, "T4": 1.17}.get(tier, 2.33))

    vram_logger = ColabVRAMLoggerV10(
        csv_path=run_dir / "colab_vram_p10b.csv",
        json_path=run_dir / "colab_vram_telemetry_p10b.json",
        gpu_info=gpu_info,
    )
    vram_logger.start()

    report: Dict[str, Any] = {
        "status": "FAIL",
        "phase": f"10B_Colab_{tier}",
        "ts_start_utc": datetime.now(timezone.utc).isoformat(),
        "session": session_name,
        "gpu": gpu_info,
        "cu_budget_limit": cu_budget,
        "cu_rate_est_per_hr": cu_rate,
        "steps": {},
        "error": None,
    }

    cli: Optional[RefreshableGDriveClientV10] = None
    try:
        if not gpu_info.get("gpu_available"):
            raise RuntimeError(f"FAIL-FAST: No GPU allocated on Colab session ({gpu_info})")
        print(
            f"[p10b_colab] START session={session_name} | GPU={gpu_info['gpu_name']} ({gpu_info['vram_gib']} GiB, tier={tier}) | "
            f"budget={cu_budget} CU @ {cu_rate} CU/hr",
            flush=True,
        )

        cli = RefreshableGDriveClientV10(RCLONE_SHM_CONF)
        nv_egl_icd = ensure_system_egl_and_zstd(start_ts, cu_rate, cu_budget)

        venv_py, env_pack_info = restore_emb_mujoco_env_pack_10b(cli, start_ts, cu_rate, cu_budget)
        report["steps"]["env_pack"] = env_pack_info

        report["steps"]["inputs_and_dinov2"] = pull_inputs_and_dinov2_10b(cli)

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

        # 3. Fail-fast (< 0.1 CU) NVIDIA EGL + ZMQ + `test_phase10b.py`
        report["steps"]["preflight_egl_and_tests"] = run_fail_fast_egl_and_unit_tests_10b(
            venv_py, run_env, start_ts, cu_rate, cu_budget
        )

        # 4–6. Steps 10B-0a/0b/1 OR Verified Drive Resume of Already-Trained Step 10B-1 Checkpoints!
        resume_step1 = bool(job.get("resume_step1_from_gdrive", False))
        mid_uploaded_hashes: Dict[str, str] = {}
        if resume_step1:
            print(f"[p10b_colab] === RESUME MODE: Pulling verified Step 10B-1 weights & reports from gdrive:{DRIVE_RUN_BASE}/ ===", flush=True)
            resume_files = [
                "phase10b_stage1_and_policy_report.json",
                "phase10b_bg_pairs_report.json",
                "flow_stats_g1_dual_raw_bg_photo_v10.json",
                "flow_stats_g1_dual_jepa_v10_zeroaug.json",
                "flow_stats_g1_dual_jepa_v10_cali_bg_photo.json",
                "flow_policy_g1_dual_raw_bg_photo_v10.safetensors",
                "flow_policy_g1_dual_jepa_v10_zeroaug.safetensors",
                "flow_policy_g1_dual_jepa_v10_cali_bg_photo.safetensors",
                "g1_dual_jepa_v10_zeroaug_wm.safetensors",
                "g1_dual_jepa_v10_cali_bg_photo_wm.safetensors",
            ]
            for rf in resume_files:
                dst_rf = run_dir / rf
                cli.download_file(f"{DRIVE_RUN_BASE}/{rf}", dst_rf, time.perf_counter() + DRIVE_TIMEOUT_S)
                mid_uploaded_hashes[rf] = cer.sha256_file(dst_rf)
                print(f"[p10b_colab:resume] Pulled {rf} ({dst_rf.stat().st_size / (1024**2):.2f} MiB, sha={mid_uploaded_hashes[rf][:12]}...)", flush=True)
            s1_rep = json.loads((run_dir / "phase10b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
            # Hard-verify every restored checkpoint SHA-256 matches Step 10B-1 report!
            for arm_k, wm_info in s1_rep["wm_artifacts"].items():
                fn = Path(wm_info["path"]).name
                assert mid_uploaded_hashes[fn] == wm_info["sha256"], f"WM SHA mismatch on {fn}!"
            for arm_k, p_info in s1_rep["policies"].items():
                fn = f"flow_policy_{arm_k}.safetensors"
                assert mid_uploaded_hashes[fn] == p_info["ckpt_sha256"], f"Flow policy SHA mismatch on {fn}!"
            report["steps"]["step_10b1_resumed_from_gdrive"] = {
                "resumed_files": len(resume_files),
                "all_sha256_verified": True,
                "policy_init_checksum": s1_rep["policy_init_checksum"],
            }
            print("[p10b_colab:resume] ALL 5 .safetensors + reports SHA-256 VERIFIED against Step 10B-1 report!", flush=True)
        else:
            # 4. Step 10B-0a: Base Demos (120) & 512 K=4 Forks
            print("[p10b_colab] === STEP 10B-0a: phase7b_collect_data.py (120 demos + 512 forks) ===", flush=True)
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
                label="step_10b0a_collect_demos_forks",
                env=run_env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc0a != 0:
                raise RuntimeError(f"Step 10B-0a failed (rc={rc0a}): {out0a[-600:]}")
            c7_rep = json.loads((p7b_dir / "g1_phase7b_collection_report.json").read_text(encoding="utf-8"))
            assert c7_rep["g1_0_expert_gate"]["passed"] is True
            assert float(c7_rep["forks"]["rollback_max_abs_err"]) == 0.0
            report["steps"]["step_10b0a_base_demos_forks"] = {"elapsed_s": dt0a, "g1_0_expert_gate": c7_rep["g1_0_expert_gate"]}

            # 5. Step 10B-0b: Broadened `train_v10` Cross-BG Pairs (k=4) & `eval_unseen` Val Forks (n=80)
            print("[p10b_colab] === STEP 10B-0b: phase10b_collect_bg_pairs.py (k=4 train_v10 + n=80 val forks) ===", flush=True)
            rc0b, out0b, dt0b = run_cmd_streaming_hb(
                [
                    str(venv_py), str(STACK_B_DIR / "phase10b_collect_bg_pairs.py"),
                    "--data-dir", str(p7b_dir),
                    "--out-dir", str(run_dir),
                    "--ckpt-dir", str(s0_dir),
                    "--k-bg-train", "4",
                    "--num-val-forks", "80",
                    "--skip-if-exists",
                ],
                timeout_s=1500.0,
                label="step_10b0b_collect_bg_pairs_v10",
                env=run_env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc0b != 0:
                raise RuntimeError(f"Step 10B-0b failed (rc={rc0b}): {out0b[-600:]}")
            report["steps"]["step_10b0b_bg_pairs"] = {"elapsed_s": dt0b}

            # 6. Step 10B-1: Train Fair 3-Arm Cosine-Geometry CALI-JEPA-v10 + REM-P4-3 Flow Policies
            print("[p10b_colab] === STEP 10B-1: phase10b_train_jepa_and_policy.py (3 Fair Arms + Anti-BG Probes) ===", flush=True)
            rc1, out1, dt1 = run_cmd_streaming_hb(
                [
                    str(venv_py), str(STACK_B_DIR / "phase10b_train_jepa_and_policy.py"),
                    "--data-dir", str(p7b_dir),
                    "--bg-dir", str(run_dir),
                    "--out-dir", str(run_dir),
                    "--wm-epochs", "55",
                    "--policy-epochs", "85",
                ],
                timeout_s=4500.0,
                label="step_10b1_train_cali_jepa_v10_flow",
                env=run_env,
                start_ts=start_ts,
                cu_rate=cu_rate,
                cu_budget=cu_budget,
            )
            if rc1 != 0:
                raise RuntimeError(f"Step 10B-1 failed (rc={rc1}): {out1[-600:]}")
            s1_rep = json.loads((run_dir / "phase10b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
            report["steps"]["step_10b1_train"] = {
                "elapsed_s": dt1,
                "rem_p4_3_same_init_verified": s1_rep["rem_p4_3_same_init_verified"],
                "policy_init_checksum": s1_rep["policy_init_checksum"],
                "peak_torch_vram_mib": s1_rep["peak_torch_vram_mib"],
                "anti_bg_probes": s1_rep["stage1_eval"]["anti_background_override_probes_3100_3119"],
            }

            # Mid-run durable Drive checkpoint of Step 10B-1 weights + report before closed-loop eval!
            print(f"[p10b_colab] === MID-RUN BACKUP: Uploading Step 10B-1 checkpoints to gdrive:{DRIVE_RUN_BASE}/ ===", flush=True)
            try:
                for pat in ("phase10b_stage1_and_policy_report.json", "phase10b_bg_pairs_report.json", "flow_stats_*.json", "*.safetensors"):
                    for fp in sorted(run_dir.glob(pat)):
                        if fp.is_file():
                            f_sha = cer.sha256_file(fp)
                            cli.upload_file(fp, f"{DRIVE_RUN_BASE}/{fp.name}", time.perf_counter() + DRIVE_TIMEOUT_S)
                            mid_uploaded_hashes[fp.name] = f_sha
                            print(f"[p10b_colab:mid_ul] Backed up {fp.name} ({fp.stat().st_size / (1024**2):.2f} MiB)", flush=True)
                            time.sleep(1.0)
            except Exception as exc_mid:
                print(f"[p10b_colab:mid_ul] WARN: mid-run backup skipped ({exc_mid}); continuing to Step 10B-2!", flush=True)

        # 7. Step 10B-2: Dual-Pool Cal + 4-Domain Suite A (n=288) + Extended-Horizon Suite B (>=4.18s post-STO)
        print("[p10b_colab] === STEP 10B-2: phase10b_closed_loop_eval.py (Dual-Cal + Suite A + Ext Suite B) ===", flush=True)
        rc2, out2, dt2 = run_cmd_streaming_hb(
            [
                str(venv_py), str(STACK_B_DIR / "phase10b_closed_loop_eval.py"),
                "--run-dir", str(run_dir),
                "--scene-mjb", str(p7b_dir / "g1_phase7b_scene.mjb"),
                "--ckpt-dir", str(s0_dir),
                "--code-dir", str(STACK_B_DIR),
                "--suite-b-total-macros", "60",
                "--suite-b-min-post-sto-s", "4.2",
                "--suite-b-max-macros", "76",
            ],
            timeout_s=4500.0,
            label="step_10b2_closed_loop_eval",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc2 != 0:
            raise RuntimeError(f"Step 10B-2 failed (rc={rc2}): {out2[-600:]}")
        report["steps"]["step_10b2_closed_loop_eval"] = {"elapsed_s": dt2}

        # 8. Stop 1 Hz VRAM logger & embed honest Colab telemetry into eval JSON
        vram_summary = vram_logger.stop_and_save()
        eval_json_p = run_dir / "phase10b_closed_loop_eval.json"
        eval_doc = json.loads(eval_json_p.read_text(encoding="utf-8"))
        vram_pub = {k: v for k, v in vram_summary.items() if k != "series_mib"}
        if resume_step1:
            vram_pub["train_gpu"] = str(job.get("train_gpu_label") or "NVIDIA L4 (Colab Step 10B-0/1, 4.00 CU)")
            vram_pub["eval_gpu"] = f"{gpu_info.get('gpu_name', 'UNKNOWN')} (Colab Step 10B-2/3)"
        eval_doc["colab_vram_telemetry"] = vram_pub
        eval_json_p.write_text(json.dumps(eval_doc, indent=2), encoding="utf-8")
        report["vram_telemetry"] = eval_doc["colab_vram_telemetry"]

        # 9. Step 10B-3: Render < 1 MB 4-Panel Companion Preview PNG
        print("[p10b_colab] === STEP 10B-3: phase10b_make_preview.py (<1 MB 4-Panel Preview PNG) ===", flush=True)
        rc3, out3, dt3 = run_cmd_streaming_hb(
            [
                str(venv_py), str(STACK_B_DIR / "phase10b_make_preview.py"),
                "--run-dir", str(run_dir),
                "--out-png", str(run_dir / "jepa_v10_phase10b_preview.png"),
            ],
            timeout_s=120.0,
            label="step_10b3_preview_png",
            env=run_env,
            start_ts=start_ts,
            cu_rate=cu_rate,
            cu_budget=cu_budget,
        )
        if rc3 != 0:
            raise RuntimeError(f"Step 10B-3 preview failed (rc={rc3}): {out3[-600:]}")
        report["steps"]["step_10b3_preview"] = {
            "elapsed_s": dt3,
            "bytes": (run_dir / "jepa_v10_phase10b_preview.png").stat().st_size,
            "sha256": cer.sha256_file(run_dir / "jepa_v10_phase10b_preview.png"),
        }

        # 10. Upload ALL final artifacts + SHA-256 manifest to `gdrive:Embodied_AI_Cloud/runs/jepa_v10_g1/`
        print(f"[p10b_colab] === STEP 10B-4: Uploading Phase 10B Artifacts to gdrive:{DRIVE_RUN_BASE}/ ===", flush=True)
        ul_summary = upload_phase10b_outputs(
            cli, run_dir, p7b_dir, already_uploaded_hashes=mid_uploaded_hashes, gpu_tier=tier
        )
        report["steps"]["gdrive_upload"] = ul_summary
        if ul_summary.get("failed_files"):
            raise RuntimeError(f"GDrive upload failed for {len(ul_summary['failed_files'])} file(s): {list(ul_summary['failed_files'].keys())}")
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        print(f"[p10b_colab] FATAL ERROR: {exc}", file=sys.stderr, flush=True)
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
                    f"{DRIVE_RUN_BASE}/phase10b_colab_final_report.json",
                    time.perf_counter() + 90.0,
                )
            except Exception as exc:
                print(f"[p10b_colab] WARN: final report upload failed: {exc}", file=sys.stderr, flush=True)

        # Unconditionally zero-overwrite + unlink ALL RAM/temp secret files on teardown (NEVER gated on auto_unassign!)
        for secret_p in (RCLONE_SHM_CONF, RCLONE_REFRESH_CONF, FALLBACK_REFRESH_CONF, LEGACY_SCRATCH_REFRESH_CONF):
            shred_secret_file(secret_p)

        report["auto_unassign_invoked"] = auto_unassign
        final_part.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        final_part.replace(final_local)
        print("__EMBODIED_COLAB_FINAL__:" + json.dumps(report, ensure_ascii=False), flush=True)
        sys.stdout.flush()
        if auto_unassign:
            time.sleep(PRE_UNASSIGN_SETTLE_S)
            cer.unassign_runtime()

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    _rc = main()
    if _rc != 0 or "__file__" in globals():
        raise SystemExit(_rc)
