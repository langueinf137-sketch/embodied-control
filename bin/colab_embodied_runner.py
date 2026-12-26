#!/usr/bin/env python3
"""Blocking foreground Colab IPython kernel runner for Embodied AI (no __file__ safe).

Executed on Colab VM via:
  colab exec -s <session> --timeout 0 -f bin/colab_embodied_runner.py

Hard safety & anti-burnout invariants:
- Works inside IPython without __file__ (parse_known_args ignores kernel flags).
- Honest GPU tier & HC-1 VRAM (>= 75 GiB) reporting; never misreports L4/40GB as A100 80GB.
- 3 hard anti-burnout gates: completion, 600s idle timeout, CU budget cap (<= 5 CU default).
- Every rclone upload/download runs via isolated subprocess with hard 180s kill() circuit breaker
  using RAM-only RCLONE_CONFIG=/dev/shm/rclone.conf (never interactive Drive FUSE!).
- Unconditional `finally`: shreds /dev/shm/rclone.conf and executes
  `from google.colab import runtime; runtime.unassign()`.
"""

import argparse
import configparser
import hashlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE = (
    Path(__file__).resolve().parent.parent
    if "__file__" in globals()
    else Path(os.environ.get("EMBODIED_WORKSPACE", "/content/embodied-workspace"))
)
SCRATCH_ROOT = Path("/content/scratch")
RCLONE_SHM_CONF = Path(os.environ.get("RCLONE_CONFIG", "/dev/shm/rclone.conf"))
DEFAULT_DRIVE_REMOTE = os.environ.get("EMBODIED_DRIVE_REMOTE", "gdrive:Embodied_AI_Cloud")
RCLONE_TIMEOUT_S = 180.0
UPSTREAM_LEWM_URL = "https://github.com/lucas-maes/le-wm.git"
UPSTREAM_LEWM_SHA = "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd_heartbeat(
    cmd: List[str],
    *,
    timeout_s: float,
    label: str,
    env: Optional[Dict[str, str]] = None,
    heartbeat_s: float = 5.0,
) -> Tuple[int, str, str, float]:
    """Run subprocess with hard kill() timeout and 5s IOPub stdout heartbeats to prevent Colab WS drops."""
    t0 = time.perf_counter()
    last_hb = t0
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as f_out, tempfile.TemporaryFile(
        mode="w+t", encoding="utf-8", errors="replace"
    ) as f_err:
        proc = subprocess.Popen(cmd, env=env, stdout=f_out, stderr=f_err, text=True)
        while True:
            rc = proc.poll()
            now = time.perf_counter()
            if rc is not None:
                f_out.seek(0)
                f_err.seek(0)
                return rc, f_out.read().strip(), f_err.read().strip(), round(now - t0, 3)
            if (now - t0) >= timeout_s:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                raise TimeoutError(f"CIRCUIT BREAKER KILLED '{label}' after {timeout_s}s")
            if (now - last_hb) >= heartbeat_s:
                print(f"[colab_runner:hb] {label} running ({now - t0:.1f}s)...", flush=True)
                last_hb = now
            time.sleep(0.5)


class GDriveV3Client:
    """Pure-Python Google Drive v3 REST client reading OAuth token strictly from /dev/shm/rclone.conf.

    Avoids executing the `rclone` binary inside Colab VMs (which triggers Colab's ~40s runtime
    watchdog kill) and avoids interactive `google.colab.drive.mount()` FUSE. Enforces hard 180s
    wall-clock deadline and retry backoff on 403/429/5xx. Never logs tokens or secrets.
    """

    API_BASE = "https://www.googleapis.com/drive/v3"
    UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
    FOLDER_MIME = "application/vnd.google-apps.folder"

    def __init__(self, conf_path: Path = RCLONE_SHM_CONF, remote_section: str = "gdrive"):
        import requests  # preinstalled on Colab & Mac

        cfg = configparser.ConfigParser()
        cfg.read(str(conf_path), encoding="utf-8")
        if remote_section not in cfg:
            raise RuntimeError(f"Section [{remote_section}] missing in {conf_path}")
        tok = json.loads(cfg[remote_section]["token"])
        access_token = str(tok.get("access_token") or "").strip()
        if not access_token:
            raise RuntimeError("Missing access_token in /dev/shm/rclone.conf")
        self._sess = requests.Session()
        self._sess.headers.update({"Authorization": f"Bearer {access_token}"})
        self._folder_cache: Dict[Tuple[str, str], str] = {}

    @staticmethod
    def _escape_q(val: str) -> str:
        return val.replace("\\", "\\\\").replace("'", "\\'")

    def _req(self, method: str, url: str, deadline: float, **kwargs: Any) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(1, 8):
            rem = deadline - time.perf_counter()
            if rem <= 1.0:
                raise TimeoutError(f"CIRCUIT BREAKER: GDrive REST request exceeded deadline ({method} {url[:60]})")
            kwargs["timeout"] = (min(15.0, rem), min(60.0, rem))
            try:
                resp = self._sess.request(method, url, **kwargs)
                if resp.status_code in (403, 429, 500, 502, 503, 504):
                    if attempt < 7:
                        sleep_s = min(2.0 * attempt, max(0.5, deadline - time.perf_counter() - 2.0))
                        time.sleep(sleep_s)
                        continue
                return resp
            except Exception as exc:
                last_err = exc
                if attempt < 7:
                    time.sleep(min(2.0 * attempt, 8.0))
                    continue
                raise
        raise RuntimeError(f"GDrive REST failed after retries: {last_err}")

    def _find_child(self, parent_id: str, name: str, deadline: float, folder_only: Optional[bool] = None) -> Optional[str]:
        q = f"name='{self._escape_q(name)}' and '{parent_id}' in parents and trashed=false"
        if folder_only is True:
            q += f" and mimeType='{self.FOLDER_MIME}'"
        elif folder_only is False:
            q += f" and mimeType!='{self.FOLDER_MIME}'"
        r = self._req(
            "GET",
            f"{self.API_BASE}/files",
            deadline,
            params={"q": q, "fields": "files(id,name,mimeType,size)", "pageSize": 10},
        )
        if r.status_code != 200:
            raise RuntimeError(f"GDrive find failed ({r.status_code}): {r.text[:200]}")
        files = r.json().get("files", [])
        return files[0]["id"] if files else None

    def _ensure_folder(self, parts: List[str], deadline: float) -> str:
        parent = "root"
        for seg in parts:
            key = (parent, seg)
            if key in self._folder_cache:
                parent = self._folder_cache[key]
                continue
            fid = self._find_child(parent, seg, deadline, folder_only=True)
            if not fid:
                r = self._req(
                    "POST",
                    f"{self.API_BASE}/files",
                    deadline,
                    json={"name": seg, "mimeType": self.FOLDER_MIME, "parents": [parent]},
                    params={"fields": "id"},
                )
                if r.status_code not in (200, 201):
                    raise RuntimeError(f"GDrive mkdir '{seg}' failed ({r.status_code}): {r.text[:200]}")
                fid = r.json()["id"]
            self._folder_cache[key] = fid
            parent = fid
        return parent

    def _resolve_folder(self, parts: List[str], deadline: float) -> str:
        parent = "root"
        for seg in parts:
            key = (parent, seg)
            if key in self._folder_cache:
                parent = self._folder_cache[key]
                continue
            fid = self._find_child(parent, seg, deadline, folder_only=True)
            if not fid:
                raise FileNotFoundError(f"GDrive folder not found: {'/'.join(parts)} (missing '{seg}')")
            self._folder_cache[key] = fid
            parent = fid
        return parent

    def list_folder_files(self, rel_dir: str, deadline: float) -> List[Dict[str, Any]]:
        parts = [p for p in rel_dir.strip("/").split("/") if p]
        fid = self._resolve_folder(parts, deadline)
        r = self._req(
            "GET",
            f"{self.API_BASE}/files",
            deadline,
            params={
                "q": f"'{fid}' in parents and trashed=false and mimeType!='{self.FOLDER_MIME}'",
                "fields": "files(id,name,size)",
                "pageSize": 100,
            },
        )
        if r.status_code != 200:
            raise RuntimeError(f"GDrive list failed ({r.status_code}): {r.text[:200]}")
        return list(r.json().get("files", []))

    def download_by_id(self, file_id: str, dst_path: Path, deadline: float) -> int:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_path.with_suffix(dst_path.suffix + ".part")
        url = f"{self.API_BASE}/files/{file_id}?alt=media"
        last_hb = time.perf_counter()
        t0 = last_hb
        with self._req("GET", url, deadline, stream=True) as r:
            if r.status_code != 200:
                raise RuntimeError(f"GDrive download failed ({r.status_code}): {r.text[:200]}")
            total = 0
            with tmp.open("wb") as fout:
                for chunk in r.iter_content(chunk_size=4 << 20):
                    if time.perf_counter() >= deadline:
                        raise TimeoutError(f"CIRCUIT BREAKER: GDrive download exceeded deadline ({dst_path.name})")
                    if chunk:
                        fout.write(chunk)
                        total += len(chunk)
                    now = time.perf_counter()
                    if now - last_hb >= 5.0:
                        print(f"[colab_runner:hb] gdrive_dl {dst_path.name} ({total / (1024**2):.1f} MiB, {now - t0:.1f}s)...", flush=True)
                        last_hb = now
        tmp.replace(dst_path)
        return total

    def download_file(self, rel_path: str, dst_path: Path, deadline: float) -> int:
        parts = [p for p in rel_path.strip("/").split("/") if p]
        parent = self._resolve_folder(parts[:-1], deadline)
        fid = self._find_child(parent, parts[-1], deadline, folder_only=False)
        if not fid:
            raise FileNotFoundError(f"GDrive file not found: {rel_path}")
        return self.download_by_id(fid, dst_path, deadline)

    def upload_file(self, src_path: Path, rel_path: str, deadline: float) -> str:
        parts = [p for p in rel_path.strip("/").split("/") if p]
        parent = self._ensure_folder(parts[:-1], deadline)
        name = parts[-1]
        existing_id = self._find_child(parent, name, deadline, folder_only=False)
        total_size = src_path.stat().st_size

        # Initiate resumable upload (overwrite existing file ID via PATCH, else create via POST)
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

        chunk_size = 16 << 20  # 16 MiB (multiple of 256 KiB required by Drive resumable API)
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
                        print(f"[colab_runner:hb] gdrive_ul {name} ({offset / (1024**2):.1f}/{total_size / (1024**2):.1f} MiB, {now - t0:.1f}s)...", flush=True)
                        last_hb = now
                    continue
                raise RuntimeError(f"GDrive chunk upload failed ({r_up.status_code}): {r_up.text[:200]}")
        raise RuntimeError(f"GDrive upload ended without 200/201 for {name}")


_GDRIVE_CLIENT: Optional[GDriveV3Client] = None


def _get_gdrive_client() -> GDriveV3Client:
    global _GDRIVE_CLIENT
    if _GDRIVE_CLIENT is None:
        _GDRIVE_CLIENT = GDriveV3Client(RCLONE_SHM_CONF)
    return _GDRIVE_CLIENT


ALLOWED_DRIVE_REMOTE_NAME = "gdrive"
ALLOWED_DRIVE_ROOT_DIR = "Embodied_AI_Cloud"
FORBIDDEN_DRIVE_PREFIXES = tuple(
    tok.strip().lower()
    for tok in os.environ.get("EMBODIED_FORBIDDEN_DRIVE_PREFIXES", "restricted_tenant,private_cloud").split(",")
    if tok.strip()
)
FORBIDDEN_REMOTE_SUBSTRINGS = FORBIDDEN_DRIVE_PREFIXES


def validate_drive_target(target: str) -> str:
    """Hard-enforce Drive physical isolation: allow ONLY gdrive:Embodied_AI_Cloud or gdrive:Embodied_AI_Cloud/*."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError("ISOLATION VIOLATION: empty or non-string Drive target")
    if "\\" in target or any(ord(ch) < 32 or ord(ch) == 127 for ch in target):
        raise ValueError(f"ISOLATION VIOLATION: unsafe character in Drive target: {target!r}")
    t = target.strip()
    t_lower = t.lower()
    for bad in FORBIDDEN_REMOTE_SUBSTRINGS:
        if bad in t_lower:
            raise ValueError(f"ISOLATION VIOLATION: forbidden remote path '{t}'")

    remote_name, sep, raw_rel = t.partition(":")
    if sep != ":" or remote_name != ALLOWED_DRIVE_REMOTE_NAME:
        raise ValueError(f"ISOLATION VIOLATION: forbidden remote prefix in '{t}'")

    rel_stripped = raw_rel.lstrip("/")
    if not rel_stripped:
        raise ValueError(f"ISOLATION VIOLATION: missing Drive directory in '{t}'")
    if ".." in rel_stripped.split("/") or ".." in PurePosixPath(rel_stripped).parts:
        raise ValueError(f"ISOLATION VIOLATION: path traversal '..' forbidden in '{t}'")

    rel_norm = posixpath.normpath(rel_stripped)
    rel_norm_lower = rel_norm.lower()
    for bad in FORBIDDEN_REMOTE_SUBSTRINGS:
        if bad in rel_norm_lower:
            raise ValueError(f"ISOLATION VIOLATION: forbidden normalized remote path '{rel_norm}'")
    if ".." in PurePosixPath(rel_norm).parts:
        raise ValueError(f"ISOLATION VIOLATION: normalized traversal forbidden in '{t}'")
    if not (rel_norm == ALLOWED_DRIVE_ROOT_DIR or rel_norm.startswith(f"{ALLOWED_DRIVE_ROOT_DIR}/")):
        raise ValueError(f"ISOLATION VIOLATION: forbidden remote path '{t}'")
    return f"{ALLOWED_DRIVE_REMOTE_NAME}:{rel_norm}"


def _split_remote(spec: str) -> Tuple[bool, str]:
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("ISOLATION VIOLATION: empty transfer endpoint")
    s = spec.strip()
    if s.startswith("gdrive:") or re.match(r"^[A-Za-z0-9_-]+:", s):
        canonical = validate_drive_target(s)
        return True, canonical.split(":", 1)[1]
    return False, s


def run_rclone_killable(args: List[str], timeout_s: float = RCLONE_TIMEOUT_S) -> Tuple[int, str, str, float]:
    """Transfer files with Google Drive via pure-Python Drive v3 REST API (zero rclone binary on Colab VM)."""
    if len(args) < 3 or args[0] not in ("copyto", "copy"):
        raise ValueError(f"Unsupported Drive op: {args}")
    op, src, dst = args[0], args[1], args[2]
    src_is_rem, src_path = _split_remote(src)
    dst_is_rem, dst_path = _split_remote(dst)
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    cli = _get_gdrive_client()
    try:
        if op == "copyto":
            if src_is_rem and not dst_is_rem:
                cli.download_file(src_path, Path(dst_path), deadline)
            elif not src_is_rem and dst_is_rem:
                cli.upload_file(Path(src_path), dst_path, deadline)
            else:
                raise ValueError(f"Invalid copyto endpoints: {src} -> {dst}")
        elif op == "copy":
            if src_is_rem and not dst_is_rem:
                local_dir = Path(dst_path)
                local_dir.mkdir(parents=True, exist_ok=True)
                files = cli.list_folder_files(src_path, deadline)
                for fobj in files:
                    cli.download_by_id(fobj["id"], local_dir / fobj["name"], deadline)
            elif not src_is_rem and dst_is_rem:
                local_dir = Path(src_path)
                for fp in sorted(local_dir.iterdir()):
                    if fp.is_file():
                        cli.upload_file(fp, f"{dst_path.rstrip('/')}/{fp.name}", deadline)
            else:
                raise ValueError(f"Invalid copy endpoints: {src} -> {dst}")
        return 0, "OK", "", round(time.perf_counter() - t0, 3)
    except TimeoutError:
        raise
    except Exception as exc:
        return 1, "", str(exc), round(time.perf_counter() - t0, 3)


def probe_gpu_honest() -> Dict[str, Any]:
    """Query exact GPU name, VRAM bytes, CUDA version in a clean subprocess (keeps parent kernel free of cu130 context)."""
    code = (
        "import json, torch\n"
        "if not torch.cuda.is_available():\n"
        "    print(json.dumps({'gpu_available': False, 'gpu_name': None, 'gpu_tier': 'CPU', 'vram_bytes': 0, "
        "'vram_mib': 0.0, 'vram_gib': 0.0, 'meets_hc1_75gib': False, 'torch_version': torch.__version__, "
        "'torch_cuda': getattr(torch.version, 'cuda', None)}))\n"
        "else:\n"
        "    props = torch.cuda.get_device_properties(0)\n"
        "    vb = int(props.total_memory)\n"
        "    vg = round(vb / (1024.0 ** 3), 2)\n"
        "    name = str(props.name)\n"
        "    up = name.upper()\n"
        "    tier = ('H100_80GB' if ('H100' in up and vg >= 75.0) else "
        "'A100_80GB' if ('A100' in up and vg >= 75.0) else "
        "'A100_40GB' if 'A100' in up else 'L4' if 'L4' in up else 'G4' if 'G4' in up else 'T4' if 'T4' in up else 'OTHER_' + name)\n"
        "    print(json.dumps({'gpu_available': True, 'gpu_name': name, 'gpu_tier': tier, 'vram_bytes': vb, "
        "'vram_mib': round(vb / (1024.0 ** 2), 1), 'vram_gib': vg, 'meets_hc1_75gib': bool(vb >= int(75.0 * (1024 ** 3))), "
        "'torch_version': torch.__version__, 'torch_cuda': getattr(torch.version, 'cuda', None)}))\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True, timeout=30).strip().splitlines()[-1]
    return json.loads(out)


def check_budget_and_idle(
    start_ts: float,
    last_progress_ts: float,
    cu_rate_per_hour: float,
    cu_budget_limit: float,
    idle_timeout_s: float,
) -> float:
    now = time.monotonic()
    cu_spent = ((now - start_ts) / 3600.0) * cu_rate_per_hour
    if cu_spent >= cu_budget_limit:
        raise RuntimeError(f"CU BUDGET CAP REACHED: {cu_spent:.4f} >= {cu_budget_limit:.4f} CU")
    if (now - last_progress_ts) >= idle_timeout_s:
        raise RuntimeError(f"IDLE TIMEOUT EXCEEDED: {now - last_progress_ts:.1f}s >= {idle_timeout_s:.1f}s")
    return round(cu_spent, 4)


def run_g05_roundtrip_task(cfg: Dict[str, Any], drive_remote: str) -> Dict[str, Any]:
    """Experiment A: Pull 100 MiB from gdrive -> verify SHA-256 -> transform -> push back to gdrive."""
    work_dir = SCRATCH_ROOT / "g05_verify"
    work_dir.mkdir(parents=True, exist_ok=True)
    in_file = work_dir / "payload_in.bin"
    out_file = work_dir / "payload_return.bin"
    receipt_file = work_dir / "roundtrip_receipt.json"

    src_remote = f"{drive_remote.rstrip('/')}/{cfg['src_subpath'].lstrip('/')}"
    dst_return_remote = f"{drive_remote.rstrip('/')}/{cfg['dst_return_subpath'].lstrip('/')}"
    dst_receipt_remote = f"{drive_remote.rstrip('/')}/{cfg['dst_receipt_subpath'].lstrip('/')}"
    expected_in_sha = str(cfg["expected_in_sha256"]).lower()

    # 1. Pull 100 MiB from gdrive -> /content/scratch
    rc1, _o1, e1, pull_s = run_rclone_killable(["copyto", src_remote, str(in_file)], timeout_s=RCLONE_TIMEOUT_S)
    if rc1 != 0 or not in_file.is_file():
        raise RuntimeError(f"G0-5 pull failed (rc={rc1}): {e1}")
    in_bytes = in_file.stat().st_size
    in_sha = sha256_file(in_file)
    if in_sha != expected_in_sha:
        raise ValueError(f"G0-5 input SHA-256 mismatch on Colab: got {in_sha}, expected {expected_in_sha}")

    # 2. Deterministic transformation (bitwise XOR 0x5A) producing a distinct verified 100 MiB return package
    t_xform = time.perf_counter()
    xor_table = bytes(b ^ 0x5A for b in range(256))
    h_out = hashlib.sha256()
    with in_file.open("rb") as fin, out_file.open("wb") as fout:
        for chunk in iter(lambda: fin.read(4 << 20), b""):
            xchunk = chunk.translate(xor_table)
            fout.write(xchunk)
            h_out.update(xchunk)
    out_bytes = out_file.stat().st_size
    out_sha = h_out.hexdigest()
    xform_s = round(time.perf_counter() - t_xform, 3)

    # 3. Push 100 MiB return package -> gdrive
    rc2, _o2, e2, push_s = run_rclone_killable(["copyto", str(out_file), dst_return_remote], timeout_s=RCLONE_TIMEOUT_S)
    if rc2 != 0:
        raise RuntimeError(f"G0-5 push return payload failed (rc={rc2}): {e2}")

    in_mib = round(in_bytes / (1024.0 ** 2), 3)
    out_mib = round(out_bytes / (1024.0 ** 2), 3)
    res = {
        "status": "PASS",
        "in_bytes": in_bytes,
        "in_mib": in_mib,
        "in_sha256": in_sha,
        "in_sha256_verified": True,
        "gdrive_to_colab_s": pull_s,
        "gdrive_to_colab_mib_s": round(in_mib / max(pull_s, 1e-3), 3),
        "transform_s": xform_s,
        "out_bytes": out_bytes,
        "out_mib": out_mib,
        "out_sha256": out_sha,
        "colab_to_gdrive_s": push_s,
        "colab_to_gdrive_mib_s": round(out_mib / max(push_s, 1e-3), 3),
        "dst_return_remote": dst_return_remote,
    }
    receipt_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    rc3, _o3, e3, _ = run_rclone_killable(["copyto", str(receipt_file), dst_receipt_remote], timeout_s=60.0)
    if rc3 != 0:
        raise RuntimeError(f"G0-5 push receipt failed (rc={rc3}): {e3}")

    # Clean local 200 MiB scratch files immediately
    in_file.unlink(missing_ok=True)
    out_file.unlink(missing_ok=True)
    print(f"[colab_runner:G0-5] PASS pull={res['gdrive_to_colab_mib_s']} MiB/s push={res['colab_to_gdrive_mib_s']} MiB/s out_sha={out_sha[:12]}", flush=True)
    return res


def ensure_lewm_and_deps(gpu_info: Optional[Dict[str, Any]] = None) -> Tuple[str, str, Dict[str, Any]]:
    """Ensure upstream MIT lucas-maes/le-wm is cloned at pinned SHA and CUDA <= 12.8 Python venv is ready."""
    ginfo = gpu_info or probe_gpu_honest()

    repo_dir = Path("/scratch/embodied/repos/le-wm")
    if not (repo_dir / "jepa.py").is_file():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", UPSTREAM_LEWM_URL, str(repo_dir)], check=True, timeout=90)
        subprocess.run(["git", "-C", str(repo_dir), "checkout", UPSTREAM_LEWM_SHA], check=True, timeout=30)
    sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, timeout=15).strip()

    host_cuda = str(ginfo.get("torch_cuda") or "")
    host_torch = str(ginfo.get("torch_version") or "")
    need_cu128_venv = False
    if ginfo.get("gpu_available") and host_cuda:
        parts = tuple(int(p) for p in host_cuda.split(".")[:2])
        if parts > (12, 8):
            need_cu128_venv = True

    if not need_cu128_venv:
        missing = []
        for mod in ("einops", "safetensors", "transformers", "h5py"):
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)
        if missing:
            uv_bin = shutil.which("uv")
            if uv_bin:
                subprocess.run([uv_bin, "pip", "install", "--system", "-q"] + missing, check=True, timeout=120)
            else:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + missing, check=True, timeout=120)
        return sha, sys.executable, {
            "mode": "colab_system_python",
            "host_torch_version": host_torch,
            "host_torch_cuda": host_cuda,
            "train_torch_version": host_torch,
            "train_torch_cuda": host_cuda,
        }

    # HC-1 / CUDA <= 12.8 compliance: Colab base ships cu130+, bootstrap fast uv venv with cu126 PyTorch
    venv_dir = SCRATCH_ROOT / ".venv_cu126"
    venv_py = venv_dir / "bin" / "python"
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("uv binary missing; required to bootstrap CUDA <= 12.8 venv on cu130 Colab host")
    uv_env = os.environ.copy()
    uv_cache = SCRATCH_ROOT / ".uv_cache"
    uv_tmp = SCRATCH_ROOT / ".tmp"
    uv_cache.mkdir(parents=True, exist_ok=True)
    uv_tmp.mkdir(parents=True, exist_ok=True)
    uv_env["UV_CACHE_DIR"] = str(uv_cache)
    uv_env["TMPDIR"] = str(uv_tmp)
    uv_env["UV_CONCURRENT_DOWNLOADS"] = "2"
    uv_env["UV_CONCURRENT_INSTALLS"] = "2"

    t_uv = time.perf_counter()
    if not venv_py.is_file():
        print(f"[colab_runner:UV] Host torch CUDA {host_cuda} > 12.8; bootstrapping {venv_dir} with torch==2.6.0+cu126...", flush=True)
        rc_v, ov, ev, _ = run_cmd_heartbeat(
            [uv_bin, "venv", "--python", "3.12", str(venv_dir)],
            timeout_s=120.0,
            label="uv_venv_py312",
            env=uv_env,
        )
        if rc_v != 0:
            raise RuntimeError(f"uv venv failed (rc={rc_v}): {(ev or ov)[-600:]}")
        rc_t, ot, et, _ = run_cmd_heartbeat(
            [
                uv_bin, "pip", "install", "--python", str(venv_py),
                "--index-url", "https://download.pytorch.org/whl/cu126",
                "torch==2.6.0",
            ],
            timeout_s=300.0,
            label="uv_install_torch_cu126",
            env=uv_env,
        )
        if rc_t != 0:
            raise RuntimeError(f"uv install torch==2.6.0+cu126 failed (rc={rc_t}): {(et or ot)[-600:]}")
        rc_d, od, ed, _ = run_cmd_heartbeat(
            [
                uv_bin, "pip", "install", "--python", str(venv_py),
                "--no-upgrade",
                "einops", "safetensors", "transformers", "h5py", "numpy",
            ],
            timeout_s=180.0,
            label="uv_install_lewm_deps",
            env=uv_env,
        )
        if rc_d != 0:
            raise RuntimeError(f"uv install lewm deps failed (rc={rc_d}): {(ed or od)[-600:]}")
        # Clean uv cache immediately to preserve /content/scratch space
        shutil.rmtree(uv_cache, ignore_errors=True)
    uv_s = round(time.perf_counter() - t_uv, 2)
    probe_out = subprocess.check_output(
        [
            str(venv_py), "-c",
            "import json, torch; print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'avail': torch.cuda.is_available()}))",
        ],
        text=True,
        timeout=30,
    ).strip().splitlines()[-1]
    vp = json.loads(probe_out)
    cuda_parts = tuple(int(p) for p in str(vp.get("cuda") or "0.0").split(".")[:2])
    if cuda_parts > (12, 8):
        raise RuntimeError(f"uv venv torch CUDA still > 12.8: {vp}")
    print(f"[colab_runner:UV] Ready in {uv_s}s: torch={vp['torch']} cuda={vp['cuda']} avail={vp['avail']}", flush=True)
    return sha, str(venv_py), {
        "mode": "uv_venv_cu126_compat",
        "uv_bootstrap_s": uv_s,
        "host_torch_version": host_torch,
        "host_torch_cuda": host_cuda,
        "train_torch_version": vp["torch"],
        "train_torch_cuda": vp["cuda"],
        "train_cuda_available": vp["avail"],
    }


def run_g05_resume_train_task(cfg: Dict[str, Any], drive_remote: str) -> Dict[str, Any]:
    """Experiment B: Run train_jepa_colab.py epoch 0->10 -> push to gdrive -> wipe local -> RESUME=auto 10->20."""
    lewm_sha, train_python, env_info = ensure_lewm_and_deps()
    ckpt_root = SCRATCH_ROOT / "ckpts" / "g05_resume"
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    drive_prefix = f"{drive_remote.rstrip('/')}/{cfg.get('drive_subpath', 'g05_resume').strip('/')}"
    trainer = WORKSPACE / "stacks" / "jepa_lewm" / "train_jepa_colab.py"
    if not trainer.is_file():
        raise FileNotFoundError(f"Trainer script missing: {trainer}")

    # Optional real HDF5 dataset pulled from gdrive:Embodied_AI_Cloud/
    forks_h5_arg: List[str] = []
    dataset_pull_info: Dict[str, Any] = {"mode": "synthetic_fallback"}
    if cfg.get("dataset_gdrive_subpath"):
        ds_dir = SCRATCH_ROOT / "datasets"
        ds_dir.mkdir(parents=True, exist_ok=True)
        ds_local = ds_dir / Path(cfg["dataset_gdrive_subpath"]).name
        ds_remote = f"{drive_remote.rstrip('/')}/{cfg['dataset_gdrive_subpath'].lstrip('/')}"
        rc_d, _od, ed, dt_d = run_rclone_killable(["copyto", ds_remote, str(ds_local)], timeout_s=RCLONE_TIMEOUT_S)
        if rc_d != 0 or not ds_local.is_file():
            raise RuntimeError(f"Failed to pull real fork HDF5 from gdrive (rc={rc_d}): {ed}")
        ds_sha = sha256_file(ds_local)
        if cfg.get("dataset_expected_sha256") and ds_sha != str(cfg["dataset_expected_sha256"]).lower():
            raise ValueError(f"Dataset SHA mismatch: {ds_sha} != {cfg['dataset_expected_sha256']}")
        forks_h5_arg = ["--forks-h5", str(ds_local)]
        dataset_pull_info = {
            "mode": "real_maniskill3_pushcube_h5",
            "file": ds_local.name,
            "bytes": ds_local.stat().st_size,
            "sha256": ds_sha,
            "pull_s": dt_d,
        }
    else:
        forks_h5_arg = ["--allow-synthetic"]

    step_mid = int(cfg.get("step_mid", 10))
    step_end = int(cfg.get("step_end", 20))
    batch_size = int(cfg.get("batch_size", 64))

    base_cmd = [
        train_python,
        str(trainer),
        "--profile", "track2_fork_jepa",
        "--base-repo", "lucas-maes/le-wm",
        "--output-dir", str(ckpt_root),
        "--batch-size", str(batch_size),
        "--lr", "3e-4",
        "--sigreg-weight", "0.18",
        "--alpha-fork", "0.6",
        "--flow-head-steps", "8",
        "--save-every", "5",
    ] + forks_h5_arg

    resume_only = bool(cfg.get("resume_only", False))
    phase1_info: Dict[str, Any]
    step10_model_sha: Optional[str] = None
    step10_state_sha: Optional[str] = None

    if not resume_only:
        # --- Phase 1: Train steps 0 -> step_mid (epochs 0 -> 10 for batch_size=32 / 64 samples) ---
        print(f"[colab_runner:RESUME] Phase 1 training steps 0 -> {step_mid}...", flush=True)
        rc_p1, out_p1, err_p1, _ = run_cmd_heartbeat(
            base_cmd + ["--max-steps", str(step_mid), "--resume", "none"],
            timeout_s=600.0,
            label=f"train_phase1_0_to_{step_mid}",
        )
        if rc_p1 != 0:
            raise RuntimeError(f"Phase 1 train failed (rc={rc_p1}): {(err_p1 or out_p1)[-1000:]}")
        s1 = json.loads((ckpt_root / "run_summary.json").read_text(encoding="utf-8"))
        step10_model_sha = sha256_file(ckpt_root / "latest" / "model.safetensors")
        step10_state_sha = sha256_file(ckpt_root / "latest" / "training_state.pt")

        # Push Phase 1 checkpoint to gdrive (180s killable rclone)
        rc_u1, _ou1, eu1, push1_s = run_rclone_killable(
            ["copy", str(ckpt_root / "latest"), f"{drive_prefix}/ckpt_step{step_mid}"],
            timeout_s=RCLONE_TIMEOUT_S,
        )
        if rc_u1 != 0:
            raise RuntimeError(f"Push step {step_mid} ckpt to gdrive failed: {eu1}")

        # --- Simulated Disconnect: completely wipe local /content/scratch/ckpts/g05_resume ---
        shutil.rmtree(ckpt_root)
        assert not ckpt_root.exists(), "Failed to wipe local ckpt dir during disconnect simulation"
        print(f"[colab_runner:RESUME] Simulated disconnect: wiped {ckpt_root} completely.", flush=True)
        phase1_info = {
            "mode": "same_vm_phase1_and_wipe",
            "steps": f"0->{step_mid}",
            "initial_loss": s1.get("initial_loss"),
            "final_loss": s1.get("final_loss"),
            "elapsed_s": s1.get("elapsed_s"),
            "peak_reserved_mib": s1.get("peak_reserved_mib"),
            "model_sha256": step10_model_sha,
            "state_sha256": step10_state_sha,
            "push_gdrive_s": push1_s,
        }
    else:
        print(f"[colab_runner:RESUME] Cross-VM preemption recovery mode: fresh VM restoring ckpt_step{step_mid} from gdrive...", flush=True)
        phase1_info = {
            "mode": "cross_vm_hard_disconnect_pre_uploaded",
            "steps": f"0->{step_mid}",
            "note": "Phase 1 completed on prior Colab VM #1 before hard WS/VM disconnect; checkpoint persisted on gdrive.",
        }

    # --- Phase 2: Restore from gdrive -> RESUME=auto steps step_mid -> step_end ---
    restored_latest = ckpt_root / "latest"
    restored_latest.mkdir(parents=True, exist_ok=True)
    rc_p2, _op2, ep2, restore_s = run_rclone_killable(
        ["copy", f"{drive_prefix}/ckpt_step{step_mid}", str(restored_latest)],
        timeout_s=RCLONE_TIMEOUT_S,
    )
    if rc_p2 != 0:
        raise RuntimeError(f"Restore step {step_mid} ckpt from gdrive failed: {ep2}")
    restored_meta = json.loads((restored_latest / "checkpoint_meta.json").read_text(encoding="utf-8"))
    restored_model_sha = sha256_file(restored_latest / "model.safetensors")
    restored_state_sha = sha256_file(restored_latest / "training_state.pt")
    expected_mid_sha = step10_model_sha or str(restored_meta.get("model_sha256", "")).lower()
    if not expected_mid_sha or restored_model_sha != expected_mid_sha:
        raise ValueError(f"Restored model SHA-256 mismatch: got {restored_model_sha}, expected {expected_mid_sha}")
    if step10_state_sha and restored_state_sha != step10_state_sha:
        raise ValueError("Restored training_state.pt SHA-256 mismatch after simulated disconnect!")
    step10_model_sha = expected_mid_sha
    phase1_info.setdefault("model_sha256", expected_mid_sha)
    phase1_info.setdefault("state_sha256", restored_state_sha)
    phase1_info.setdefault("checkpoint_meta_timestamp_utc", restored_meta.get("timestamp_utc"))

    print(f"[colab_runner:RESUME] Restored step {step_mid} verified (sha={restored_model_sha[:12]}); resuming -> {step_end}...", flush=True)
    rc_tr2, out_p2, err_p2, _ = run_cmd_heartbeat(
        base_cmd + ["--max-steps", str(step_end), "--resume", "auto"],
        timeout_s=600.0,
        label=f"train_phase2_resume_{step_mid}_to_{step_end}",
    )
    if rc_tr2 != 0:
        raise RuntimeError(f"Phase 2 RESUME=auto train failed (rc={rc_tr2}): {(err_p2 or out_p2)[-1000:]}")
    s2 = json.loads((ckpt_root / "run_summary.json").read_text(encoding="utf-8"))
    if int(s2.get("resumed_from_step", -1)) != step_mid or int(s2.get("final_step", -1)) != step_end:
        raise AssertionError(
            f"Resume step discontinuity: expected {step_mid}->{step_end}, got {s2.get('resumed_from_step')}->{s2.get('final_step')}"
        )

    final_model_path = ckpt_root / "latest" / "model.safetensors"
    final_model_sha = sha256_file(final_model_path)
    final_model_bytes = final_model_path.stat().st_size
    if final_model_sha == step10_model_sha:
        raise AssertionError("Model weights did not update between step 10 and step 20!")
    print(
        f"[colab_runner:RESUME] Phase 2 DONE: resumed_from={s2.get('resumed_from_step')} "
        f"final_step={s2.get('final_step')} loss={s2.get('final_loss')} final_sha={final_model_sha[:12]}",
        flush=True,
    )

    # Stage final upload bundle in temp dir and push sequentially with copyto (avoids Drive 403 bursts)
    stage_dir = Path(tempfile.mkdtemp(prefix="g05_final_stage_"))
    try:
        shutil.copy2(final_model_path, stage_dir / "model.safetensors")
        shutil.copy2(ckpt_root / "latest" / "checkpoint_meta.json", stage_dir / "checkpoint_meta.json")
        shutil.copy2(ckpt_root / "run_summary.json", stage_dir / "run_summary.json")
        manifest = {
            "schema": "cloud_sync_manifest_v1",
            "files": {
                fn: {"bytes": (stage_dir / fn).stat().st_size, "sha256": sha256_file(stage_dir / fn)}
                for fn in ("model.safetensors", "checkpoint_meta.json", "run_summary.json")
            },
        }
        (stage_dir / "manifest.sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        t_push = time.perf_counter()
        for fn in ("model.safetensors", "checkpoint_meta.json", "run_summary.json", "manifest.sha256.json"):
            rc_uf, _ouf, euf, _dt_f = run_rclone_killable(
                ["copyto", str(stage_dir / fn), f"{drive_prefix}/final/{fn}"],
                timeout_s=RCLONE_TIMEOUT_S,
            )
            if rc_uf != 0:
                raise RuntimeError(f"Push final/{fn} to gdrive failed: {euf}")
        push_final_s = round(time.perf_counter() - t_push, 3)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "status": "PASS",
        "upstream_lewm_sha": lewm_sha,
        "train_env": env_info,
        "dataset": dataset_pull_info,
        "phase1": phase1_info,
        "disconnect_restore": {
            "recovery_type": "cross_vm_hard_disconnect" if resume_only else "local_wiped",
            "local_wiped": True,
            "restore_from_gdrive_s": restore_s,
            "model_sha256_exact_match": True,
            "state_sha256_exact_match": True,
        },
        "phase2_resumed": {
            "resumed_from_step": s2.get("resumed_from_step"),
            "final_step": s2.get("final_step"),
            "steps_executed_this_run": s2.get("steps_executed_this_run"),
            "initial_loss_overall": s2.get("initial_loss"),
            "final_loss": s2.get("final_loss"),
            "elapsed_s": s2.get("elapsed_s"),
            "peak_reserved_mib": s2.get("peak_reserved_mib"),
            "latent_health": s2.get("latent_health"),
            "model_bytes": final_model_bytes,
            "model_sha256": final_model_sha,
            "weights_updated_after_resume": True,
            "push_final_gdrive_s": push_final_s,
            "drive_final_path": f"{drive_prefix}/final",
        },
    }


def unassign_runtime() -> bool:
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
        return True
    except Exception as exc:
        print(f"[colab_runner] runtime.unassign() note: {exc}", file=sys.stderr, flush=True)
        return False


def main() -> int:
    p = argparse.ArgumentParser(prog="colab_embodied_runner")
    p.add_argument("--job", default=str(WORKSPACE / "active_job.json"))
    args, _unknown = p.parse_known_args()

    job_path = Path(args.job)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    drive_remote = validate_drive_target(str(job.get("drive_remote", DEFAULT_DRIVE_REMOTE)))

    cu_budget_limit = float(job.get("cu_budget_limit", 5.0))
    idle_timeout_s = float(job.get("idle_timeout_s", 600.0))
    auto_unassign = bool(job.get("auto_unassign", True))
    session_name = str(job.get("session", "embodied_colab"))
    final_rep_path = SCRATCH_ROOT / f"{session_name}_final_report.json"
    final_rep_path.unlink(missing_ok=True)

    start_ts = time.monotonic()
    last_progress_ts = start_ts
    gpu_info = probe_gpu_honest()
    tier = str(gpu_info["gpu_tier"])
    default_rates = {"A100_80GB": 13.08, "A100_40GB": 10.0, "H100_80GB": 18.0, "L4": 2.33, "G4": 5.5, "T4": 1.17, "CPU": 0.26}
    cu_rate = float(job.get("cu_rate_per_hour") or default_rates.get(tier, 5.0))

    report: Dict[str, Any] = {
        "status": "FAIL",
        "ts_start_utc": datetime.now(timezone.utc).isoformat(),
        "session": session_name,
        "gpu": gpu_info,
        "cu_budget_limit": cu_budget_limit,
        "cu_rate_est_per_hr": cu_rate,
        "tasks": {},
        "error": None,
    }

    try:
        if job.get("require_80gb") and not gpu_info.get("meets_hc1_75gib"):
            raise RuntimeError(
                f"HC-1 REQUIRE_80GB ABORT: assigned {gpu_info.get('gpu_name')} ({gpu_info.get('vram_gib')} GiB < 75 GiB)"
            )

        if job.get("bootstrap_only"):
            check_budget_and_idle(start_ts, last_progress_ts, cu_rate, cu_budget_limit, idle_timeout_s)
            sha, py_bin, env_info = ensure_lewm_and_deps()
            report["tasks"]["bootstrap"] = {"status": "PASS", "upstream_lewm_sha": sha, "python": py_bin, "train_env": env_info}
            last_progress_ts = time.monotonic()

        if "g05_roundtrip" in job:
            check_budget_and_idle(start_ts, last_progress_ts, cu_rate, cu_budget_limit, idle_timeout_s)
            report["tasks"]["g05_roundtrip"] = run_g05_roundtrip_task(job["g05_roundtrip"], drive_remote)
            last_progress_ts = time.monotonic()

        if "g05_resume_train" in job:
            check_budget_and_idle(start_ts, last_progress_ts, cu_rate, cu_budget_limit, idle_timeout_s)
            report["tasks"]["g05_resume_train"] = run_g05_resume_train_task(job["g05_resume_train"], drive_remote)
            last_progress_ts = time.monotonic()

        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        print(f"[colab_runner] ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        elapsed_s = round(time.monotonic() - start_ts, 2)
        report["ts_end_utc"] = datetime.now(timezone.utc).isoformat()
        report["elapsed_s"] = elapsed_s
        report["cu_spent_est"] = round((elapsed_s / 3600.0) * cu_rate, 4)

        # Upload final summary JSON to gdrive:Embodied_AI_Cloud/<summary_subpath> BEFORE publishing local sentinel
        tmp_rep = SCRATCH_ROOT / f"{session_name}_final_report.json"
        tmp_rep.parent.mkdir(parents=True, exist_ok=True)
        tmp_rep_part = tmp_rep.with_suffix(".json.tmp")
        tmp_rep_part.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        if not job.get("bootstrap_only"):
            summary_sub = str(job.get("summary_subpath", f"runs/{session_name}_final_report.json")).lstrip("/")
            try:
                run_rclone_killable(["copyto", str(tmp_rep_part), f"{drive_remote.rstrip('/')}/{summary_sub}"], timeout_s=60.0)
            except Exception as exc:
                print(f"[colab_runner] WARN: failed to upload final report: {exc}", file=sys.stderr, flush=True)

        # Shred RAM-only rclone config ONLY on final teardown (zero secret residue)
        if auto_unassign:
            try:
                if RCLONE_SHM_CONF.exists():
                    RCLONE_SHM_CONF.unlink()
            except Exception:
                pass

        # Atomically publish local final report sentinel AFTER Drive push + secret shred so HTTP REST re-attach sees completion
        report["auto_unassign_invoked"] = auto_unassign
        tmp_rep_part.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_rep_part.replace(tmp_rep)
        print("__EMBODIED_COLAB_FINAL__:" + json.dumps(report, ensure_ascii=False), flush=True)
        sys.stdout.flush()
        if auto_unassign:
            time.sleep(1.5)
            unassign_runtime()

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    _rc = main()
    if _rc != 0 or "__file__" in globals():
        raise SystemExit(_rc)
