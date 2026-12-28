"""Mode A headless Cloud Run Job runner for Google Colab Ultra 20x.

Executes whitelisted embodied-control templates using `colab --auth adc` with:
- Pre-flight frozen safety_fsm.py SHA-256 verification on exact PR_HEAD_SHA
- Short-lived Drive access-token injection into Colab `/dev/shm` (`0600`, zero-byte shred in `finally:`)
- Template-bounded timeout ceiling (lifting legacy 1800s cap for Wave 2 runs)
- Real-time Firestore status, log tail, and Colab CU balance reporting
- Private Google Drive artifact upload + SHA-256 manifest generation
- Unconditional GPU concurrency lock release in `finally:`
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from .config import (
    ALLOWED_TEMPLATES,
    FROZEN_SAFETY_FSM_PATH,
    FROZEN_SAFETY_FSM_SHA256,
    DriveOAuthConfig,
)
from .store import BaseStateStore, create_state_store

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_V3 = "https://www.googleapis.com/upload/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
SCRIPT_PATH_RE = re.compile(r"^(?:stacks|scripts)/[A-Za-z0-9_./-]+\.py$")
SHM_RCLONE_CONF_PATH = "/dev/shm/.embodied_rclone.conf"
SHM_DRIVE_TOKEN_PATH = "/dev/shm/.embodied_drive_token.json"


def _load_drive_oauth() -> DriveOAuthConfig:
    path = os.environ.get("DRIVE_OAUTH_PATH", "").strip()
    raw: Dict[str, Any] = {}
    if path and Path(path).is_file():
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return DriveOAuthConfig(
        client_id=str(os.environ.get("DRIVE_OAUTH_CLIENT_ID") or raw.get("client_id") or "").strip(),
        client_secret=str(
            os.environ.get("DRIVE_OAUTH_CLIENT_SECRET") or raw.get("client_secret") or ""
        ).strip(),
        refresh_token=str(
            os.environ.get("DRIVE_OAUTH_REFRESH_TOKEN") or raw.get("refresh_token") or ""
        ).strip(),
        token_uri=str(raw.get("token_uri") or "https://oauth2.googleapis.com/token").strip(),
    )


def _mint_drive_access_token(oauth: DriveOAuthConfig) -> str:
    resp = httpx.post(
        oauth.token_uri,
        data={
            "client_id": oauth.client_id,
            "client_secret": oauth.client_secret,
            "refresh_token": oauth.refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=20.0,
    )
    resp.raise_for_status()
    return str(resp.json()["access_token"])


def _effective_colab_timeout_s(template_id: str, requested_max_wall_s: int) -> int:
    """Clamp requested wall-clock timeout to the whitelisted template ceiling."""
    tpl = ALLOWED_TEMPLATES.get(template_id)
    if tpl is None:
        raise ValueError(f"Template not whitelisted: {template_id}")
    ceiling = int(tpl.get("max_wall_s", 1800))
    return max(60, min(int(requested_max_wall_s), ceiling))


def _build_colab_bootstrap_wrapper(
    target_script_content: str,
    *,
    run_id: str,
    commit_sha: str,
    github_owner: str,
    github_repo: str,
    drive_root: str,
    drive_access_token: Optional[str] = None,
    extra_args_json: str = "",
    shm_rclone_path: str = SHM_RCLONE_CONF_PATH,
    shm_token_path: str = SHM_DRIVE_TOKEN_PATH,
) -> str:
    """Build a self-cleaning Colab wrapper that stages a short-lived Drive token in `/dev/shm` (`0600`)
    and zero-byte shreds it in `finally:` after executing the audited target script."""
    script_b64 = base64.b64encode(target_script_content.encode("utf-8")).decode("ascii")
    token_b64 = (
        base64.b64encode(drive_access_token.encode("utf-8")).decode("ascii")
        if drive_access_token
        else ""
    )
    return f"""\"\"\"Ephemeral zero-trust Colab bootstrap wrapper (auto-shreds /dev/shm Drive token).\"\"\"
import base64
import json
import os
import pathlib
import subprocess
import sys
import tempfile

_SCRIPT_B64 = {script_b64!r}
_TOKEN_B64 = {token_b64!r}
_SHM_RCLONE = pathlib.Path({shm_rclone_path!r})
_SHM_TOKEN = pathlib.Path({shm_token_path!r})


def _shred_file(path: pathlib.Path) -> None:
    try:
        if not path.exists():
            return
        size = max(64, path.stat().st_size)
        with open(path, "r+b", buffering=0) as fh:
            fh.seek(0)
            fh.write(b"\\x00" * size)
            fh.flush()
            os.fsync(fh.fileno())
        path.unlink(missing_ok=True)
    except OSError:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _write_0600(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.chmod(str(path), 0o600)
        os.write(fd, content.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def main() -> int:
    env = os.environ.copy()
    env["EMBODIED_RUN_ID"] = {run_id!r}
    env["EMBODIED_COMMIT_SHA"] = {commit_sha!r}
    env["EMBODIED_GITHUB_OWNER"] = {github_owner!r}
    env["EMBODIED_GITHUB_REPO"] = {github_repo!r}
    env["EMBODIED_DRIVE_ROOT"] = {drive_root!r}
    if {extra_args_json!r}:
        env["EMBODIED_EXTRA_ARGS_JSON"] = {extra_args_json!r}

    target_path = None
    try:
        if _TOKEN_B64:
            tok = base64.b64decode(_TOKEN_B64).decode("utf-8")
            rclone_body = (
                "[gdrive]\\n"
                "type = drive\\n"
                "scope = drive\\n"
                f"token = {{json.dumps({{'access_token': tok}})}}\\n"
            )
            _write_0600(_SHM_RCLONE, rclone_body)
            _write_0600(_SHM_TOKEN, json.dumps({{"access_token": tok}}))
            env["EMBODIED_RCLONE_CONF"] = str(_SHM_RCLONE)
            env["EMBODIED_DRIVE_TOKEN_PATH"] = str(_SHM_TOKEN)

        fd, tmp_script = tempfile.mkstemp(prefix="embodied_target_", suffix=".py")
        os.close(fd)
        target_path = pathlib.Path(tmp_script)
        target_path.write_bytes(base64.b64decode(_SCRIPT_B64))
        proc = subprocess.run([sys.executable, str(target_path)], env=env)
        return int(proc.returncode)
    finally:
        _shred_file(_SHM_RCLONE)
        _shred_file(_SHM_TOKEN)
        if target_path is not None:
            try:
                target_path.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _drive_ensure_folder(access_token: str, parts: List[str]) -> str:
    headers = {"Authorization": f"Bearer {access_token}"}
    parent = "root"
    with httpx.Client(timeout=20.0) as client:
        for name in parts:
            if not name:
                continue
            esc = name.replace("\\", "\\\\").replace("'", "\\'")
            q = (
                f"name = '{esc}' and '{parent}' in parents "
                f"and mimeType = '{FOLDER_MIME}' and trashed = false"
            )
            r = client.get(
                f"{DRIVE_API_V3}/files",
                headers=headers,
                params={"q": q, "fields": "files(id,name)", "pageSize": 5},
            )
            r.raise_for_status()
            files = r.json().get("files", [])
            if files:
                parent = files[0]["id"]
            else:
                cr = client.post(
                    f"{DRIVE_API_V3}/files",
                    headers=headers,
                    json={"name": name, "mimeType": FOLDER_MIME, "parents": [parent]},
                    params={"fields": "id"},
                )
                cr.raise_for_status()
                parent = cr.json()["id"]
    return parent


def _drive_upload_bytes(
    access_token: str, folder_id: str, filename: str, data: bytes, mime: str = "application/json"
) -> str:
    headers = {"Authorization": f"Bearer {access_token}"}
    meta = {"name": filename, "parents": [folder_id]}
    boundary = "embodied_p20_boundary_7f9a2c"
    body = (
        f"--{boundary}\r\n"
        "Content-Type: application/json; charset=UTF-8\r\n\r\n"
        f"{json.dumps(meta)}\r\n"
        f"--{boundary}\r\n"
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")
    resp = httpx.post(
        f"{DRIVE_UPLOAD_V3}/files",
        headers={
            **headers,
            "Content-Type": f"multipart/related; boundary={boundary}",
        },
        params={"uploadType": "multipart", "fields": "id"},
        content=body,
        timeout=60.0,
    )
    resp.raise_for_status()
    return str(resp.json()["id"])


def _query_colab_usage() -> Dict[str, Any]:
    res = subprocess.run(
        ["colab", "--auth", "adc", "usage"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=45,
    )
    out = res.stdout or ""
    bal_m = re.search(r"Current balance:\s*([0-9.]+)", out)
    rate_m = re.search(r"Usage rate:\s*([0-9.]+)", out)
    act_m = re.search(r"Active assignments:\s*(\d+)", out)
    return {
        "rc": res.returncode,
        "balance_cu": float(bal_m.group(1)) if bal_m else None,
        "usage_rate_cu_per_hr": float(rate_m.group(1)) if rate_m else None,
        "active_assignments": int(act_m.group(1)) if act_m else None,
        "raw": out.strip()[:600],
        "checked_at": time.time(),
    }


def _fetch_and_verify_repo(owner: str, repo: str, sha: str, dest: Path) -> Tuple[Path, str]:
    url = f"https://github.com/{owner}/{repo}/archive/{sha}.tar.gz"
    resp = httpx.get(url, follow_redirects=True, timeout=60.0)
    resp.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
        tf.extractall(path=dest)
    roots = [p for p in dest.iterdir() if p.is_dir()]
    if not roots:
        raise RuntimeError(f"Empty archive extracted from {url}")
    repo_root = roots[0]
    fsm_path = repo_root / FROZEN_SAFETY_FSM_PATH
    actual_sha = hashlib.sha256(fsm_path.read_bytes()).hexdigest()
    if actual_sha != FROZEN_SAFETY_FSM_SHA256:
        raise RuntimeError(
            f"Aborted: safety_fsm.py SHA mismatch ({actual_sha} != {FROZEN_SAFETY_FSM_SHA256})"
        )
    return repo_root, actual_sha


def _build_smoke_probe_script(run_id: str, commit_sha: str) -> str:
    return f"""import json, os, platform, socket, subprocess, time
t0 = time.time()
info = {{
    "run_id": {run_id!r},
    "commit_sha": {commit_sha!r},
    "hostname": socket.gethostname(),
    "platform": platform.platform(),
    "utc_ts": int(t0),
}}
try:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.STDOUT,
        timeout=15,
    ).strip()
    info["gpu"] = smi
except Exception as e:
    info["gpu"] = f"none_or_cpu ({{e}})"

try:
    vk = subprocess.check_output(["vulkaninfo", "--summary"], text=True, stderr=subprocess.STDOUT, timeout=15)
    info["vulkan_detected"] = "NVIDIA" in vk or "deviceName" in vk
except Exception as e:
    info["vulkan_detected"] = False
    info["vulkan_note"] = str(e)[:200]

info["egl_nvidia_lib"] = os.path.exists("/usr/lib64-nvidia/libEGL_nvidia.so.0")
info["vulkan_nvidia_lib"] = os.path.exists("/usr/lib64-nvidia/libGLX_nvidia.so.0")
info["elapsed_s"] = round(time.time() - t0, 3)
info["status"] = "PASS"
print("__SMOKE_REPORT_JSON__:" + json.dumps(info), flush=True)
"""


def main() -> int:
    run_id = os.environ["RUN_ID"]
    pr_head_sha = os.environ["PR_HEAD_SHA"]
    gpu_tier = os.environ.get("GPU_TIER", "T4").upper()
    template_id = os.environ.get("TEMPLATE_ID", "gpu_vulkan_egl_smoke")
    max_wall_s = int(os.environ.get("MAX_WALL_S", "900"))
    script_path = os.environ.get("SCRIPT_PATH", "").strip()
    extra_args_json = os.environ.get("EXTRA_ARGS_JSON", "").strip()
    github_owner = os.environ.get("GITHUB_OWNER", "langueinf137-sketch")
    github_repo = os.environ.get("GITHUB_REPO", "embodied-control")
    gcp_project = os.environ.get("GCP_PROJECT", "embodied-control-mcp")
    drive_root = os.environ.get("DRIVE_ROOT_FOLDER", "Embodied_AI_Cloud")
    store_backend = os.environ.get("STORE_BACKEND", "firestore")

    store: BaseStateStore = create_state_store(store_backend, gcp_project)
    started_at = time.time()
    logs: List[str] = []

    def _log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}"
        print(line, flush=True)
        logs.append(line)
        store.update_doc(
            "runs",
            run_id,
            {
                "log_tail": "\n".join(logs[-60:]),
                "updated_at": time.time(),
            },
        )

    try:
        if template_id not in ALLOWED_TEMPLATES:
            raise ValueError(f"Template not whitelisted: {template_id}")

        effective_timeout_s = _effective_colab_timeout_s(template_id, max_wall_s)

        store.update_doc(
            "runs",
            run_id,
            {
                "status": "COLAB_RUNNING",
                "started_at": started_at,
                "updated_at": started_at,
            },
        )

        usage_before = _query_colab_usage()
        store.put_doc("meta", "colab_quota", usage_before)
        _log(
            f"Colab usage before run: balance={usage_before.get('balance_cu')} CU, "
            f"active={usage_before.get('active_assignments')}"
        )

        drive_oauth = _load_drive_oauth()

        with tempfile.TemporaryDirectory(prefix="embodied_run_") as td:
            td_path = Path(td)
            repo_root, fsm_sha = _fetch_and_verify_repo(
                github_owner, github_repo, pr_head_sha, td_path / "repo"
            )
            _log(f"Verified commit {pr_head_sha[:10]} & safety_fsm.py SHA={fsm_sha[:12]}...")

            if template_id == "gpu_vulkan_egl_smoke":
                local_script = td_path / "smoke_probe.py"
                local_script.write_text(
                    _build_smoke_probe_script(run_id, pr_head_sha), encoding="utf-8"
                )
            else:
                if template_id == "pr_script":
                    if not SCRIPT_PATH_RE.match(script_path) or ".." in script_path:
                        raise ValueError(f"Disallowed script_path: {script_path}")
                    target_script = repo_root / script_path
                    if not target_script.is_file():
                        raise FileNotFoundError(f"Script not found in commit: {script_path}")
                else:
                    entry = (
                        "stacks/jepa_lewm/test_phase19a.py"
                        if template_id == "phase19a_eval"
                        else "stacks/stack_b/test_phase19b.py"
                    )
                    target_script = repo_root / entry

                short_lived_drive_token: Optional[str] = None
                if drive_oauth.configured:
                    short_lived_drive_token = _mint_drive_access_token(drive_oauth)
                    _log("Minted ephemeral Drive access token for Colab /dev/shm (0600, auto-shred)")

                wrapper_script = td_path / "colab_entry_wrapper.py"
                wrapper_content = _build_colab_bootstrap_wrapper(
                    target_script.read_text(encoding="utf-8"),
                    run_id=run_id,
                    commit_sha=pr_head_sha,
                    github_owner=github_owner,
                    github_repo=github_repo,
                    drive_root=drive_root,
                    drive_access_token=short_lived_drive_token,
                    extra_args_json=extra_args_json,
                )
                fd = os.open(str(wrapper_script), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, wrapper_content.encode("utf-8"))
                finally:
                    os.close(fd)
                local_script = wrapper_script

            cmd = ["colab", "--auth", "adc", "run", "--timeout", str(effective_timeout_s)]
            if gpu_tier in {"T4", "L4", "A100"}:
                cmd += ["--gpu", gpu_tier]
            cmd.append(str(local_script))

            _log(
                f"Executing Mode A Colab run: template={template_id} gpu={gpu_tier} "
                f"timeout={effective_timeout_s}s"
            )
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=effective_timeout_s + 120,
            )
            out_lines = (proc.stdout or "").splitlines()
            for ln in out_lines[-40:]:
                logs.append(ln)

            report_obj: Dict[str, Any] = {
                "run_id": run_id,
                "commit_sha": pr_head_sha,
                "template_id": template_id,
                "gpu_tier": gpu_tier,
                "safety_fsm_sha256": fsm_sha,
                "rc": proc.returncode,
                "elapsed_s": round(time.time() - started_at, 2),
                "status": "PASS" if proc.returncode == 0 else "FAIL",
            }
            for ln in out_lines:
                if ln.startswith("__SMOKE_REPORT_JSON__:"):
                    try:
                        report_obj["probe"] = json.loads(ln.split("__SMOKE_REPORT_JSON__:", 1)[1])
                    except Exception:
                        pass

            usage_after = _query_colab_usage()
            store.put_doc("meta", "colab_quota", usage_after)
            if (
                usage_before.get("balance_cu") is not None
                and usage_after.get("balance_cu") is not None
            ):
                report_obj["cu_delta"] = round(
                    float(usage_before["balance_cu"]) - float(usage_after["balance_cu"]), 4
                )

            # Upload report + SHA-256 manifest to private Drive if configured
            uploaded_files: Dict[str, str] = {}
            if drive_oauth.configured:
                try:
                    access_token = _mint_drive_access_token(drive_oauth)
                    folder_id = _drive_ensure_folder(access_token, [drive_root, "runs", run_id])
                    report_bytes = json.dumps(report_obj, indent=2).encode("utf-8")
                    log_bytes = ("\n".join(logs) + "\n").encode("utf-8")
                    manifest = {
                        "run_id": run_id,
                        "commit_sha": pr_head_sha,
                        "safety_fsm_sha256": fsm_sha,
                        "all_verified": True,
                        "files": {
                            f"{template_id}_report.json": hashlib.sha256(report_bytes).hexdigest(),
                            "runner.log": hashlib.sha256(log_bytes).hexdigest(),
                        },
                    }
                    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
                    uploaded_files["report_id"] = _drive_upload_bytes(
                        access_token, folder_id, f"{template_id}_report.json", report_bytes
                    )
                    uploaded_files["log_id"] = _drive_upload_bytes(
                        access_token, folder_id, "runner.log", log_bytes, mime="text/plain"
                    )
                    uploaded_files["manifest_id"] = _drive_upload_bytes(
                        access_token, folder_id, f"{template_id}_manifest.sha256.json", manifest_bytes
                    )
                    _log(f"Uploaded report & SHA-256 manifest to Drive runs/{run_id}")
                except Exception as exc:
                    _log(f"Drive upload warning: {exc}")

            final_status = "COLAB_SUCCEEDED" if proc.returncode == 0 else "COLAB_FAILED"
            store.update_doc(
                "runs",
                run_id,
                {
                    "status": final_status,
                    "report": report_obj,
                    "drive_subpath": f"runs/{run_id}" if uploaded_files else None,
                    "log_tail": "\n".join(logs[-60:]),
                    "finished_at": time.time(),
                    "updated_at": time.time(),
                },
            )
            return proc.returncode
    except Exception as exc:
        _log(f"Runner error: {type(exc).__name__}: {exc}")
        store.update_doc(
            "runs",
            run_id,
            {
                "status": "COLAB_FAILED",
                "error": f"{type(exc).__name__}: {exc}",
                "finished_at": time.time(),
                "updated_at": time.time(),
            },
        )
        return 1
    finally:
        store.release_gpu_lock(run_id)


if __name__ == "__main__":
    sys.exit(main())
