"""Mode A headless Cloud Run Job runner for Google Colab Ultra 20x.

Executes whitelisted embodied-control templates using `colab --auth adc` with:
- Pre-flight frozen safety_fsm.py SHA-256 verification on exact PR_HEAD_SHA
- Real-time Firestore status, log tail, and Colab CU balance reporting
- Private Google Drive artifact upload + SHA-256 manifest generation
- Unconditional GPU concurrency lock release in `finally:`
"""

from __future__ import annotations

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


def _wait_for_wave0_ci(
    owner: str, repo: str, sha: str, timeout_s: int, log_fn: Any
) -> Tuple[bool, str]:
    """Poll public GitHub check-runs until Wave 0 CI is all green or fails/times out."""
    deadline = time.time() + max(60, min(timeout_s, 900))
    url = f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}/check-runs"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "embodied-colab-runner/0.20",
    }
    log_fn(f"Waiting for Wave 0 CI on {sha[:10]} (timeout={timeout_s}s)...")
    poll_num = 0
    while time.time() < deadline:
        poll_num += 1
        try:
            resp = httpx.get(url, headers=headers, timeout=20.0)
            resp.raise_for_status()
            runs = resp.json().get("check_runs", [])
            if runs:
                failed = [
                    f"{r.get('name')}:{r.get('conclusion')}"
                    for r in runs
                    if r.get("conclusion")
                    in {"failure", "cancelled", "timed_out", "action_required"}
                ]
                if failed:
                    return False, f"Wave 0 CI failed: {', '.join(failed)}"
                if all(
                    r.get("status") == "completed" and r.get("conclusion") == "success"
                    for r in runs
                ):
                    log_fn(f"Wave 0 CI GREEN ({len(runs)} check(s) passed on poll #{poll_num})")
                    return True, "ok"
                if poll_num % 3 == 1:
                    states = [f"{r.get('name')}={r.get('status')}" for r in runs]
                    log_fn(f"Wave 0 CI in progress: {', '.join(states)}")
            elif poll_num % 3 == 1:
                log_fn("Waiting for GitHub Actions check-run to register...")
        except Exception as exc:
            log_fn(f"Wave 0 CI poll warning: {exc}")
        time.sleep(10)
    return False, f"Timed out waiting {timeout_s}s for Wave 0 CI on {sha[:10]}"


def main() -> int:
    run_id = os.environ["RUN_ID"]
    pr_head_sha = os.environ["PR_HEAD_SHA"]
    gpu_tier = os.environ.get("GPU_TIER", "T4").upper()
    template_id = os.environ.get("TEMPLATE_ID", "gpu_vulkan_egl_smoke")
    max_wall_s = int(os.environ.get("MAX_WALL_S", "900"))
    script_path = os.environ.get("SCRIPT_PATH", "").strip()
    wait_ci = os.environ.get("WAIT_FOR_WAVE0_CI", "false").lower() in {"1", "true", "yes"}
    ci_wait_timeout_s = int(os.environ.get("CI_WAIT_TIMEOUT_S", "600"))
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

        if wait_ci:
            store.update_doc(
                "runs",
                run_id,
                {
                    "status": "PIPELINE_WAITING_CI",
                    "started_at": started_at,
                    "updated_at": started_at,
                },
            )
            ci_ok, ci_msg = _wait_for_wave0_ci(
                github_owner, github_repo, pr_head_sha, ci_wait_timeout_s, _log
            )
            if not ci_ok:
                _log(f"Aborting before Colab allocation (0.00 CU spent): {ci_msg}")
                store.update_doc(
                    "runs",
                    run_id,
                    {
                        "status": "WAVE0_CI_FAILED",
                        "error": ci_msg,
                        "finished_at": time.time(),
                        "updated_at": time.time(),
                    },
                )
                return 1

        store.update_doc(
            "runs",
            run_id,
            {
                "status": "COLAB_RUNNING",
                "started_at": started_at,
                "updated_at": time.time(),
            },
        )

        usage_before = _query_colab_usage()
        store.put_doc("meta", "colab_quota", usage_before)
        _log(
            f"Colab usage before run: balance={usage_before.get('balance_cu')} CU, "
            f"active={usage_before.get('active_assignments')}"
        )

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
            elif template_id == "pr_script":
                if not SCRIPT_PATH_RE.match(script_path) or ".." in script_path:
                    raise ValueError(f"Disallowed script_path: {script_path}")
                local_script = repo_root / script_path
                if not local_script.is_file():
                    raise FileNotFoundError(f"Script not found in commit: {script_path}")
            else:
                # phase19a_eval / phase19b_eval default entrypoints
                entry = (
                    "stacks/jepa_lewm/test_phase19a.py"
                    if template_id == "phase19a_eval"
                    else "stacks/stack_b/test_phase19b.py"
                )
                local_script = repo_root / entry

            cmd = ["colab", "--auth", "adc", "run", "--timeout", str(min(max_wall_s, 1800))]
            if gpu_tier in {"T4", "L4", "A100"}:
                cmd += ["--gpu", gpu_tier]
            cmd.append(str(local_script))

            _log(f"Executing Mode A Colab run: template={template_id} gpu={gpu_tier}")
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=max_wall_s + 120,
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
            drive_oauth = _load_drive_oauth()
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
