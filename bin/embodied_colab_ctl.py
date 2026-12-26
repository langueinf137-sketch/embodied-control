#!/usr/bin/env python3
"""Headless Google Colab Ultra 20x + rclone (gdrive:Embodied_AI_Cloud/) control plane.

100% Python 3 stdlib. Runs on thin local control plane with strict Drive prefix isolation.

Key safety invariants:
- Coordinates session quota via EMBODIED_STATE_DIR (~/.cache/embodied_colab/quota.lock & sessions.json).
- Hard-forbids access outside gdrive:Embodied_AI_Cloud/ and blocks env-configured FORBIDDEN_DRIVE_PREFIXES.
- Injects rclone credentials ONLY into remote RAM /dev/shm/rclone.conf (chmod 600); never
  persists credentials on disk, in git, or in stdout/stderr logs.
- Enforces low CU budget default (<= 5.0 CU for verification, hard cap 100.0 CU) and automatic
  cleanup on any provisioning/runtime exception (zero orphan VM guarantee).
- Provides zero-local-disk streaming pipes (`stream-to-gdrive` & `stream-to-4090`) bridging
  a remote SSH host (`EMBODIED_REMOTE_HOST`) <-> gdrive:Embodied_AI_Cloud/ directly in RAM.
"""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DRIVE_REMOTE = os.environ.get("EMBODIED_DRIVE_REMOTE", "gdrive:Embodied_AI_Cloud")
DEFAULT_REMOTE_WORKSPACE = "/content/embodied-workspace"
DEFAULT_SSH_HOST = os.environ.get("EMBODIED_REMOTE_HOST", "gpu-workstation")
MAX_GPU_INSTANCES = 1
MAX_CPU_INSTANCES = 2
HEAVY_GPU_TIERS = frozenset({"A100", "H100", "G4"})
LIGHT_GPU_TIERS = frozenset({"L4", "T4"})
HARD_CU_CAP = 100.0
DEFAULT_CU_BUDGET = 5.0
ALLOWED_DRIVE_REMOTE_NAME = "gdrive"
ALLOWED_DRIVE_ROOT_DIR = "Embodied_AI_Cloud"
FORBIDDEN_DRIVE_PREFIXES = tuple(
    tok.strip().lower()
    for tok in os.environ.get("EMBODIED_FORBIDDEN_DRIVE_PREFIXES", "restricted_tenant,private_cloud").split(",")
    if tok.strip()
)
FORBIDDEN_REMOTE_SUBSTRINGS = FORBIDDEN_DRIVE_PREFIXES

CU_RATE_TABLE = {
    "A100": 13.08,
    "H100": 18.0,
    "G4": 5.5,
    "L4": 2.33,
    "T4": 1.17,
    "CPU": 0.26,
}


def find_cli(name: str, env_var: str, extra_paths: List[str]) -> str:
    override = os.environ.get(env_var, "").strip()
    if override:
        return override
    found = shutil.which(name)
    if found:
        return found
    for cand in extra_paths:
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return name


def get_colab_bin() -> str:
    return find_cli("colab", "EMBODIED_COLAB_BIN", [str(Path.home() / ".local" / "bin" / "colab")])


def get_rclone_bin() -> str:
    return find_cli(
        "rclone",
        "EMBODIED_RCLONE_BIN",
        ["/opt/homebrew/bin/rclone", str(Path.home() / ".local" / "bin" / "rclone"), "/usr/local/bin/rclone"],
    )


def get_quota_dir() -> Path:
    """Session quota lock directory (EMBODIED_STATE_DIR, default ~/.cache/embodied_colab)."""
    override = (
        os.environ.get("EMBODIED_STATE_DIR", "").strip()
        or os.environ.get("EMBODIED_COLAB_QUOTA_DIR", "").strip()
    )
    return Path(override) if override else (Path.home() / ".cache" / "embodied_colab")


def _reject_unsafe_drive_chars(raw: str, label: str = "Drive path") -> None:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"ISOLATION VIOLATION: empty or non-string {label}")
    if "\\" in raw:
        raise ValueError(f"ISOLATION VIOLATION: backslash forbidden in {label}: {raw!r}")
    for ch in raw:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ValueError(f"ISOLATION VIOLATION: control character forbidden in {label}")


def validate_drive_target(target: str) -> str:
    """Hard-enforce Drive physical isolation: allow ONLY gdrive:Embodied_AI_Cloud or gdrive:Embodied_AI_Cloud/*."""
    _reject_unsafe_drive_chars(target, "Drive target")
    t = target.strip()
    t_lower = t.lower()
    for bad in FORBIDDEN_REMOTE_SUBSTRINGS:
        if bad in t_lower:
            raise ValueError(f"ISOLATION VIOLATION: refusing to touch forbidden remote '{t}'")

    remote_name, sep, raw_rel = t.partition(":")
    if sep != ":" or remote_name != ALLOWED_DRIVE_REMOTE_NAME:
        raise ValueError(
            f"ISOLATION VIOLATION: remote target '{t}' must use exact '{ALLOWED_DRIVE_REMOTE_NAME}:' remote"
        )

    rel_stripped = raw_rel.lstrip("/")
    if not rel_stripped:
        raise ValueError(
            f"ISOLATION VIOLATION: remote target '{t}' must be under '{ALLOWED_DRIVE_REMOTE_NAME}:{ALLOWED_DRIVE_ROOT_DIR}'"
        )

    raw_segments = rel_stripped.split("/")
    if ".." in raw_segments or ".." in PurePosixPath(rel_stripped).parts:
        raise ValueError(f"ISOLATION VIOLATION: path traversal '..' forbidden in remote target '{t}'")

    rel_norm = posixpath.normpath(rel_stripped)
    rel_norm_lower = rel_norm.lower()
    for bad in FORBIDDEN_REMOTE_SUBSTRINGS:
        if bad in rel_norm_lower:
            raise ValueError(f"ISOLATION VIOLATION: refusing to touch forbidden normalized remote '{rel_norm}'")
    if ".." in PurePosixPath(rel_norm).parts:
        raise ValueError(f"ISOLATION VIOLATION: normalized path traversal forbidden in '{t}'")

    if not (rel_norm == ALLOWED_DRIVE_ROOT_DIR or rel_norm.startswith(f"{ALLOWED_DRIVE_ROOT_DIR}/")):
        raise ValueError(
            f"ISOLATION VIOLATION: remote target '{t}' must be strictly under "
            f"'{ALLOWED_DRIVE_REMOTE_NAME}:{ALLOWED_DRIVE_ROOT_DIR}/'"
        )
    return f"{ALLOWED_DRIVE_REMOTE_NAME}:{rel_norm}"


def normalize_drive_subpath(subpath: str, drive_remote: str = DEFAULT_DRIVE_REMOTE) -> str:
    base = validate_drive_target(drive_remote).rstrip("/")
    _reject_unsafe_drive_chars(subpath, "Drive subpath")
    sub = subpath.strip()
    if ":" in sub:
        # Full remote URI MUST pass through strict validate_drive_target (never bypass '..' or prefix checks)
        return validate_drive_target(sub)
    sub_rel = sub.lstrip("/")
    if not sub_rel or ".." in sub_rel.split("/") or ".." in PurePosixPath(sub_rel).parts:
        raise ValueError(f"Invalid Drive subpath: '{subpath}'")
    return validate_drive_target(f"{base}/{sub_rel}")


def build_ssh_stat_sha_cmd(src_4090: str) -> str:
    q = shlex.quote(str(src_4090))
    return f"stat -c%s -- {q} && sha256sum -- {q}"


def build_ssh_cat_cmd(src_4090: str) -> str:
    return f"cat -- {shlex.quote(str(src_4090))}"


def build_ssh_recv_cmd(dst_parent: str, dst_part: str) -> str:
    qp = shlex.quote(str(dst_parent))
    qf = shlex.quote(str(dst_part))
    return f"mkdir -p -- {qp} && cat > {qf} && stat -c%s -- {qf} && sha256sum -- {qf}"


def build_ssh_rm_cmd(path_4090: str) -> str:
    return f"rm -f -- {shlex.quote(str(path_4090))}"


def build_ssh_mv_cmd(src_part: str, dst_4090: str) -> str:
    return f"mv -f -- {shlex.quote(str(src_part))} {shlex.quote(str(dst_4090))}"


@contextmanager
def quota_lock(quota_dir: Optional[Path] = None) -> Iterator[Tuple[Path, Dict[str, Any]]]:
    """Acquire exclusive flock on EMBODIED_STATE_DIR/quota.lock."""
    qdir = quota_dir or get_quota_dir()
    qdir.mkdir(parents=True, exist_ok=True)
    lock_file = qdir / "quota.lock"
    state_file = qdir / "sessions.json"

    with open(lock_file, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {"sessions": {}}
            if "sessions" not in state or not isinstance(state["sessions"], dict):
                state["sessions"] = {}
            yield state_file, state
            tmp = qdir / f".sessions.json.tmp.{os.getpid()}"
            tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, state_file)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def parse_live_session_names(sessions_stdout: str) -> Optional[set]:
    text = sessions_stdout.strip()
    if not text:
        return None
    if "No active sessions found on server" in text:
        return set()
    live = set()
    for line in text.splitlines():
        m = re.match(r"^\[([^\]]+)\]\s+\S+\s+\|\s+Hardware:", line.strip())
        if m:
            name = m.group(1).strip()
            if name and name != "?":
                live.add(name)
    return live if live else None


def query_colab_sessions() -> Tuple[int, str, Optional[set]]:
    colab = get_colab_bin()
    res = subprocess.run([colab, "sessions"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    names = parse_live_session_names(res.stdout) if res.returncode == 0 else None
    return res.returncode, res.stdout.strip(), names


def query_colab_usage() -> Dict[str, Any]:
    colab = get_colab_bin()
    res = subprocess.run([colab, "usage"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    raw = res.stdout.strip()
    balance = None
    rate = None
    active = None
    for ln in raw.splitlines():
        m_bal = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", ln)
        if m_bal:
            balance = float(m_bal.group(1))
        m_rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", ln)
        if m_rate:
            rate = float(m_rate.group(1))
        m_act = re.search(r"Active assignments:\s*(\d+)", ln)
        if m_act:
            active = int(m_act.group(1))
    return {
        "rc": res.returncode,
        "balance_cu": balance,
        "usage_rate_cu_hr": rate,
        "active_assignments": active,
        "raw": raw,
    }


def reconcile_live_sessions(quota_dir: Optional[Path] = None) -> List[str]:
    """Prune locally registered sessions that are no longer live on Colab servers."""
    rc, _out, live_names = query_colab_sessions()
    if rc != 0 or live_names is None:
        return []
    pruned: List[str] = []
    with quota_lock(quota_dir) as (_sf, state):
        sessions = state["sessions"]
        for sname in list(sessions.keys()):
            if sessions[sname].get("status") == "provisioning":
                continue
            if sname not in live_names:
                sessions.pop(sname, None)
                pruned.append(sname)
    return pruned


def check_and_reserve_slot(
    session: str,
    gpu: Optional[str],
    high_mem: bool,
    cu_budget: float,
    campaign: str = "",
    quota_dir: Optional[Path] = None,
    allow_dual_tier: bool = False,
) -> Dict[str, Any]:
    """Enforce multi-tenant Colab quota (default max 1 GPU; optional dual-tier max 1 heavy + 1 light embodied-only)."""
    if cu_budget <= 0 or cu_budget > HARD_CU_CAP:
        raise ValueError(f"CU budget {cu_budget} must be in (0, {HARD_CU_CAP}]")
    reconcile_live_sessions(quota_dir=quota_dir)
    hw_class = "gpu" if gpu else "cpu"
    gpu_upper = gpu.upper() if gpu else None
    with quota_lock(quota_dir) as (_sf, state):
        sessions = state["sessions"]
        if session in sessions:
            raise RuntimeError(f"Session '{session}' is already registered in quota.lock")
        active_gpu_entries = [s for s in sessions.values() if s.get("hardware_class") == "gpu"]
        active_gpu = len(active_gpu_entries)
        active_cpu = sum(1 for s in sessions.values() if s.get("hardware_class") == "cpu")
        if hw_class == "gpu":
            if not allow_dual_tier:
                if active_gpu >= MAX_GPU_INSTANCES:
                    raise RuntimeError(f"Quota blocked: {active_gpu} GPU session already active (max {MAX_GPU_INSTANCES})")
            else:
                # Dual-tier mode (Phase 9+): strictly forbidden if any non-embodied GPU session is active;
                # allows at most 1 heavy GPU (A100/H100/G4) + 1 light GPU (L4/T4) concurrently (total <= 2).
                foreign_gpu = [s for s in active_gpu_entries if s.get("domain") != "embodied"]
                if foreign_gpu:
                    raise RuntimeError(
                        f"Dual-tier quota blocked: {len(foreign_gpu)} non-embodied GPU session(s) active"
                    )
                if active_gpu >= 2:
                    raise RuntimeError(f"Dual-tier quota blocked: {active_gpu} GPU sessions already active (max 2)")
                active_heavy = sum(1 for s in active_gpu_entries if str(s.get("gpu_type") or "").upper() in HEAVY_GPU_TIERS)
                active_light = sum(1 for s in active_gpu_entries if str(s.get("gpu_type") or "").upper() in LIGHT_GPU_TIERS)
                if gpu_upper in HEAVY_GPU_TIERS and active_heavy >= 1:
                    raise RuntimeError(f"Dual-tier quota blocked: heavy GPU tier already active ({active_heavy}/1)")
                if gpu_upper in LIGHT_GPU_TIERS and active_light >= 1:
                    raise RuntimeError(f"Dual-tier quota blocked: light GPU tier already active ({active_light}/1)")
                if gpu_upper not in HEAVY_GPU_TIERS and gpu_upper not in LIGHT_GPU_TIERS and active_gpu >= MAX_GPU_INSTANCES:
                    raise RuntimeError(f"Dual-tier quota blocked: unknown GPU tier '{gpu_upper}' with active GPU")
        if hw_class == "cpu" and active_cpu >= MAX_CPU_INSTANCES:
            raise RuntimeError(f"Quota blocked: {active_cpu} CPU sessions already active (max {MAX_CPU_INSTANCES})")
        entry = {
            "session": session,
            "domain": "embodied",
            "hardware_class": hw_class,
            "gpu_type": gpu_upper,
            "high_mem": bool(high_mem),
            "cu_budget_limit": float(cu_budget),
            "campaign": campaign,
            "allow_dual_tier": bool(allow_dual_tier),
            "status": "provisioning",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        sessions[session] = entry
        return entry


def update_slot(session: str, updates: Dict[str, Any], quota_dir: Optional[Path] = None) -> None:
    with quota_lock(quota_dir) as (_sf, state):
        if session in state["sessions"]:
            state["sessions"][session].update(updates)


def release_slot(session: str, quota_dir: Optional[Path] = None) -> None:
    with quota_lock(quota_dir) as (_sf, state):
        state["sessions"].pop(session, None)


def run_colab_exec_python(
    session: str,
    python_code: str,
    *,
    check: bool = True,
    timeout: float = 0.0,
    retries: int = 3,
    proc_timeout_s: Optional[float] = 300.0,
) -> subprocess.CompletedProcess:
    colab = get_colab_bin()
    cmd = [colab, "exec", "-s", session, "--timeout", str(timeout)]
    last_err = ""
    for attempt in range(1, max(1, retries) + 1):
        try:
            res = subprocess.run(
                cmd,
                input=python_code,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=proc_timeout_s,
            )
            combined = (res.stderr.strip() or res.stdout.strip())
            transient = res.returncode != 0 and any(
                tok in combined
                for tok in (
                    "ReadTimeout",
                    "Read timed out",
                    "Connection was lost",
                    "Connection is already closed",
                    "WebSocketConnectionClosedException",
                    "SSLError",
                    "UNEXPECTED_EOF_WHILE_READING",
                    "503 Server Error",
                    "502 Server Error",
                )
            )
            if not transient:
                if check and res.returncode != 0:
                    raise RuntimeError(f"colab exec failed ({res.returncode}): {combined[:800]}")
                return res
            last_err = f"colab exec transient ({res.returncode}): {combined[:400]}"
        except subprocess.TimeoutExpired:
            last_err = f"colab exec subprocess timed out after {proc_timeout_s}s"
        if attempt < retries:
            time.sleep(2.0 * attempt)
    if check:
        raise RuntimeError(last_err or "colab exec failed")
    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=last_err)


def push_rclone_conf_to_shm(session: str, rclone_conf_path: Path) -> None:
    """Refresh OAuth token on Mac (best-effort) and inject rclone.conf strictly into remote RAM /dev/shm/rclone.conf (chmod 600)."""
    if not rclone_conf_path.is_file():
        raise FileNotFoundError(f"Local rclone config not found: {rclone_conf_path}")
    # Ensure access_token in local rclone.conf is fresh (60m validity) before injecting into Colab RAM
    try:
        rclone_bin = get_rclone_bin()
        subprocess.run([rclone_bin, "about", "gdrive:", "--json"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except Exception:
        pass
    b64 = base64.b64encode(rclone_conf_path.read_bytes()).decode("ascii")
    # Never print/log b64 or config content!
    py_snippet = (
        "import base64, os, pathlib\n"
        "p = pathlib.Path('/dev/shm/rclone.conf')\n"
        f"p.write_bytes(base64.b64decode({b64!r}))\n"
        "os.chmod(p, 0o600)\n"
        "assert p.stat().st_size > 0 and oct(p.stat().st_mode & 0o777) == '0o600'\n"
        "print('RCLONE_SHM_600_OK')\n"
    )
    res = run_colab_exec_python(session, py_snippet, check=True, timeout=30.0, proc_timeout_s=60.0)
    if "RCLONE_SHM_600_OK" not in (res.stdout or ""):
        raise RuntimeError("Failed to verify /dev/shm/rclone.conf injection")


def ensure_remote_rclone_and_probe(session: str, drive_remote: str) -> Dict[str, Any]:
    """Probe exact Colab GPU hardware in a clean subprocess (zero rclone binary installed on Colab VM)."""
    validate_drive_target(drive_remote)
    probe_py = r'''
import json, os, pathlib, shutil, subprocess, sys, traceback

try:
    sub_code = (
        "import json, torch\n"
        "avail = torch.cuda.is_available()\n"
        "name = torch.cuda.get_device_name(0) if avail else None\n"
        "vb = int(torch.cuda.get_device_properties(0).total_memory) if avail else 0\n"
        "print(json.dumps({'avail': avail, 'name': name, 'vb': vb, 'tv': torch.__version__, 'tc': getattr(torch.version, 'cuda', None)}))\n"
    )
    sp = json.loads(subprocess.check_output([sys.executable, "-c", sub_code], text=True, timeout=30).strip().splitlines()[-1])
    gpu_avail = bool(sp["avail"])
    gpu_name = sp["name"]
    vram_bytes = int(sp["vb"])
    vram_mib = round(vram_bytes / (1024 ** 2), 1)
    vram_gib = round(vram_bytes / (1024 ** 3), 2)
    cuda_ver = sp["tc"]

    up = (gpu_name or "").upper()
    if not gpu_avail:
        tier = "CPU"
    elif "H100" in up and vram_gib >= 75.0:
        tier = "H100_80GB"
    elif "A100" in up and vram_gib >= 75.0:
        tier = "A100_80GB"
    elif "A100" in up:
        tier = "A100_40GB"
    elif "L4" in up:
        tier = "L4"
    elif "G4" in up:
        tier = "G4"
    elif "T4" in up:
        tier = "T4"
    else:
        tier = "OTHER_" + str(gpu_name)

    du = shutil.disk_usage("/content")
    payload = {
        "gpu_available": gpu_avail,
        "gpu_name": gpu_name,
        "gpu_tier": tier,
        "vram_bytes": vram_bytes,
        "vram_mib": vram_mib,
        "vram_gib": vram_gib,
        "meets_hc1_75gib": bool(vram_bytes >= int(75.0 * (1024 ** 3))),
        "torch_version": sp["tv"],
        "torch_cuda": cuda_ver,
        "cpu_count": os.cpu_count(),
        "content_free_gib": round(du.free / (1024 ** 3), 2),
        "drive_transport": "pure_python_gdrive_v3_rest",
        "shm_rclone_conf_mode": oct(pathlib.Path("/dev/shm/rclone.conf").stat().st_mode & 0o777),
    }
    print("__EMBODIED_PROBE_JSON__:" + json.dumps(payload, ensure_ascii=False), flush=True)
except Exception:
    traceback.print_exc()
    raise
'''
    res = run_colab_exec_python(session, probe_py, check=True, timeout=180.0, proc_timeout_s=210.0)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    for line in combined.splitlines():
        if line.startswith("__EMBODIED_PROBE_JSON__:"):
            return json.loads(line.split(":", 1)[1])
    raise RuntimeError(f"Probe marker missing: stdout={(res.stdout or '')[-500:]} stderr={(res.stderr or '')[-500:]}")


def _reap_unaliased_orphans() -> List[str]:
    """Safely unassign any server-side `[?]` assignments not tracked in local colab-cli store.

    Skips reaping whenever another session is actively `provisioning` in quota.lock so dual-tier
    concurrent launches can never reap each other mid-allocation!
    """
    try:
        with quota_lock() as (_sf, state):
            if any(s.get("status") == "provisioning" for s in state.get("sessions", {}).values()):
                return []
    except Exception:
        pass
    colab_py = Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"
    if not colab_py.is_file():
        return []
    reaper_code = (
        "import json\n"
        "from colab_cli.common import state\n"
        "known = {s.endpoint for s in state.store.list_all()} if hasattr(state.store, 'list_all') else set()\n"
        "reaped = []\n"
        "for a in state.client.list_assignments():\n"
        "    if a.endpoint not in known:\n"
        "        state.client.unassign(a.endpoint)\n"
        "        reaped.append(a.endpoint)\n"
        "print(json.dumps(reaped))\n"
    )
    try:
        res = subprocess.run([str(colab_py), "-c", reaper_code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=45)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return []


def _force_stop_session(session: str) -> None:
    colab = get_colab_bin()
    try:
        subprocess.run([colab, "stop", "-s", session], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=45)
    except Exception:
        pass
    _reap_unaliased_orphans()
    release_slot(session)


def cmd_up(args: argparse.Namespace) -> int:
    colab = get_colab_bin()
    drive_remote = validate_drive_target(args.remote)
    check_and_reserve_slot(
        session=args.session,
        gpu=args.gpu,
        high_mem=args.high_mem,
        cu_budget=args.cu_budget,
        campaign=args.campaign or "",
        allow_dual_tier=bool(getattr(args, "allow_dual_tier", False)),
    )
    gpu_attempts: List[Optional[str]] = [args.gpu]
    if args.fallback_gpu:
        for fb in str(args.fallback_gpu).split(","):
            fb_clean = fb.strip()
            if fb_clean and fb_clean not in gpu_attempts:
                gpu_attempts.append(fb_clean)

    attempt_log: List[Dict[str, Any]] = []
    allocated_gpu: Optional[str] = None
    created = False
    try:
        for idx, g_req in enumerate(gpu_attempts):
            new_cmd = [colab, "new", "-s", args.session]
            if g_req:
                new_cmd.extend(["--gpu", g_req])
            if args.high_mem and (not g_req or g_req.upper() != "G4"):
                new_cmd.append("--high-mem")
            # Cap internal 503 retries on multi-GPU fallback so unavailable tiers fail fast cleanly.
            sub_env = os.environ.copy()
            if len(gpu_attempts) > 1:
                sub_env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
                sub_env.setdefault("COLAB_CLI_RETRY_BACKOFF", "4")
            attempt_timeout = 120 if (idx + 1 < len(gpu_attempts)) else 180
            try:
                res = subprocess.run(new_cmd, env=sub_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=attempt_timeout)
                rc_code = res.returncode
                out_s = (res.stdout or "").strip()
            except subprocess.TimeoutExpired:
                rc_code = 124
                out_s = f"timed out after {attempt_timeout}s waiting for {g_req} allocation"
            attempt_log.append({"gpu_requested": g_req, "rc": rc_code, "output": out_s[-400:]})
            if rc_code == 0:
                allocated_gpu = g_req
                created = True
                break
            # Clean any partial or unaliased server assignment before trying fallback GPU
            subprocess.run([colab, "stop", "-s", args.session], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            _reap_unaliased_orphans()
            if idx + 1 < len(gpu_attempts):
                print(
                    f"[embodied_colab_ctl] Primary GPU '{g_req}' unavailable (rc={rc_code}: {out_s[-200:]}); "
                    f"falling back to '{gpu_attempts[idx + 1]}'",
                    file=sys.stderr,
                )

        if not created:
            raise RuntimeError(f"colab new failed for all GPU attempts: {attempt_log}")

        time.sleep(2.0)
        run_colab_exec_python(args.session, "print('KERNEL_READY')\n", check=True, timeout=30.0, proc_timeout_s=60.0)
        push_rclone_conf_to_shm(args.session, Path(args.rclone_conf).expanduser())
        probed = ensure_remote_rclone_and_probe(args.session, drive_remote)

        update_slot(
            args.session,
            {
                "status": "active",
                "gpu_type": allocated_gpu.upper() if allocated_gpu else None,
                "actual_gpu_name": probed.get("gpu_name"),
                "actual_gpu_tier": probed.get("gpu_tier"),
                "actual_vram_gib": probed.get("vram_gib"),
            },
        )
        print(
            json.dumps(
                {
                    "status": "up",
                    "session": args.session,
                    "requested_gpu": args.gpu,
                    "allocated_gpu_arg": allocated_gpu,
                    "fallback_used": bool(allocated_gpu != args.gpu),
                    "attempts": attempt_log,
                    "probe": probed,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:
        _force_stop_session(args.session)
        print(json.dumps({"status": "FAIL", "error": str(exc), "attempts": attempt_log}, indent=2), file=sys.stderr)
        return 1


def build_embodied_sync_tarball(workspace_root: Path) -> Tuple[Path, str, List[str]]:
    """Package ONLY clean control & lightweight JEPA trainer source (zero secrets/weights/datasets)."""
    fd, tmp_name = tempfile.mkstemp(prefix="embodied_colab_sync_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)
    included: List[str] = []

    rel_paths = [
        "bin/colab_embodied_runner.py",
        "bin/cloud_sync.py",
        "bin/log_audit_run.py",
        "configs/cloud_contract.yaml",
        "stacks/jepa_lewm/train_jepa_colab.py",
        "stacks/jepa_lewm/lewm_model.py",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in rel_paths:
            fp = workspace_root / rel
            if fp.is_file():
                tf.add(fp, arcname=rel)
                included.append(rel)
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, sha, included


def cmd_sync(args: argparse.Namespace) -> int:
    colab = get_colab_bin()
    tar_path, tar_sha, included = build_embodied_sync_tarball(ROOT)
    remote_tar = "/tmp/embodied_colab_sync.tar.gz"
    try:
        up_res = subprocess.run([colab, "upload", "-s", args.session, str(tar_path), remote_tar], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        if up_res.returncode != 0:
            b64 = base64.b64encode(tar_path.read_bytes()).decode("ascii")
            run_colab_exec_python(
                args.session,
                f"import base64, pathlib; pathlib.Path({remote_tar!r}).write_bytes(base64.b64decode({b64!r}))\n",
                check=True,
                timeout=60.0,
            )
        verify_py = (
            "import hashlib, pathlib, tarfile\n"
            f"tp = pathlib.Path({remote_tar!r})\n"
            "got = hashlib.sha256(tp.read_bytes()).hexdigest()\n"
            f"assert got == {tar_sha!r}, f'SHA mismatch: {{got}}'\n"
            f"dst = pathlib.Path({args.remote_root!r})\n"
            "dst.mkdir(parents=True, exist_ok=True)\n"
            "with tarfile.open(tp, 'r:gz') as tf:\n"
            "    tf.extractall(dst)\n"
            "tp.unlink(missing_ok=True)\n"
            "print('__EMBODIED_SYNC_OK__:' + got)\n"
        )
        res = run_colab_exec_python(args.session, verify_py, check=True, timeout=60.0, proc_timeout_s=90.0)
        if "__EMBODIED_SYNC_OK__:" not in (res.stdout or ""):
            raise RuntimeError(f"Remote sync verify failed: {(res.stdout or '')[-400:]}")
        print(json.dumps({"status": "synced", "sha256": tar_sha, "files": included, "remote_root": args.remote_root}, indent=2))
        return 0
    finally:
        tar_path.unlink(missing_ok=True)


def cmd_run(args: argparse.Namespace) -> int:
    colab = get_colab_bin()
    drive_remote = validate_drive_target(args.remote)
    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    job["session"] = args.session
    job["drive_remote"] = drive_remote
    job["cu_budget_limit"] = float(args.cu_budget)
    if args.cu_rate is not None:
        job["cu_rate_per_hour"] = float(args.cu_rate)
    job["idle_timeout_s"] = float(args.idle_timeout)
    job.setdefault("auto_unassign", True)

    job_b64 = base64.b64encode(json.dumps(job, indent=2, ensure_ascii=False).encode("utf-8")).decode("ascii")
    stage_py = (
        "import base64, pathlib\n"
        f"root = pathlib.Path({args.remote_root!r})\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        f"(root / 'active_job.json').write_bytes(base64.b64decode({job_b64!r}))\n"
        "print('EMBODIED_JOB_STAGED')\n"
    )
    run_colab_exec_python(args.session, stage_py, check=True, timeout=30.0, proc_timeout_s=60.0)

    runner_path = ROOT / "bin" / "colab_embodied_runner.py"
    exec_cmd = [
        colab,
        "exec",
        "-s",
        args.session,
        "--timeout",
        "0",
        "--env",
        f"EMBODIED_WORKSPACE={args.remote_root}",
        "--env",
        f"EMBODIED_DRIVE_REMOTE={drive_remote}",
        "--env",
        "RCLONE_CONFIG=/dev/shm/rclone.conf",
        "-f",
        str(runner_path),
    ]

    final_payload: Optional[Dict[str, Any]] = None
    ws_dropped = False
    proc = subprocess.Popen(exec_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            print(line, flush=True)
            if "Connection was lost" in line or "WebSocketConnectionClosedException" in line:
                ws_dropped = True
            if line.startswith("__EMBODIED_COLAB_FINAL__:"):
                try:
                    final_payload = json.loads(line.split(":", 1)[1])
                except Exception:
                    pass
        rc = proc.wait()

        # HTTP REST re-attach: if WS dropped mid-run, kernel keeps running on Colab!
        # Poll `/content/scratch/{session}_final_report.json` via `colab download` without interrupting kernel.
        if final_payload is None and (ws_dropped or rc != 0):
            remote_rep = f"/content/scratch/{args.session}_final_report.json"
            deadline = time.monotonic() + min(float(args.idle_timeout), 480.0)
            print(
                f"[embodied_colab_ctl] WS ended before final marker (rc={rc}); re-attaching via HTTP REST poll on {remote_rep}...",
                file=sys.stderr,
                flush=True,
            )
            while time.monotonic() < deadline:
                time.sleep(15.0)
                fd_r, tmp_r = tempfile.mkstemp(prefix="embodied_rep_", suffix=".json")
                os.close(fd_r)
                tmp_rp = Path(tmp_r)
                try:
                    dl = subprocess.run(
                        [colab, "download", "-s", args.session, remote_rep, str(tmp_rp)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=45,
                    )
                    if dl.returncode == 0 and tmp_rp.is_file() and tmp_rp.stat().st_size > 10:
                        final_payload = json.loads(tmp_rp.read_text(encoding="utf-8"))
                        print("__EMBODIED_COLAB_FINAL__:" + json.dumps(final_payload, ensure_ascii=False), flush=True)
                        break
                except Exception:
                    pass
                finally:
                    tmp_rp.unlink(missing_ok=True)
                _rc_chk, _out_chk, live_chk = query_colab_sessions()
                if live_chk is not None and args.session not in live_chk:
                    print(f"[embodied_colab_ctl] Session '{args.session}' self-unassigned on server.", file=sys.stderr, flush=True)
                    break

        if final_payload is not None:
            return 0 if final_payload.get("status") == "PASS" else 1
        return rc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(2.0)
        # Zero-orphan guarantee: if auto_unassign was enabled and session still lingers, force stop!
        if job.get("auto_unassign", True):
            _rc_s, _out_s, live = query_colab_sessions()
            if live is not None and args.session in live:
                print(f"[embodied_colab_ctl] Session '{args.session}' still live after run; forcing colab stop!", file=sys.stderr)
                _force_stop_session(args.session)
        reconcile_live_sessions()


def cmd_stop(args: argparse.Namespace) -> int:
    colab = get_colab_bin()
    res = subprocess.run([colab, "stop", "-s", args.session], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=45)
    release_slot(args.session)
    reconcile_live_sessions()
    ok = res.returncode == 0 or args.force
    print(json.dumps({"status": "stopped" if ok else "FAIL", "session": args.session, "rc": res.returncode, "output": res.stdout.strip()}, indent=2))
    return 0 if ok else res.returncode


def cmd_status(_args: argparse.Namespace) -> int:
    reconcile_live_sessions()
    rc_s, out_s, live = query_colab_sessions()
    usage = query_colab_usage()
    with quota_lock() as (_sf, state):
        local_sessions = dict(state.get("sessions", {}))
    print(
        json.dumps(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "sessions_rc": rc_s,
                "live_sessions": sorted(live) if live is not None else None,
                "sessions_raw": out_s,
                "usage": {k: v for k, v in usage.items() if k != "raw"},
                "quota_lock_sessions": local_sessions,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_stream_to_gdrive(args: argparse.Namespace) -> int:
    """Zero-local-disk streaming bridge: ssh <host> 'cat <src>' | rclone rcat gdrive:Embodied_AI_Cloud/<dst>."""
    rclone = get_rclone_bin()
    dst_full = normalize_drive_subpath(args.dst_gdrive, args.remote)

    # 1. Compute exact source size & SHA-256 on remote host
    meta_res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", args.host, build_ssh_stat_sha_cmd(args.src_4090)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=60,
    )
    lines = [ln.strip() for ln in meta_res.stdout.splitlines() if ln.strip()]
    src_bytes = int(lines[0])
    src_sha256 = lines[1].split()[0].lower()

    mac_free_before = shutil.disk_usage("/").free
    t0 = time.perf_counter()

    ssh_proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", args.host, build_ssh_cat_cmd(args.src_4090)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    rc_proc = subprocess.Popen(
        [
            rclone, "rcat",
            "--size", str(src_bytes),
            "--drive-chunk-size", "32M",
            "--retries", "5",
            "--low-level-retries", "10",
            "--contimeout", "30s",
            "--timeout", f"{int(args.timeout)}s",
            dst_full,
        ],
        stdin=ssh_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert ssh_proc.stdout is not None
    ssh_proc.stdout.close()  # Allow ssh_proc to receive SIGPIPE if rclone exits early

    try:
        _rc_out, rc_err = rc_proc.communicate(timeout=args.timeout)
        _ssh_out, ssh_err = ssh_proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        rc_proc.kill()
        ssh_proc.kill()
        rc_proc.wait(timeout=5)
        ssh_proc.wait(timeout=5)
        raise TimeoutError(f"CIRCUIT BREAKER TRIPPED: stream-to-gdrive exceeded {args.timeout}s")

    elapsed = max(time.perf_counter() - t0, 1e-6)
    mac_free_after = shutil.disk_usage("/").free

    if ssh_proc.returncode != 0 or rc_proc.returncode != 0:
        raise RuntimeError(
            f"stream-to-gdrive failed: ssh_rc={ssh_proc.returncode} ({ssh_err.decode(errors='ignore')[-400:]}), "
            f"rclone_rc={rc_proc.returncode} ({rc_err.decode(errors='ignore')[-600:]})"
        )

    # Verify remote byte size via rclone size --json
    sz_res = subprocess.run([rclone, "size", "--json", dst_full], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
    remote_bytes = json.loads(sz_res.stdout).get("bytes") if sz_res.returncode == 0 else None
    if remote_bytes != src_bytes:
        raise RuntimeError(f"Remote size mismatch after stream-to-gdrive: got {remote_bytes}, expected {src_bytes}")

    payload = {
        "status": "PASS",
        "direction": f"{args.host} -> RAM pipe -> gdrive",
        "src_4090": args.src_4090,
        "dst_gdrive": dst_full,
        "bytes": src_bytes,
        "mib": round(src_bytes / (1024.0 ** 2), 3),
        "src_sha256": src_sha256,
        "remote_size_verified": True,
        "elapsed_s": round(elapsed, 3),
        "throughput_mib_s": round((src_bytes / (1024.0 ** 2)) / elapsed, 3),
        "mac_temp_files_written_bytes": 0,
        "mac_root_free_delta_mib": round((mac_free_after - mac_free_before) / (1024.0 ** 2), 2),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_stream_to_4090(args: argparse.Namespace) -> int:
    """Zero-local-disk streaming bridge: rclone cat gdrive:Embodied_AI_Cloud/<src> | ssh <host> 'cat > <dst>'."""
    rclone = get_rclone_bin()
    src_full = normalize_drive_subpath(args.src_gdrive, args.remote)
    dst_parent = str(Path(args.dst_4090).parent)
    dst_part = f"{args.dst_4090}.part.{os.getpid()}"

    mac_free_before = shutil.disk_usage("/").free
    t0 = time.perf_counter()

    import threading

    rc_proc = subprocess.Popen(
        [
            rclone, "cat",
            "--buffer-size", "32M",
            "--retries", "6",
            "--low-level-retries", "15",
            "--retries-sleep", "4s",
            "--drive-pacer-min-sleep", "200ms",
            "--contimeout", "30s",
            "--timeout", f"{int(args.timeout)}s",
            src_full,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    rc_err_chunks: List[bytes] = []

    def _drain_rc_err() -> None:
        assert rc_proc.stderr is not None
        for chunk in iter(lambda: rc_proc.stderr.read(4096), b""):
            rc_err_chunks.append(chunk)

    t_err = threading.Thread(target=_drain_rc_err, daemon=True)
    t_err.start()
    remote_cmd = build_ssh_recv_cmd(dst_parent, dst_part)
    ssh_proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", args.host, remote_cmd],
        stdin=rc_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert rc_proc.stdout is not None
    rc_proc.stdout.close()

    try:
        ssh_out, ssh_err = ssh_proc.communicate(timeout=args.timeout)
        rc_proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        ssh_proc.kill()
        rc_proc.kill()
        ssh_proc.wait(timeout=5)
        rc_proc.wait(timeout=5)
        t_err.join(timeout=2)
        rc_err_txt = b"".join(rc_err_chunks).decode(errors="ignore")[-400:]
        subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, build_ssh_rm_cmd(dst_part)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        raise TimeoutError(f"CIRCUIT BREAKER TRIPPED: stream-to-4090 exceeded {args.timeout}s ({rc_err_txt})")

    t_err.join(timeout=5)
    rc_err = b"".join(rc_err_chunks)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    mac_free_after = shutil.disk_usage("/").free

    if rc_proc.returncode != 0 or ssh_proc.returncode != 0:
        subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, build_ssh_rm_cmd(dst_part)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        raise RuntimeError(
            f"stream-to-4090 failed: rclone_rc={rc_proc.returncode} ({rc_err.decode(errors='ignore')[-600:]}), "
            f"ssh_rc={ssh_proc.returncode} ({ssh_err.decode(errors='ignore')[-400:]})"
        )

    lines = [ln.strip() for ln in ssh_out.decode("utf-8").splitlines() if ln.strip()]
    dst_bytes = int(lines[0])
    dst_sha256 = lines[1].split()[0].lower()

    if args.expected_sha256:
        exp = args.expected_sha256.strip().lower()
        if dst_sha256 != exp:
            subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, build_ssh_rm_cmd(dst_part)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            raise ValueError(f"SHA-256 MISMATCH on stream-to-4090: got {dst_sha256}, expected {exp}")

    # Atomic promote on remote host ONLY after both rclone_rc==0 and SHA-256 match!
    mv_res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", args.host, build_ssh_mv_cmd(dst_part, args.dst_4090)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=20,
    )
    if mv_res.returncode != 0:
        raise RuntimeError(f"Atomic promote failed on {args.host}: {mv_res.stderr}")

    payload = {
        "status": "PASS",
        "direction": f"gdrive -> RAM pipe -> {args.host}",
        "src_gdrive": src_full,
        "dst_4090": args.dst_4090,
        "bytes": dst_bytes,
        "mib": round(dst_bytes / (1024.0 ** 2), 3),
        "dst_sha256": dst_sha256,
        "sha256_verified": bool(args.expected_sha256),
        "elapsed_s": round(elapsed, 3),
        "throughput_mib_s": round((dst_bytes / (1024.0 ** 2)) / elapsed, 3),
        "mac_temp_files_written_bytes": 0,
        "mac_root_free_delta_mib": round((mac_free_after - mac_free_before) / (1024.0 ** 2), 2),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Embodied AI headless Colab CLI + gdrive:Embodied_AI_Cloud control plane.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up", help="Provision Colab session (shared quota.lock) & inject /dev/shm/rclone.conf")
    p_up.add_argument("-s", "--session", required=True)
    p_up.add_argument("--gpu", default="A100", help="Primary GPU type (default: A100)")
    p_up.add_argument("--fallback-gpu", default="L4", help="Fallback GPU if primary unavailable (default: L4; pass '' to disable)")
    p_up.add_argument("--high-mem", action="store_true")
    p_up.add_argument("--allow-dual-tier", action="store_true", help="Allow 1 heavy (A100/H100) + 1 light (L4/T4) embodied GPU when no external GPU sessions are active")
    p_up.add_argument("--cu-budget", type=float, default=DEFAULT_CU_BUDGET)
    p_up.add_argument("--campaign", default="embodied_g05")
    p_up.add_argument("--remote", default=DEFAULT_DRIVE_REMOTE)
    p_up.add_argument("--rclone-conf", default="~/.config/rclone/rclone.conf")

    p_sync = sub.add_parser("sync", help="Sync clean control/trainer code to Colab VM with SHA-256 verification")
    p_sync.add_argument("-s", "--session", required=True)
    p_sync.add_argument("--remote-root", default=DEFAULT_REMOTE_WORKSPACE)

    p_run = sub.add_parser("run", help="Run blocking IPython kernel job via colab_embodied_runner.py + auto unassign")
    p_run.add_argument("-s", "--session", required=True)
    p_run.add_argument("--job-json", required=True)
    p_run.add_argument("--remote", default=DEFAULT_DRIVE_REMOTE)
    p_run.add_argument("--remote-root", default=DEFAULT_REMOTE_WORKSPACE)
    p_run.add_argument("--cu-budget", type=float, default=DEFAULT_CU_BUDGET)
    p_run.add_argument("--cu-rate", type=float, default=None)
    p_run.add_argument("--idle-timeout", type=float, default=600.0)

    p_stop = sub.add_parser("stop", help="Stop Colab session and release shared quota.lock slot")
    p_stop.add_argument("-s", "--session", required=True)
    p_stop.add_argument("--force", action="store_true")

    sub.add_parser("status", help="Show Colab sessions, CU balance, and shared quota.lock state")

    p_s2g = sub.add_parser("stream-to-gdrive", help="Zero-local-disk streaming pipe: remote host -> gdrive:Embodied_AI_Cloud/")
    p_s2g.add_argument("--src-4090", required=True)
    p_s2g.add_argument("--dst-gdrive", required=True)
    p_s2g.add_argument("--host", default=DEFAULT_SSH_HOST)
    p_s2g.add_argument("--remote", default=DEFAULT_DRIVE_REMOTE)
    p_s2g.add_argument("--timeout", type=float, default=300.0)

    p_s24 = sub.add_parser("stream-to-4090", help="Zero-local-disk streaming pipe: gdrive:Embodied_AI_Cloud/ -> remote host")
    p_s24.add_argument("--src-gdrive", required=True)
    p_s24.add_argument("--dst-4090", required=True)
    p_s24.add_argument("--host", default=DEFAULT_SSH_HOST)
    p_s24.add_argument("--remote", default=DEFAULT_DRIVE_REMOTE)
    p_s24.add_argument("--expected-sha256", default=None)
    p_s24.add_argument("--timeout", type=float, default=300.0)

    args = p.parse_args()
    try:
        dispatch = {
            "up": cmd_up,
            "sync": cmd_sync,
            "run": cmd_run,
            "stop": cmd_stop,
            "status": cmd_status,
            "stream-to-gdrive": cmd_stream_to_gdrive,
            "stream-to-4090": cmd_stream_to_4090,
        }
        return dispatch[args.cmd](args)
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
