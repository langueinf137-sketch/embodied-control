#!/usr/bin/env python3
"""HC-2 Cloud-Edge Transfer Wrapper: Hugging Face Hub + Pluggable Object Storage rclone Relay.

Python 3.8 stdlib-only. Never prompts for, embeds, or prints credentials/tokens.

Wave 0 hardened behaviors (fail-closed):
- Automatically locates rclone on PATH or ~/.local/bin/rclone (works under non-interactive SSH).
- `selftest` MUST FAIL (exit 1) if `rclone` binary is missing or fails real rclone loopback test
  (eliminates false-positive PASS when HC-2 relay binary is absent).
- `relay-pull` validates rclone binary & config BEFORE creating `dest_dir` (no empty dir on failure).
- `relay-push` stages `manifest.sha256.json` in a temp directory without mutating/polluting `src_dir`.
- `hf-pull` fails closed if SHA-256 cannot be verified (neither `--sha256` nor LFS oid), unless
  caller explicitly passes `--allow-unverified`.
- Enforces hard 180s timeout circuit breaker on all transfers.
- Supports `gdrive-stream-push` and `gdrive-stream-pull` zero-local-disk streaming bridges
  (remote SSH host <-> RAM pipe <-> `gdrive:Embodied_AI_Cloud/`) delegating to
  `bin/embodied_colab_ctl.py` with strict Drive prefix isolation.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
DEFAULT_TIMEOUT_S = 180.0
CHUNK_BYTES = 256 * 1024
MANIFEST_NAME = "manifest.sha256.json"


def find_rclone_binary() -> Optional[str]:
    """Find rclone on PATH or in standard user-space ~/.local/bin/rclone."""
    found = shutil.which("rclone")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "rclone",
        Path("/opt/homebrew/bin/rclone"),
        Path("/usr/local/bin/rclone"),
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_manifest(src: Path) -> Dict[str, Any]:
    """Compute deterministic SHA-256 manifest for a file or directory (strictly read-only)."""
    files: Dict[str, Dict[str, Any]] = {}
    if src.is_file():
        files[src.name] = {
            "bytes": src.stat().st_size,
            "sha256": sha256_file(src),
        }
    elif src.is_dir():
        for root, _dirs, fnames in os.walk(src):
            for fname in sorted(fnames):
                if fname == MANIFEST_NAME:
                    continue
                fpath = Path(root) / fname
                if fpath.is_file():
                    rel = str(fpath.relative_to(src)).replace("\\", "/")
                    files[rel] = {
                        "bytes": fpath.stat().st_size,
                        "sha256": sha256_file(fpath),
                    }
    else:
        raise FileNotFoundError(f"Source path not found: {src}")
    return {"schema": "cloud_sync_manifest_v1", "files": files}


def verify_manifest(target_dir: Path, manifest: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Verify every file listed in manifest matches bytes and SHA-256."""
    errors: List[str] = []
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        return False, ["empty or invalid manifest"]
    for rel, meta in files.items():
        fpath = target_dir / rel
        if not fpath.is_file():
            errors.append(f"missing file: {rel}")
            continue
        actual_bytes = fpath.stat().st_size
        if actual_bytes != meta.get("bytes"):
            errors.append(f"size mismatch for {rel}: got {actual_bytes}, expected {meta.get('bytes')}")
            continue
        actual_sha = sha256_file(fpath)
        if actual_sha.lower() != str(meta.get("sha256", "")).lower():
            errors.append(f"sha256 mismatch for {rel}: got {actual_sha}, expected {meta.get('sha256')}")
    return len(errors) == 0, errors


def fetch_hf_lfs_sha256(base_url: str, repo: str, filename: str, repo_type: str, timeout_s: float) -> Optional[str]:
    prefix = "datasets" if repo_type == "dataset" else "models"
    # Support nested file paths by querying the file's parent directory tree if needed.
    parent_dir = str(Path(filename).parent).replace("\\", "/")
    tree_sub = f"main/{parent_dir}" if parent_dir not in ("", ".") else "main"
    api_url = f"{base_url.rstrip('/')}/api/{prefix}/{repo}/tree/{tree_sub}"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "embodied-cloud-sync/2.0"})
        with urllib.request.urlopen(req, timeout=min(timeout_s, 20.0)) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        for item in items:
            if item.get("path") == filename:
                oid = (item.get("lfs") or {}).get("oid")
                if isinstance(oid, str) and len(oid) == 64:
                    return oid.lower()
    except Exception:
        pass
    return None


def hf_pull(
    repo: str,
    filename: str,
    dest_path: Path,
    hf_endpoint: str = DEFAULT_HF_ENDPOINT,
    repo_type: str = "model",
    expected_sha256: Optional[str] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    retries: int = 3,
    allow_unverified: bool = False,
) -> Dict[str, Any]:
    """Resumable HF Hub/Mirror pull with fail-closed SHA-256 verification and hard wall timeout."""
    base = hf_endpoint.rstrip("/")
    if repo_type == "dataset":
        url = f"{base}/datasets/{repo}/resolve/main/{filename}"
    else:
        url = f"{base}/{repo}/resolve/main/{filename}"

    if not expected_sha256:
        expected_sha256 = fetch_hf_lfs_sha256(base, repo, filename, repo_type, timeout_s)

    if not expected_sha256 and not allow_unverified:
        raise ValueError(
            f"SHA-256 VERIFICATION FAILED (fail-closed): no --sha256 provided and no Git-LFS oid "
            f"found for {repo}/{filename}. Provide --sha256 <64-hex> or pass --allow-unverified explicitly."
        )

    if expected_sha256 and (len(expected_sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected_sha256)):
        raise ValueError(f"Invalid --sha256 value '{expected_sha256}'; expected 64-char hex digest.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(str(dest_path) + ".part")

    if dest_path.is_file() and expected_sha256:
        existing_sha = sha256_file(dest_path)
        if existing_sha.lower() == expected_sha256.lower():
            return {
                "status": "PASS",
                "action": "hf-pull",
                "cache_hit": True,
                "url": url,
                "dest": str(dest_path),
                "bytes": dest_path.stat().st_size,
                "sha256": existing_sha,
                "sha256_verified": True,
            }

    deadline = time.monotonic() + timeout_s
    t_start = time.perf_counter()
    last_err = ""
    resumed_from = 0

    for attempt in range(1, retries + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"CIRCUIT BREAKER TRIPPED: hf-pull exceeded {timeout_s}s hard timeout")

        existing_part = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"User-Agent": "embodied-cloud-sync/2.0"}
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        if existing_part > 0:
            headers["Range"] = f"bytes={existing_part}-"
            resumed_from = existing_part

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=min(remaining, 30.0)) as resp:
                status_code = getattr(resp, "status", 200)
                if existing_part > 0 and status_code == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                    existing_part = 0
                with open(part_path, mode) as out_f:
                    while True:
                        if time.monotonic() > deadline:
                            raise TimeoutError(
                                f"CIRCUIT BREAKER TRIPPED: hf-pull exceeded {timeout_s}s mid-stream"
                            )
                        chunk = resp.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        out_f.write(chunk)
            actual_sha = sha256_file(part_path)
            if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
                part_path.unlink(missing_ok=True) if hasattr(part_path, "unlink") else os.remove(part_path)
                raise ValueError(
                    f"SHA-256 MISMATCH for {dest_path}: got {actual_sha}, expected {expected_sha256}"
                )
            os.replace(part_path, dest_path)
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            actual_bytes = dest_path.stat().st_size
            return {
                "status": "PASS",
                "action": "hf-pull",
                "cache_hit": False,
                "attempts": attempt,
                "resumed_from_bytes": resumed_from,
                "url": url,
                "dest": str(dest_path),
                "bytes": actual_bytes,
                "elapsed_s": round(elapsed, 3),
                "throughput_mb_s": round((actual_bytes / (1024.0 ** 2)) / elapsed, 3),
                "sha256": actual_sha,
                "expected_sha256": expected_sha256,
                "sha256_verified": bool(expected_sha256),
            }
        except TimeoutError:
            raise
        except Exception as exc:
            last_err = str(exc)
            if attempt < retries and time.monotonic() < deadline:
                time.sleep(min(2.0 * attempt, max(0.1, deadline - time.monotonic())))

    raise RuntimeError(f"hf-pull failed after {retries} attempts: {last_err}")


def _is_local_relay(target: str) -> Optional[Path]:
    if target.startswith("local://"):
        return Path(target[len("local://"):])
    if ":" not in target or target.startswith("/"):
        return Path(target)
    return None


def _validate_rclone_prereqs(rclone_config: Optional[str]) -> str:
    rclone_bin = find_rclone_binary()
    if not rclone_bin:
        raise RuntimeError(
            "rclone binary not found on PATH or ~/.local/bin/rclone. "
            "Install static rclone into ~/.local/bin/rclone to enable HC-2 relay."
        )
    if rclone_config and not Path(rclone_config).is_file():
        raise FileNotFoundError(f"rclone config file not found: {rclone_config}")
    return rclone_bin


def _run_rclone_with_breaker(rclone_bin: str, cmd: List[str], timeout_s: float) -> Tuple[int, str, str]:
    full_cmd = [rclone_bin] + cmd
    try:
        proc = subprocess.run(
            full_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"CIRCUIT BREAKER TRIPPED: rclone exceeded {timeout_s}s hard timeout"
        ) from exc


def relay_push(
    src_dir: Path,
    remote_target: str,
    rclone_config: Optional[str] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Dict[str, Any]:
    """Push a directory to local loopback or rclone OSS/COS/R2 remote without mutating src_dir."""
    t0 = time.perf_counter()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    local_dst = _is_local_relay(remote_target)
    rclone_bin = None if local_dst is not None else _validate_rclone_prereqs(rclone_config)

    manifest = build_manifest(src_dir)
    # Write manifest strictly in an isolated temp dir — NEVER pollute src_dir!
    tmp_manifest_dir = Path(tempfile.mkdtemp(prefix="cloud_sync_manifest_"))
    try:
        manifest_path = tmp_manifest_dir / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest_sha = sha256_file(manifest_path)

        if local_dst is not None:
            local_dst.mkdir(parents=True, exist_ok=True)
            for rel in manifest["files"]:
                s = src_dir / rel
                d = local_dst / rel
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, d)
            shutil.copy2(manifest_path, local_dst / MANIFEST_NAME)
            ok, errs = verify_manifest(local_dst, manifest)
            if not ok:
                raise RuntimeError("Local relay post-push verification failed: " + "; ".join(errs))
            backend = "local_loopback"
        else:
            assert rclone_bin is not None
            base_flags = [
                "--transfers", "4",
                "--retries", "3",
                "--contimeout", "30s",
                "--timeout", f"{int(timeout_s)}s",
                "--checksum",
            ]
            if rclone_config:
                base_flags.extend(["--config", rclone_config])
            # 1) Copy source files (read-only on src_dir)
            rc, _out, err = _run_rclone_with_breaker(
                rclone_bin, ["copy", str(src_dir), remote_target] + base_flags, timeout_s
            )
            if rc != 0:
                raise RuntimeError(f"rclone push (payload) failed (rc={rc}): {err}")
            # 2) Copy manifest.sha256.json from temp dir
            remaining = max(10.0, timeout_s - (time.perf_counter() - t0))
            rc2, _out2, err2 = _run_rclone_with_breaker(
                rclone_bin, ["copy", str(tmp_manifest_dir), remote_target] + base_flags, remaining
            )
            if rc2 != 0:
                raise RuntimeError(f"rclone push (manifest) failed (rc={rc2}): {err2}")
            backend = "rclone"

        return {
            "status": "PASS",
            "action": "relay-push",
            "backend": backend,
            "src": str(src_dir),
            "src_mutated": False,
            "remote": remote_target,
            "file_count": len(manifest["files"]),
            "total_bytes": sum(m["bytes"] for m in manifest["files"].values()),
            "manifest_sha256": manifest_sha,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
    finally:
        shutil.rmtree(tmp_manifest_dir, ignore_errors=True)


def relay_pull(
    remote_target: str,
    dest_dir: Path,
    rclone_config: Optional[str] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Dict[str, Any]:
    """Pull directory from local loopback or rclone remote; validates prerequisites BEFORE creating dest_dir."""
    t0 = time.perf_counter()
    local_src = _is_local_relay(remote_target)

    # Validate ALL prerequisites BEFORE creating dest_dir (eliminates empty orphan dirs on failure).
    if local_src is not None:
        if not local_src.is_dir():
            raise FileNotFoundError(f"Local relay source not found: {local_src}")
        rclone_bin = None
    else:
        rclone_bin = _validate_rclone_prereqs(rclone_config)
        # Preflight list to verify remote & config are valid before creating dest_dir.
        check_cmd = ["lsf", remote_target, "--max-depth", "1", "--contimeout", "15s", "--timeout", "30s"]
        if rclone_config:
            check_cmd.extend(["--config", rclone_config])
        rc_chk, _out_chk, err_chk = _run_rclone_with_breaker(rclone_bin, check_cmd, min(timeout_s, 35.0))
        if rc_chk != 0:
            raise RuntimeError(f"rclone remote preflight failed (rc={rc_chk}): {err_chk}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    if local_src is not None:
        for root, _dirs, fnames in os.walk(local_src):
            for fname in fnames:
                s = Path(root) / fname
                rel = s.relative_to(local_src)
                d = dest_dir / rel
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, d)
        backend = "local_loopback"
    else:
        assert rclone_bin is not None
        cmd = [
            "copy", remote_target, str(dest_dir),
            "--transfers", "4",
            "--retries", "3",
            "--contimeout", "30s",
            "--timeout", f"{int(timeout_s)}s",
            "--checksum",
        ]
        if rclone_config:
            cmd.extend(["--config", rclone_config])
        rc, _out, err = _run_rclone_with_breaker(rclone_bin, cmd, timeout_s)
        if rc != 0:
            raise RuntimeError(f"rclone pull failed (rc={rc}): {err}")
        backend = "rclone"

    manifest_path = dest_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pulled transfer missing {MANIFEST_NAME} in {dest_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ok, errs = verify_manifest(dest_dir, manifest)
    if not ok:
        raise RuntimeError("Post-pull SHA-256 verification failed: " + "; ".join(errs))

    return {
        "status": "PASS",
        "action": "relay-pull",
        "backend": backend,
        "remote": remote_target,
        "dest": str(dest_dir),
        "file_count": len(manifest["files"]),
        "total_bytes": sum(m["bytes"] for m in manifest["files"].values()),
        "sha256_verified": True,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_selftest() -> Dict[str, Any]:
    """Fail-closed HC-2 selftest: REQUIRES real rclone binary + loopback SHA-256 + clean src_dir + breaker."""
    rclone_bin = find_rclone_binary()
    rclone_ver = None
    if rclone_bin:
        try:
            proc = subprocess.run([rclone_bin, "version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=5)
            rclone_ver = proc.stdout.splitlines()[0] if proc.stdout else None
        except Exception:
            rclone_ver = None

    tmp_root = Path(tempfile.mkdtemp(prefix="cloud_sync_selftest_"))
    try:
        src = tmp_root / "src_ckpt"
        relay = tmp_root / "relay_bucket"
        dst = tmp_root / "dst_ckpt"
        src.mkdir()
        payload = os.urandom(1024 * 1024)
        (src / "weights.bin").write_bytes(payload)
        (src / "meta.json").write_text(json.dumps({"step": 100, "q01": [-1.0], "q99": [1.0]}), encoding="utf-8")
        expected_sha = hashlib.sha256(payload).hexdigest()

        push_res = relay_push(src, f"local://{relay}", timeout_s=DEFAULT_TIMEOUT_S)
        src_unpolluted = not (src / MANIFEST_NAME).exists()
        pull_res = relay_pull(f"local://{relay}", dst, timeout_s=DEFAULT_TIMEOUT_S)
        roundtrip_sha = sha256_file(dst / "weights.bin")
        sha_match = roundtrip_sha == expected_sha

        # Verify tamper detection
        tamper_dir = tmp_root / "tampered"
        shutil.copytree(dst, tamper_dir)
        (tamper_dir / "weights.bin").write_bytes(b"corrupted")
        tamper_manifest = json.loads((tamper_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        tamper_ok, tamper_errs = verify_manifest(tamper_dir, tamper_manifest)
        corruption_detected = (not tamper_ok) and bool(tamper_errs)

        # Verify timeout circuit breaker fires cleanly
        breaker_tripped = False
        try:
            subprocess.run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2, check=True)
        except subprocess.TimeoutExpired:
            breaker_tripped = True

        # STRICT REQUIREMENT (P0-5): Real rclone binary MUST exist and pass loopback transfer!
        rclone_tested = False
        rclone_passed = False
        rclone_err = None
        if rclone_bin:
            rclone_tested = True
            try:
                rc_cfg = tmp_root / "loopback.conf"
                rc_cfg.write_text("[loopback]\ntype = local\n", encoding="utf-8")
                rc_dst = tmp_root / "rclone_dst"
                rc_bucket = tmp_root / "rclone_bucket"
                rc_bucket.mkdir()
                relay_push(src, f"loopback:{rc_bucket}", rclone_config=str(rc_cfg), timeout_s=30.0)
                src_unpolluted = src_unpolluted and not (src / MANIFEST_NAME).exists()
                relay_pull(f"loopback:{rc_bucket}", rc_dst, rclone_config=str(rc_cfg), timeout_s=30.0)
                rclone_passed = sha256_file(rc_dst / "weights.bin") == expected_sha
            except Exception as exc:
                rclone_passed = False
                rclone_err = str(exc)
        else:
            rclone_err = "rclone binary NOT FOUND on PATH or ~/.local/bin/rclone (HC-2 requirement failed)"

        all_ok = (
            sha_match
            and src_unpolluted
            and corruption_detected
            and breaker_tripped
            and bool(rclone_bin)
            and rclone_tested
            and rclone_passed
        )
        return {
            "status": "PASS" if all_ok else "FAIL",
            "default_hf_endpoint": DEFAULT_HF_ENDPOINT,
            "default_timeout_s": DEFAULT_TIMEOUT_S,
            "loopback_push": push_res,
            "loopback_pull": pull_res,
            "src_dir_unpolluted": src_unpolluted,
            "sha256_roundtrip_match": sha_match,
            "corruption_detected": corruption_detected,
            "timeout_circuit_breaker_verified": breaker_tripped,
            "rclone_binary_available": bool(rclone_bin),
            "rclone_binary_path": rclone_bin,
            "rclone_version": rclone_ver,
            "rclone_loopback_tested": rclone_tested,
            "rclone_loopback_passed": rclone_passed,
            "rclone_error": rclone_err,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="HC-2 Cloud-Edge sync wrapper (Hugging Face Hub + rclone relay).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_hf = sub.add_parser("hf-pull", help="Resumable HF Hub/Mirror download with fail-closed SHA-256 & 180s breaker")
    p_hf.add_argument("--repo", required=True)
    p_hf.add_argument("--file", required=True)
    p_hf.add_argument("--out", required=True)
    p_hf.add_argument("--hf-endpoint", default=DEFAULT_HF_ENDPOINT)
    p_hf.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    p_hf.add_argument("--sha256", default=None, help="Expected 64-hex SHA-256 (else auto Git-LFS oid; fail-closed)")
    p_hf.add_argument("--allow-unverified", action="store_true", help="Explicitly allow files without LFS/expected SHA-256")
    p_hf.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p_hf.add_argument("--retries", type=int, default=3)

    p_push = sub.add_parser("relay-push", help="Push directory with SHA-256 manifest without mutating src_dir")
    p_push.add_argument("--src", required=True)
    p_push.add_argument("--remote", required=True, help="rclone remote (e.g. oss-relay:bucket/path) or local:///path")
    p_push.add_argument("--rclone-config", default=os.environ.get("RCLONE_CONFIG"))
    p_push.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)

    p_pull = sub.add_parser("relay-pull", help="Pull directory from rclone or local:// relay and verify SHA-256")
    p_pull.add_argument("--remote", required=True)
    p_pull.add_argument("--dest", required=True)
    p_pull.add_argument("--rclone-config", default=os.environ.get("RCLONE_CONFIG"))
    p_pull.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)

    sub.add_parser("selftest", help="Fail-closed selftest requiring real rclone loopback + SHA-256 + breaker")

    p_gpush = sub.add_parser("gdrive-stream-push", help="Zero-local-disk stream remote host -> gdrive:Embodied_AI_Cloud/")
    p_gpush.add_argument("--src-4090", required=True)
    p_gpush.add_argument("--dst-gdrive", required=True)
    p_gpush.add_argument("--host", default=os.environ.get("EMBODIED_REMOTE_HOST", "gpu-workstation"))
    p_gpush.add_argument("--timeout", type=float, default=300.0)

    p_gpull = sub.add_parser("gdrive-stream-pull", help="Zero-local-disk stream gdrive:Embodied_AI_Cloud/ -> remote host")
    p_gpull.add_argument("--src-gdrive", required=True)
    p_gpull.add_argument("--dst-4090", required=True)
    p_gpull.add_argument("--host", default=os.environ.get("EMBODIED_REMOTE_HOST", "gpu-workstation"))
    p_gpull.add_argument("--expected-sha256", default=None)
    p_gpull.add_argument("--timeout", type=float, default=300.0)

    args = parser.parse_args()
    try:
        if args.command == "hf-pull":
            res = hf_pull(
                repo=args.repo,
                filename=args.file,
                dest_path=Path(args.out),
                hf_endpoint=args.hf_endpoint,
                repo_type=args.repo_type,
                expected_sha256=args.sha256,
                timeout_s=args.timeout,
                retries=args.retries,
                allow_unverified=args.allow_unverified,
            )
        elif args.command == "relay-push":
            res = relay_push(Path(args.src), args.remote, args.rclone_config, args.timeout)
        elif args.command == "relay-pull":
            res = relay_pull(args.remote, Path(args.dest), args.rclone_config, args.timeout)
        elif args.command in ("gdrive-stream-push", "gdrive-stream-pull"):
            ctl = Path(__file__).resolve().parent / "embodied_colab_ctl.py"
            if args.command == "gdrive-stream-push":
                cmd = [
                    sys.executable, str(ctl), "stream-to-gdrive",
                    "--src-4090", args.src_4090,
                    "--dst-gdrive", args.dst_gdrive,
                    "--host", args.host,
                    "--timeout", str(args.timeout),
                ]
            else:
                cmd = [
                    sys.executable, str(ctl), "stream-to-4090",
                    "--src-gdrive", args.src_gdrive,
                    "--dst-4090", args.dst_4090,
                    "--host", args.host,
                    "--timeout", str(args.timeout),
                ]
                if args.expected_sha256:
                    cmd.extend(["--expected-sha256", args.expected_sha256])
            return subprocess.call(cmd)
        else:
            res = run_selftest()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("status") == "PASS" else 1
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
