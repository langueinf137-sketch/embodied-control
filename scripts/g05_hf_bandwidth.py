#!/usr/bin/env python3
"""G0-5 Download throughput & SHA-256 verification (Hugging Face Hub + optional configurable mirror).

Downloads a public binary weight file into a temporary directory, measures TTFB & MB/s,
verifies SHA-256 integrity across endpoints, and deletes temporary files immediately.
Python 3.8 stdlib-only.
"""

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

DEFAULT_REPO = "prajjwal1/bert-tiny"
DEFAULT_FILE = "pytorch_model.bin"


def fetch_expected_lfs_sha256(base_url: str, repo: str, filename: str, timeout_s: float) -> Optional[str]:
    """Query HF Hub tree API for the official Git-LFS SHA-256 oid."""
    api_url = f"{base_url.rstrip('/')}/api/models/{repo}/tree/main"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "embodied-phase0-g05-probe/1.0"})
        with urllib.request.urlopen(req, timeout=min(timeout_s, 20.0)) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        for item in items:
            if item.get("path") == filename:
                oid = item.get("lfs", {}).get("oid")
                if isinstance(oid, str) and len(oid) == 64:
                    return oid.lower()
    except Exception:
        pass
    return None


def probe_endpoint(name: str, base_url: str, repo: str, filename: str, timeout_s: float) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/{repo}/resolve/main/{filename}"
    tmp_dir = tempfile.mkdtemp(prefix="g05_hf_probe_")
    tmp_path = os.path.join(tmp_dir, "payload.bin")
    expected_oid = fetch_expected_lfs_sha256(base_url, repo, filename, timeout_s)
    t_start = time.perf_counter()
    ttfb_s = None
    total_bytes = 0
    sha256 = hashlib.sha256()
    linked_etag = None
    http_status = None

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "embodied-phase0-g05-probe/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            http_status = getattr(resp, "status", 200)
            linked_etag = resp.headers.get("X-Linked-Etag") or resp.headers.get("ETag")
            with open(tmp_path, "wb") as out_f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    if ttfb_s is None:
                        ttfb_s = time.perf_counter() - t_start
                    out_f.write(chunk)
                    sha256.update(chunk)
                    total_bytes += len(chunk)
        elapsed_s = time.perf_counter() - t_start
        transfer_s = max(elapsed_s - (ttfb_s or 0.0), 1e-6)
        mb = total_bytes / (1024.0 ** 2)
        mb_s = mb / elapsed_s if elapsed_s > 0 else 0.0
        transfer_mb_s = mb / transfer_s
        digest = sha256.hexdigest()
        lfs_sha_match = bool(expected_oid and digest.lower() == expected_oid.lower())
        return {
            "endpoint": name,
            "url": url,
            "ok": True,
            "http_status": http_status,
            "bytes": total_bytes,
            "mib": round(mb, 3),
            "ttfb_s": round(ttfb_s or 0.0, 3),
            "elapsed_s": round(elapsed_s, 3),
            "throughput_mb_s": round(mb_s, 3),
            "transfer_only_mb_s": round(transfer_mb_s, 3),
            "sha256": digest,
            "expected_lfs_sha256": expected_oid,
            "lfs_sha256_match": lfs_sha_match,
        }
    except Exception as exc:
        elapsed_s = time.perf_counter() - t_start
        return {
            "endpoint": name,
            "url": url,
            "ok": False,
            "elapsed_s": round(elapsed_s, 3),
            "error": str(exc),
            "bytes": total_bytes,
            "throughput_mb_s": 0.0,
            "sha256": None,
        }
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if os.path.isdir(tmp_dir):
                os.rmdir(tmp_dir)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--file", default=DEFAULT_FILE)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--mirror-url",
        default=os.environ.get("HF_MIRROR_ENDPOINT", ""),
        help="Optional secondary HF mirror base URL to benchmark alongside https://huggingface.co",
    )
    args = parser.parse_args()

    endpoints = [
        ("huggingface.co", "https://huggingface.co"),
    ]
    if args.mirror_url.strip():
        endpoints.append(("custom_mirror", args.mirror_url.strip().rstrip("/")))
    results: List[Dict[str, Any]] = []
    for name, base_url in endpoints:
        results.append(probe_endpoint(name, base_url, args.repo, args.file, args.timeout))

    ok_results = [r for r in results if r["ok"]]
    sha_set = {r["sha256"] for r in ok_results if r["sha256"]}
    cross_sha_consistent = len(sha_set) == 1 if len(ok_results) >= 2 else (len(sha_set) == 1)
    best = max(ok_results, key=lambda r: r["throughput_mb_s"]) if ok_results else None

    payload = {
        "status": "PASS" if (ok_results and cross_sha_consistent) else "FAIL",
        "repo": args.repo,
        "file": args.file,
        "cross_endpoint_sha256_consistent": cross_sha_consistent,
        "recommended_endpoint": best["endpoint"] if best else None,
        "recommended_hf_endpoint_env": (
            args.mirror_url.strip().rstrip("/")
            if best and best["endpoint"] == "custom_mirror"
            else "https://huggingface.co"
        ) if best else None,
        "results": results,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
