#!/usr/bin/env python3
"""Pull verified Apache-2.0 pretrained `lerobot/smolvla_base` + SmolVLM2 processor/config via Hugging Face Hub."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ.setdefault("HF_HOME", "/scratch/embodied/hf_cache")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import snapshot_download

SMOLVLA_REPO = "lerobot/smolvla_base"
SMOLVLA_REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
EXPECTED_WEIGHTS_SHA256 = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"

SMOLVLM2_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SMOLVLM2_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pull_with_retries(repo_id: str, revision: str, local_dir: Path, ignore_patterns=None, max_tries: int = 5) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(1, max_tries + 1):
        try:
            t0 = time.time()
            print(f"[pull_smolvla] ({attempt}/{max_tries}) Downloading {repo_id}@{revision[:10]} -> {local_dir}", flush=True)
            out = snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=str(local_dir),
                ignore_patterns=ignore_patterns,
            )
            print(f"[pull_smolvla] Downloaded {repo_id} in {time.time() - t0:.1f}s", flush=True)
            return Path(out)
        except Exception as exc:
            last_err = exc
            print(f"[pull_smolvla] Attempt {attempt} failed: {exc!r}; retrying in 5s...", flush=True)
            time.sleep(5)
    raise RuntimeError(f"Failed downloading {repo_id} after {max_tries} attempts: {last_err}")


def main() -> int:
    models_root = Path("/scratch/embodied/hf_cache/models")
    smolvla_dir = pull_with_retries(SMOLVLA_REPO, SMOLVLA_REV, models_root / "smolvla_base")
    weights_file = smolvla_dir / "model.safetensors"
    actual_sha = sha256_file(weights_file)
    size_mib = weights_file.stat().st_size / (1024.0 ** 2)
    print(f"[pull_smolvla] model.safetensors size={size_mib:.2f} MiB sha256={actual_sha}", flush=True)
    if actual_sha != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError(f"SHA-256 mismatch! expected={EXPECTED_WEIGHTS_SHA256} actual={actual_sha}")

    smolvlm2_dir = pull_with_retries(
        SMOLVLM2_REPO,
        SMOLVLM2_REV,
        models_root / "smolvlm2_cfg",
        ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth", "*.msgpack", "*.h5", "onnx/*"],
    )

    manifest = {
        "smolvla_repo": SMOLVLA_REPO,
        "smolvla_revision": SMOLVLA_REV,
        "smolvla_local_dir": str(smolvla_dir),
        "smolvla_weights_sha256": actual_sha,
        "smolvla_weights_bytes": weights_file.stat().st_size,
        "smolvla_license": "Apache-2.0",
        "smolvlm2_repo": SMOLVLM2_REPO,
        "smolvlm2_revision": SMOLVLM2_REV,
        "smolvlm2_local_dir": str(smolvlm2_dir),
        "smolvlm2_license": "Apache-2.0",
        "verified": True,
    }
    manifest_path = models_root / "smolvla_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[pull_smolvla] PASS: manifest written to {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
