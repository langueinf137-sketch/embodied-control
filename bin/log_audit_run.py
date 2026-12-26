#!/usr/bin/env python3
"""Unified Phase 0-3 audit ledger CLI & library for /scratch/embodied/runs/embodied_runs.jsonl.

Python 3.8 stdlib-only. Safe across host (Py 3.8+) and all Docker/cloud containers.

Wave 0 hardened validation (P1-07):
- Automatically resolves git commit SHA from `.git`, `.embodied_commit_sha`, or `EMBODIED_COMMIT_SHA`.
- Strictly rejects `"unknown"`, `"legacy_unrecorded"`, or malformed commit SHAs on canonical v2 records.
- Strictly rejects empty `ckpt_sha256`, empty `metrics`, empty `upstream_commits`, and any
  non-64-hex-char SHA-256 digest on canonical v2 records.
- Preserves read-only backward compatibility for the 2 historical Phase 1 legacy rows (explicitly
  labeled `legacy_phase1_compat` and kept distinct from strict canonical v2 validation).
"""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_LEDGER_PATH = Path("/scratch/embodied/runs/embodied_runs.jsonl")
ALLOWED_LICENSE_TIERS = ("commercial_safe", "research_nc_only")
ALLOWED_GATE_STATUSES = ("PASS", "FAIL", "WARN", "DRY_RUN")
REQUIRED_FIELDS = (
    "timestamp_utc",
    "phase",
    "track",
    "stack",
    "license_tier",
    "commit_sha",
    "upstream_commits",
    "ckpt_sha256",
    "metrics",
    "gate_status",
)
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}(?:-dirty)?$")
DISALLOWED_COMMIT_SHAS = {"", "unknown", "none", "null", "legacy_unrecorded", "n/a"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_git_commit_sha() -> str:
    """Detect current embodied-control commit SHA from .git, .embodied_commit_sha, or env."""
    repo_root = Path(__file__).resolve().parent.parent
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out and GIT_SHA_RE.match(out):
            return out
    except Exception:
        pass

    sha_file = repo_root / ".embodied_commit_sha"
    if sha_file.is_file():
        val = sha_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        if val and GIT_SHA_RE.match(val):
            return val

    env_val = os.environ.get("EMBODIED_COMMIT_SHA", "").strip()
    if env_val and GIT_SHA_RE.match(env_val):
        return env_val
    return ""


def _parse_json_arg(raw: str, arg_name: str) -> Any:
    """Parse JSON from inline string or '@path/to/file.json'."""
    text = raw.strip()
    if text.startswith("@"):
        fpath = Path(text[1:])
        text = fpath.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for {arg_name}: {exc}") from exc


def _validate_sha256_field(ckpt: Any) -> List[str]:
    errs: List[str] = []
    if isinstance(ckpt, str):
        if not SHA256_HEX_RE.match(ckpt.strip()):
            errs.append(f"ckpt_sha256 string '{ckpt}' is not a valid 64-char hex SHA-256 digest")
    elif isinstance(ckpt, dict):
        if not ckpt:
            errs.append("ckpt_sha256 dict must be non-empty")
        else:
            for k, v in ckpt.items():
                if not isinstance(v, str) or not SHA256_HEX_RE.match(v.strip()):
                    errs.append(f"ckpt_sha256['{k}']='{v}' is not a valid 64-char hex SHA-256 digest")
    else:
        errs.append("ckpt_sha256 must be a 64-char hex string or non-empty dict of {name: sha256}")
    return errs


def validate_canonical_record(rec: Dict[str, Any], *, strict_v2: bool = True) -> Tuple[bool, List[str]]:
    """Validate audit record against unified Phase 2+ schema (strict_v2=True enforces Wave 0 hardening)."""
    errors: List[str] = []
    for key in REQUIRED_FIELDS:
        if key not in rec:
            errors.append(f"missing required field '{key}'")

    tier = rec.get("license_tier")
    if tier not in ALLOWED_LICENSE_TIERS:
        errors.append(f"invalid license_tier '{tier}'; must be one of {ALLOWED_LICENSE_TIERS}")

    gate = rec.get("gate_status")
    if gate not in ALLOWED_GATE_STATUSES:
        errors.append(f"invalid gate_status '{gate}'; must be one of {ALLOWED_GATE_STATUSES}")

    if strict_v2:
        commit_sha = str(rec.get("commit_sha") or "").strip()
        if commit_sha.lower() in DISALLOWED_COMMIT_SHAS or not GIT_SHA_RE.match(commit_sha):
            errors.append(
                f"invalid commit_sha '{commit_sha}'; must be a valid 7-40 hex git SHA (set EMBODIED_COMMIT_SHA or pass --commit-sha)"
            )

        upstream = rec.get("upstream_commits")
        if not isinstance(upstream, dict) or len(upstream) == 0:
            errors.append("upstream_commits must be a non-empty JSON object/dict")

        metrics = rec.get("metrics")
        if not isinstance(metrics, dict) or len(metrics) == 0:
            errors.append("metrics must be a non-empty JSON object/dict")

        errors.extend(_validate_sha256_field(rec.get("ckpt_sha256")))
    else:
        # Legacy Phase 1 rows: still validate SHA-256 digests and structural types
        if not isinstance(rec.get("upstream_commits"), dict):
            errors.append("upstream_commits must be a JSON object/dict")
        if not isinstance(rec.get("metrics"), dict) or len(rec.get("metrics", {})) == 0:
            errors.append("metrics must be a non-empty JSON object/dict")
        errors.extend(_validate_sha256_field(rec.get("ckpt_sha256")))

    return len(errors) == 0, errors


def normalize_record_readonly(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize either a canonical Phase 2+ row or a legacy Phase 1 row into unified view."""
    is_canonical = all(k in raw for k in REQUIRED_FIELDS)
    if is_canonical:
        out = dict(raw)
        out["_schema_origin"] = "canonical_v2"
        return out

    # Legacy Phase 1 backward-compatible mapping (read-only view; never alters file on disk)
    ts = raw.get("timestamp_utc") or raw.get("ts") or ""
    raw_phase = raw.get("phase")
    raw_track = raw.get("track")

    if raw_phase and not raw_track:
        phase = str(raw_phase)
        track = str(raw_phase)
    elif raw_track and not raw_phase:
        phase = "phase1" if str(raw_track).startswith("phase1") else "legacy"
        track = str(raw_track)
    else:
        phase = str(raw_phase or "legacy")
        track = str(raw_track or "legacy")

    combo = f"{phase} {track}".lower()
    if "stack_a" in combo:
        stack = "stack_a"
    elif "jepa" in combo or "lewm" in combo:
        stack = "jepa_lewm"
    elif "stack_b" in combo or "mjlab" in combo:
        stack = "stack_b"
    else:
        stack = str(raw.get("stack") or "unknown")

    upstream = raw.get("upstream_commits")
    if not isinstance(upstream, dict):
        upstream = {}

    ckpt_sha = raw.get("ckpt_sha256")
    if ckpt_sha is None:
        if isinstance(raw.get("checkpoints_sha256"), dict):
            ckpt_sha = raw["checkpoints_sha256"]
        elif isinstance(upstream, dict) and "policy_weights_sha256" in upstream:
            ckpt_sha = str(upstream["policy_weights_sha256"])
        else:
            ckpt_sha = {}

    if isinstance(raw.get("metrics"), dict):
        metrics = dict(raw["metrics"])
        if "gpu_vram_telemetry" in raw:
            metrics["gpu_vram_telemetry"] = raw["gpu_vram_telemetry"]
        if "task_id" in raw:
            metrics["task_id"] = raw["task_id"]
    else:
        known_meta = {
            "ts", "timestamp_utc", "phase", "track", "stack",
            "license_tier", "commit_sha", "upstream_commits",
            "checkpoints_sha256", "ckpt_sha256", "status", "gate_status",
        }
        metrics = {k: v for k, v in raw.items() if k not in known_meta}

    gate_status = raw.get("gate_status") or raw.get("status")
    if not gate_status:
        if raw.get("fork_rollback_exact_zero") is True and (
            isinstance(raw.get("host_vram_summary"), dict)
            and raw["host_vram_summary"].get("gpu0_safe_under_300mib") is True
        ):
            gate_status = "PASS"
        else:
            gate_status = "UNKNOWN"

    return {
        "timestamp_utc": ts,
        "phase": phase,
        "track": track,
        "stack": stack,
        "license_tier": raw.get("license_tier", "unknown"),
        "commit_sha": raw.get("commit_sha", "legacy_unrecorded"),
        "upstream_commits": upstream,
        "ckpt_sha256": ckpt_sha,
        "metrics": metrics,
        "gate_status": gate_status,
        "_schema_origin": "legacy_phase1_compat",
    }


def read_audit_records(ledger_path: Path = DEFAULT_LEDGER_PATH) -> List[Dict[str, Any]]:
    """Read and return normalized views of all JSONL rows (strictly read-only)."""
    if not ledger_path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with open(ledger_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{ledger_path}:{lineno}: malformed JSON ({exc})") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{ledger_path}:{lineno}: expected JSON object")
            norm = normalize_record_readonly(raw)
            norm["_line"] = lineno
            records.append(norm)
    return records


def build_canonical_record(
    *,
    phase: str,
    track: str,
    stack: str,
    license_tier: str,
    commit_sha: Optional[str],
    upstream_commits: Dict[str, Any],
    ckpt_sha256: Any,
    metrics: Dict[str, Any],
    gate_status: str,
    timestamp_utc: Optional[str] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_sha = (commit_sha or "").strip() or detect_git_commit_sha()
    rec: Dict[str, Any] = {
        "timestamp_utc": timestamp_utc or utc_now_iso(),
        "phase": phase,
        "track": track,
        "stack": stack,
        "license_tier": license_tier,
        "commit_sha": resolved_sha,
        "upstream_commits": upstream_commits,
        "ckpt_sha256": ckpt_sha256,
        "metrics": metrics,
        "gate_status": gate_status,
    }
    if notes:
        rec["notes"] = notes
    ok, errs = validate_canonical_record(rec, strict_v2=True)
    if not ok:
        raise ValueError("Schema validation failed: " + "; ".join(errs))
    return rec


def append_audit_record(
    record: Dict[str, Any],
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> Dict[str, Any]:
    """Validate and atomically append one canonical JSONL line using fcntl.flock."""
    ok, errs = validate_canonical_record(record, strict_v2=True)
    if not ok:
        raise ValueError("Refusing to append invalid audit record: " + "; ".join(errs))
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(ledger_path, "a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return record


def cmd_append(args: argparse.Namespace) -> int:
    upstream = _parse_json_arg(args.upstream_commits, "--upstream-commits") if args.upstream_commits else {}
    metrics = _parse_json_arg(args.metrics, "--metrics") if args.metrics else {}
    ckpt_val: Any = {}
    if args.ckpt_sha256:
        raw_ckpt = args.ckpt_sha256.strip()
        if raw_ckpt.startswith("{") or raw_ckpt.startswith("@"):
            ckpt_val = _parse_json_arg(raw_ckpt, "--ckpt-sha256")
        else:
            ckpt_val = raw_ckpt

    rec = build_canonical_record(
        phase=args.phase,
        track=args.track,
        stack=args.stack,
        license_tier=args.license_tier,
        commit_sha=args.commit_sha,
        upstream_commits=upstream,
        ckpt_sha256=ckpt_val,
        metrics=metrics,
        gate_status=args.gate_status,
        timestamp_utc=args.timestamp_utc,
        notes=args.notes,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "record": rec}, indent=2, ensure_ascii=False))
        return 0
    append_audit_record(rec, Path(args.ledger))
    print(json.dumps({"appended": True, "ledger": str(args.ledger), "record": rec}, indent=2, ensure_ascii=False))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    if not ledger_path.exists():
        print(json.dumps({"status": "FAIL", "error": f"ledger not found: {ledger_path}"}, indent=2))
        return 1
    try:
        records = read_audit_records(ledger_path)
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 1

    issues: List[Dict[str, Any]] = []
    canonical_count = 0
    legacy_count = 0
    for rec in records:
        origin = rec.get("_schema_origin")
        is_v2 = origin == "canonical_v2"
        if is_v2:
            canonical_count += 1
        else:
            legacy_count += 1
        ok, errs = validate_canonical_record(rec, strict_v2=is_v2)
        if not ok:
            issues.append({"line": rec.get("_line"), "origin": origin, "errors": errs})

    passed = len(issues) == 0
    summary: Dict[str, Any] = {
        "status": "PASS" if passed else "FAIL",
        "ledger": str(ledger_path),
        "total_records": len(records),
        "canonical_v2_records": canonical_count,
        "legacy_phase1_compat_records": legacy_count,
        "strict_v2_enforced": True,
        "issues": issues,
    }
    if args.show_records:
        summary["normalized_records"] = records
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified audit ledger tool for /scratch/embodied/runs/embodied_runs.jsonl."
    )
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to JSONL ledger file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_app = sub.add_parser("append", help="Strictly validate and append a canonical v2 audit record")
    p_app.add_argument("--phase", required=True, help="e.g. phase2_track1")
    p_app.add_argument("--track", required=True, help="e.g. track1_vla_rl")
    p_app.add_argument("--stack", required=True, help="e.g. stack_a | jepa_lewm | stack_b | infra")
    p_app.add_argument("--license-tier", required=True, choices=ALLOWED_LICENSE_TIERS)
    p_app.add_argument("--commit-sha", default=None, help="Git commit SHA (auto-detected from .git or .embodied_commit_sha)")
    p_app.add_argument("--upstream-commits", required=True, help="Non-empty JSON object or @file.json")
    p_app.add_argument("--ckpt-sha256", required=True, help="64-hex SHA-256 string, non-empty JSON dict, or @file.json")
    p_app.add_argument("--metrics", required=True, help="Non-empty JSON object or @file.json")
    p_app.add_argument("--gate-status", required=True, choices=ALLOWED_GATE_STATUSES)
    p_app.add_argument("--timestamp-utc", default=None, help="Override ISO-8601 UTC timestamp")
    p_app.add_argument("--notes", default=None, help="Optional concise note")
    p_app.add_argument("--dry-run", action="store_true", help="Validate and print without writing")
    p_app.set_defaults(func=cmd_append)

    p_val = sub.add_parser("validate", help="Read-only validate all records (strict v2 + explicit legacy Phase 1 compat)")
    p_val.add_argument("--show-records", action="store_true", help="Include normalized records in JSON output")
    p_val.set_defaults(func=cmd_validate)

    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
