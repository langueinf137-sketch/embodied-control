#!/usr/bin/env python3
"""Zero-Token Lightweight Heartbeat Snapshot Generator (`<= 35` lines, stdlib-only)."""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Sequence

PROTECTED_PATTERNS: tuple[str, ...] = (
    "stacks/stack_b/safety_fsm.py",
    "stacks/jepa_lewm/phase21_seed_vault.py",
    "stacks/jepa_lewm/phase20_seed_firewall.py",
    "stacks/jepa_lewm/phase21_sim2sim_gate.py",
    "configs/cloud_contract.yaml",
    "AGENTS.md",
    ".github/workflows/",
)
SUSPICIOUS_DIFF_RE = re.compile(r"(pytest\.mark\.(?:skip|xfail)|\bxfail\b|\b[ar]tol\s*=|time\.sleep\s*\()")


def _git_out(repo_root: Path, args: Sequence[str]) -> str:
    res = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


def build_heartbeat_snapshot(
    repo_root: Path,
    *,
    log_path: Path = Path("/tmp/embodied_run.log"),
    changed_files_override: Optional[Sequence[str]] = None,
    diff_override: Optional[str] = None,
    now_epoch_s: Optional[float] = None,
) -> str:
    """Build a deterministic `<= 35`-line Markdown heartbeat snapshot for CI or Colab Runner."""
    now_ts = float(time.time() if now_epoch_s is None else now_epoch_s)
    iso_utc = dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    branch = _git_out(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"]) or "detached"
    head = (_git_out(repo_root, ["rev-parse", "HEAD"]) or "unknown")[:10]
    untracked_n = len([x for x in _git_out(repo_root, ["ls-files", "--others", "--exclude-standard"]).splitlines() if x.strip()])

    changed = (
        list(changed_files_override)
        if changed_files_override is not None
        else [ln[3:].strip() for ln in _git_out(repo_root, ["status", "--porcelain"]).splitlines() if len(ln) > 3]
    )
    diff_txt = diff_override if diff_override is not None else _git_out(repo_root, ["diff", "--unified=0"])
    touched_prot = [f for f in changed if any(f == p or (p.endswith("/") and f.startswith(p)) for p in PROTECTED_PATTERNS)]
    added_body = "\n".join(ln[1:] for ln in diff_txt.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    susp_hits = sorted(set(SUSPICIOUS_DIFF_RE.findall(added_body)))

    if log_path.is_file():
        age_min = max(0.0, (now_ts - log_path.stat().st_mtime) / 60.0)
        log_status = f"{'ALERT_STALE_GT_20M' if age_min > 20.0 else 'FRESH'} ({age_min:.1f}m ago, {log_path.name})"
        tail_12: List[str] = [ln[:140] for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]]
    else:
        log_status = f"NO_LOG ({log_path.as_posix()})"
        tail_12 = ["(no active runner log file)"]

    lines: List[str] = [
        f"# HEARTBEAT_SNAPSHOT ({iso_utc})",
        f"- **Branch @ HEAD**: `{branch} @ {head}` | **Untracked**: `{untracked_n}` | **Changed**: `{len(changed)}`",
        f"- **Protected Touch**: `{'ALERT: ' + ', '.join(touched_prot) if touched_prot else 'NONE'}`",
        f"- **Suspicious Diff**: `{'ALERT: ' + ', '.join(susp_hits) if susp_hits else 'NONE'}`",
        f"- **Runner Log**: `{log_status}`",
        "## Log Tail (last <= 12 lines)",
        "```text",
        *tail_12[:12],
        "```",
    ]
    return "\n".join(lines[:35]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Emit <=35-line HEARTBEAT_SNAPSHOT.md")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--log-path", type=Path, default=Path("/tmp/embodied_run.log"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/HEARTBEAT_SNAPSHOT.md"))
    args = ap.parse_args()
    snap = build_heartbeat_snapshot(args.repo_root, log_path=args.log_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(snap, encoding="utf-8")
    print(snap, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
