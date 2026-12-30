#!/usr/bin/env python3
"""Wave 0 CI Machine-Checked Anti-Fake-Green Hard Ratchets (Python 3.8+ stdlib-only).

Enforced automatically by `scripts/test_colab_security.py` (0 GPU):
  1. Read-only lock on evaluation/seed-vault/physics specs unless `[ALLOW-SPEC-CHANGE]` (`safety_fsm.py` immutable).
  2. Anti-`skip` / `xfail` / `time.sleep(` / tolerance-relaxation scanner across active tests & PR diffs.
  3. `doctor` + `stage_yield` experiment report JSON schema & vault-isolation validator.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ALLOW_SPEC_CHANGE_TOKEN = "[ALLOW-SPEC-CHANGE]"
FROZEN_SAFETY_FSM_PATH = "stacks/stack_b/safety_fsm.py"
FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"

PINNED_READONLY_SPEC_SHAS: Dict[str, str] = {
    FROZEN_SAFETY_FSM_PATH: FROZEN_SAFETY_FSM_SHA256,
    "stacks/jepa_lewm/phase21_seed_vault.py": "f90cb1a922af6fb5c6dabc552dd29fdcc8898ce66192dd02927261bfa41c40c6",
    "stacks/jepa_lewm/phase20_seed_firewall.py": "fcbb38b318e9468ef1993be0125a099026e04bb90f3cfc09ea87d6a50ef82eb9",
    "configs/cloud_contract.yaml": "54d6a3441e9fd5a8a690441732330c7d13f4d872b7d72dae77888d6e205ec3cb",
    "stacks/jepa_lewm/phase21_sim2sim_gate.py": "2b2536b8149d223a5fb84c0b31e26424e16c42f619f8755f7d20bbd78123300a",
}
PROTECTED_SPEC_PATTERNS: Tuple[str, ...] = tuple(PINNED_READONLY_SPEC_SHAS.keys()) + ("AGENTS.md", ".github/workflows/")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TOL_KV_RE = re.compile(r"\b([ar]tol)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")
_TEST_PATH_RE = re.compile(r"(?:^|/)(?:test_[^/]+\.py|[^/]+_test\.py)$")


def collect_git_diff_context(repo_root: Path) -> Tuple[List[str], str, str]:
    """Return `(changed_files, unified_diff, head_commit_msg)` against `main` when git is available."""
    if not (repo_root / ".git").exists():
        return [], "", ""
    r_msg = subprocess.run(["git", "log", "-1", "--pretty=%B"], cwd=repo_root, capture_output=True, text=True, check=False)
    commit_msg = r_msg.stdout.strip() if r_msg.returncode == 0 else ""
    base_ref: Optional[str] = None
    for cand in ("origin/main", "main", "HEAD^1"):
        if subprocess.run(["git", "rev-parse", "--verify", "--quiet", cand], cwd=repo_root, capture_output=True, check=False).returncode == 0:
            base_ref = cand
            break
    if base_ref is None and os.environ.get("GITHUB_ACTIONS") == "true":
        subprocess.run(["git", "fetch", "--quiet", "--no-tags", "--depth=2", "origin", "main"], cwd=repo_root, capture_output=True, timeout=10, check=False)
        if subprocess.run(["git", "rev-parse", "--verify", "--quiet", "origin/main"], cwd=repo_root, capture_output=True, check=False).returncode == 0:
            base_ref = "origin/main"
    if base_ref is None:
        return [], "", commit_msg
    rng = f"{base_ref}{'..' if base_ref == 'HEAD^1' else '...'}HEAD"
    r_n = subprocess.run(["git", "diff", "--name-only", rng], cwd=repo_root, capture_output=True, text=True, check=False)
    r_d = subprocess.run(["git", "diff", "--unified=0", rng], cwd=repo_root, capture_output=True, text=True, check=False)
    files = [ln.strip() for ln in r_n.stdout.splitlines() if ln.strip()] if r_n.returncode == 0 else []
    return files, (r_d.stdout if r_d.returncode == 0 else ""), commit_msg


def verify_readonly_eval_and_physics_locks(
    repo_root: Path, *, changed_files: Optional[Sequence[str]] = None, commit_message: str = ""
) -> List[str]:
    """Ratchet 1: Block unauthorized edits to seed vaults, safety FSM, or physics/eval specs."""
    allow = ALLOW_SPEC_CHANGE_TOKEN in (commit_message or "")
    violations: List[str] = []
    for rel, exp_sha in PINNED_READONLY_SPEC_SHAS.items():
        fp = repo_root / rel
        if not fp.is_file():
            violations.append(f"Missing protected baseline: {rel}")
        elif hashlib.sha256(fp.read_bytes()).hexdigest() != exp_sha and (rel == FROZEN_SAFETY_FSM_PATH or not allow):
            violations.append(f"Read-only baseline hash modified: {rel}")
    for rel in changed_files or ():
        norm = rel.lstrip("/")
        if norm == FROZEN_SAFETY_FSM_PATH:
            violations.append(f"Immutable safety_fsm touched: {norm}")
        elif not allow and any(norm == p or (p.endswith("/") and norm.startswith(p)) for p in PROTECTED_SPEC_PATTERNS):
            violations.append(f"Protected spec touched without {ALLOW_SPEC_CHANGE_TOKEN}: {norm}")
    if violations:
        raise ValueError("; ".join(violations))
    return list(PINNED_READONLY_SPEC_SHAS.keys())


def _ast_chain(node: ast.AST) -> str:
    parts: List[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def scan_test_ast_for_forbidden_calls(py_path: Path) -> List[str]:
    """AST-scan a Python test file for `skip`, `xfail`, or `time.sleep(` calls/decorators."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    forbidden = {
        "time.sleep", "sleep", "pytest.skip", "pytest.xfail",
        "pytest.mark.skip", "pytest.mark.skipif", "pytest.mark.xfail",
        "unittest.skip", "unittest.skipIf", "unittest.expectedFailure",
    }
    hits: List[str] = []
    for node in ast.walk(tree):
        tgs = [node.func] if isinstance(node, ast.Call) else (
            list(node.decorator_list) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else []
        )
        for t in tgs:
            ch = _ast_chain(t.func if isinstance(t, ast.Call) else t)
            if ch in forbidden:
                hits.append(f"{py_path.as_posix()}:L{getattr(node, 'lineno', 0)} [{ch}]")
    return hits


def scan_diff_for_weakened_assertions(diff_text: str, *, commit_message: str = "") -> List[str]:
    """Ratchet 2 (Diff): Block newly added skip/xfail/time.sleep or relaxed atol/rtol in test diffs."""
    if ALLOW_SPEC_CHANGE_TOKEN in (commit_message or ""):
        return []
    violations: List[str] = []
    cur_file = ""
    old_tols: Dict[str, float] = {}
    ban_re = re.compile(r"^\+\s*(?:@?(?:pytest\.mark\.(?:skip|xfail)|unittest\.(?:skip|expectedFailure))|.*\b(?:pytest\.(?:skip|xfail)|time\.sleep)\s*\()")
    for ln in (diff_text or "").splitlines():
        if ln.startswith("+++ b/"):
            cur_file, old_tols = ln[6:].strip(), {}
        elif ln.startswith("@@"):
            old_tols = {}
        elif _TEST_PATH_RE.search(cur_file):
            if ln.startswith("-") and not ln.startswith("---"):
                for k, v in _TOL_KV_RE.findall(ln[1:]):
                    old_tols[k] = min(old_tols.get(k, float("inf")), float(v))
            elif ln.startswith("+") and not ln.startswith("+++"):
                code = ln[1:].split("#", 1)[0]
                if ban_re.search("+" + code):
                    violations.append(f"{cur_file}: forbidden skip/xfail/sleep: {ln[1:].strip()[:70]}")
                for k, v_s in _TOL_KV_RE.findall(code):
                    val, old = float(v_s), old_tols.get(k)
                    if (old is not None and val > old * 1.0001) or (old is None and val > 1e-2):
                        violations.append(f"{cur_file}: relaxed {k}={val}")
    if violations:
        raise ValueError("; ".join(violations))
    return violations


def scan_test_anti_skip_sleep_and_tol_ratchet(repo_root: Path, *, diff_text: str = "", commit_message: str = "") -> int:
    """Ratchet 2 (Full): AST-scan active test suites and inspect PR test diff."""
    globs = ("scripts/test_*.py", "cloud_control/tests/test_*.py", "tests/**/test_*.py", "stacks/visuo_wrench_jepa/test_*.py", "stacks/**/test_phase2[3-9]*.py")
    scanned, hits = 0, []
    for pat in globs:
        for p in sorted(repo_root.glob(pat)):
            if p.is_file():
                scanned += 1
                hits.extend(scan_test_ast_for_forbidden_calls(p))
    if hits:
        raise ValueError("Forbidden skip/xfail/time.sleep in test AST: " + "; ".join(hits))
    scan_diff_for_weakened_assertions(diff_text, commit_message=commit_message)
    return scanned


def validate_stage_yield_evidence_report(report: Mapping[str, Any], *, vault_locked: bool = True) -> Dict[str, Any]:
    """Ratchet 3: Strict `doctor` + `stage_yield` experiment report JSON schema validator."""
    req = ("commit_sha", "safety_fsm_sha256", "model_shas", "seed_range", "gpu_tier", "n_episodes", "safety_violations", "xfrc_zero", "cu_delta")
    miss = [k for k in req if k not in report]
    if miss:
        raise ValueError(f"Missing required stage_yield fields: {miss}")
    if not _HEX40_RE.match(str(report["commit_sha"])) or str(report["safety_fsm_sha256"]) != FROZEN_SAFETY_FSM_SHA256:
        raise ValueError("Invalid commit_sha or safety_fsm_sha256 mismatch")
    ms = report["model_shas"]
    if not isinstance(ms, Mapping) or not ms or not all(_HEX64_RE.match(str(v)) for v in ms.values()):
        raise ValueError("model_shas must map to 64-char SHA-256 digests")
    sr = report["seed_range"]
    if not (isinstance(sr, (list, tuple)) and len(sr) == 2 and int(sr[0]) <= int(sr[1])):
        raise ValueError("seed_range must be [min_seed, max_seed]")
    lo, hi = int(sr[0]), int(sr[1])
    if vault_locked and max(lo, 10000) <= min(hi, 10199):
        raise ValueError(f"RED CIRCUIT BREAKER: Locked vault [10000..10199] touched by [{lo}, {hi}]")
    if str(report["gpu_tier"]) not in {"A100", "L4", "T4", "CPU"} or int(report["n_episodes"]) < 1:
        raise ValueError("Invalid gpu_tier or n_episodes < 1")
    if int(report["safety_violations"]) != 0 or report["xfrc_zero"] is not True:
        raise ValueError("Failed safety_violations==0 or xfrc_zero==True")
    cu = float(report["cu_delta"])
    if not math.isfinite(cu) or cu < 0.0:
        raise ValueError(f"Invalid cu_delta: {cu}")
    return {"verified": True, "seed_range": [lo, hi], "gpu_tier": str(report["gpu_tier"]), "cu_delta": cu}
