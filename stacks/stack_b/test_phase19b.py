#!/usr/bin/env python3
"""Pure-CPU unit tests for Phase 19B (`G1-19`) & Phase 21-22 Wave 0 Auto-Suite Gate."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

STACK_B_DIR = Path(__file__).resolve().parent
ROOT = STACK_B_DIR.parent.parent
JEPA_DIR = ROOT / "stacks" / "jepa_lewm"
for _p in (str(ROOT), str(STACK_B_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402
from phase19b_colab_launch import MAX_CU_BUDGET_19B, build_phase19b_tarball  # noqa: E402
from phase19b_eval import (  # noqa: E402
    BLIND_SEEDS_19B,
    FROZEN_18B_CKPT_SHA256_19B,
    FROZEN_18B_DRIVE_REL_19B,
    TRAIN_CTS_SEEDS_19B,
    assert_phase19b_seed_firewall,
)


def test_phase19b_seed_firewall_and_frozen_ckpt_constants() -> None:
    assert_phase19b_seed_firewall(TRAIN_CTS_SEEDS_19B, BLIND_SEEDS_19B)
    assert len(TRAIN_CTS_SEEDS_19B) == 36
    assert TRAIN_CTS_SEEDS_19B[0] == 7000 and TRAIN_CTS_SEEDS_19B[-1] == 7035
    assert list(BLIND_SEEDS_19B) == list(range(8000, 8012))
    assert FROZEN_18B_CKPT_SHA256_19B == "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c"
    assert FROZEN_18B_DRIVE_REL_19B == "Embodied_AI_Cloud/runs/phase18_b_live100m/phase18b_standup_rl.safetensors"

    # Reject seed leakage / boundary violations
    with pytest.raises((AssertionError, ValueError)):
        assert_phase19b_seed_firewall([7000, 8000], [8000, 8001])
    with pytest.raises((AssertionError, ValueError)):
        assert_phase19b_seed_firewall([7000, 8005], [8000, 8001])
    with pytest.raises((AssertionError, ValueError)):
        assert_phase19b_seed_firewall([7000], [7999, 8000])


def test_safety_fsm_remains_frozen() -> None:
    sha = verify_safety_fsm_unchanged_13b()
    assert sha == "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"


def test_phase19b_uploader_method_contract_matches_p16b() -> None:
    """Regression test: PacedDriveUploader17B inherits `upload_directory_verified` (NOT `_17b`)."""
    p19b_runner = (STACK_B_DIR / "phase19b_colab_runner.py").read_text(encoding="utf-8")
    p16b_runner = (STACK_B_DIR / "phase16b_colab_runner.py").read_text(encoding="utf-8")
    assert "cli.upload_directory_verified(" in p19b_runner
    assert "upload_directory_verified_17b" not in p19b_runner
    assert "def upload_directory_verified(" in p16b_runner


def test_phase19b_colab_launch_dry_run_and_tarball() -> None:
    assert MAX_CU_BUDGET_19B == 2.0
    tp, rels = build_phase19b_tarball()
    try:
        assert tp.is_file() and tp.stat().st_size > 1000
        for must_have in (
            "stacks/stack_b/phase19b_eval.py",
            "stacks/stack_b/phase19b_colab_runner.py",
            "stacks/stack_b/phase19b_colab_launch.py",
            "stacks/stack_b/phase18b_eval.py",
            "stacks/stack_b/phase18b_standup_rl.py",
            "stacks/stack_b/safety_fsm.py",
        ):
            assert must_have in rels, f"Missing {must_have} in tarball"
    finally:
        tp.unlink(missing_ok=True)

    proc = subprocess.run(
        [sys.executable, str(STACK_B_DIR / "phase19b_colab_launch.py"), "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["dry_run"] is True and payload["phase"] == "19B"
    assert payload["n_cts_snapshots"] == 36
    assert payload["cu_budget"] <= MAX_CU_BUDGET_19B
    assert payload["drive_target"] == "gdrive:Embodied_AI_Cloud/runs/phase19_b"


def test_ast_all_phase19b_local_and_lazy_imports_resolve() -> None:
    from test_phase19a import _assert_all_local_imports_resolve  # noqa: E402

    files = sorted(STACK_B_DIR.glob("phase19b_*.py"))
    assert len(files) == 3
    _assert_all_local_imports_resolve(files)


def test_phase21_22_wave0_discovered_unit_suites() -> None:
    """Auto-discover and execute all `stacks/**/test_phase2[12]*.py` unit tests in Wave 0 CI."""
    stacks_root = ROOT / "stacks"
    discovered = sorted(stacks_root.rglob("test_phase2[12]*.py"))
    assert discovered, "Expected at least one Phase 21-22 Wave 0 unit test file under stacks/"
    executed_fns = 0
    for mod_path in discovered:
        mod_name = "_p21_auto_" + "_".join(mod_path.relative_to(ROOT).with_suffix("").parts)
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        for fn_name, fn_obj in inspect.getmembers(mod, inspect.isfunction):
            if fn_name.startswith("test_") and fn_obj.__module__ == mod_name:
                fn_obj()
                executed_fns += 1
    assert executed_fns >= 3, f"Expected >=3 executed Phase 21-22 tests, got {executed_fns}"
