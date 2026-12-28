"""Wave 0 CPU unit tests for Phase 20 Track B paired statistics and blind pilot hygiene."""

from __future__ import annotations

import ast
import pathlib
import pytest

from stacks.stack_b.phase20_stats import (
    PHASE20_PRE_UNASSIGN_DRAIN_S,
    assert_phase20_blind_seeds,
    mcnemar_exact_two_sided,
    wilcoxon_signed_rank,
    wilson_ci_95,
)


def test_phase20_blind_seed_guard() -> None:
    seeds = assert_phase20_blind_seeds(range(9000, 9024))
    assert len(seeds) == 24
    assert seeds[0] == 9000
    assert PHASE20_PRE_UNASSIGN_DRAIN_S >= 35.0
    with pytest.raises(ValueError, match=">= 9000"):
        assert_phase20_blind_seeds([8999, 9000])
    with pytest.raises(ValueError, match="duplicates"):
        assert_phase20_blind_seeds([9000, 9000])


def test_phase20_wilson_mcnemar_wilcoxon() -> None:
    ci = wilson_ci_95(20, 24)
    assert 0.60 < ci["ci_low"] < ci["rate"] < ci["ci_high"] < 1.0

    mc = mcnemar_exact_two_sided([0] * 10 + [1] * 2, [1] * 10 + [1] * 2)
    assert mc["n01_b_only"] == 10
    assert mc["n10_a_only"] == 0
    assert mc["p_value"] < 0.005

    wx = wilcoxon_signed_rank([0.5, 0.4, 0.6, 0.7, 0.55, 0.45], [0.05, 0.04, 0.06, 0.07, 0.05, 0.04])
    assert wx["n_nonzero"] == 6
    assert wx["median_error_reduction"] > 0.3
    assert wx["p_value"] < 0.05


def test_phase20_track_b_blind_pilot_ast_and_hygiene() -> None:
    script_path = pathlib.Path("scripts/phase20_wave1_track_b_blind_pilot.py")
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    assert "dataclasses.replace" not in source
    assert "xfrc_applied == 0.0" in source
    assert "PRE_UNASSIGN_DRAIN_S: float = 35.0" in source
    assert "__SMOKE_REPORT_JSON__:" in source
