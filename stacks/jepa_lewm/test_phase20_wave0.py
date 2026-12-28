"""Wave 0 CPU unit tests for Phase 20 seed firewall and Wave 1 smoke script hygiene."""

from __future__ import annotations

import ast
import pathlib
import pytest

from stacks.jepa_lewm.phase20_seed_firewall import (
    BLIND_SEEDS_P20,
    PHASE20_PRE_UNASSIGN_DRAIN_S,
    TRAIN_SEEDS_P20,
    VAL_SEEDS_P20,
    assert_phase20_seed_firewall,
)


def test_phase20_default_seed_firewall_passes() -> None:
    summary = assert_phase20_seed_firewall()
    assert summary["disjoint_verified"] is True
    assert summary["train_range"] == [6000, 6063]
    assert summary["val_range"] == [7000, 7015]
    assert summary["blind_range"] == [9000, 9023]
    assert summary["pre_unassign_drain_s"] >= 35.0
    assert PHASE20_PRE_UNASSIGN_DRAIN_S >= 35.0


def test_phase20_seed_firewall_rejects_leakage_and_short_drain() -> None:
    with pytest.raises(ValueError, match="Train seed"):
        assert_phase20_seed_firewall(train_seeds=[8000], val_seeds=VAL_SEEDS_P20, blind_seeds=BLIND_SEEDS_P20)
    with pytest.raises(ValueError, match="Blind seed"):
        assert_phase20_seed_firewall(train_seeds=TRAIN_SEEDS_P20, val_seeds=VAL_SEEDS_P20, blind_seeds=[8999])
    with pytest.raises(ValueError, match="Train/val seed overlap"):
        assert_phase20_seed_firewall(train_seeds=[6000, 7000], val_seeds=[7000], blind_seeds=BLIND_SEEDS_P20)
    with pytest.raises(ValueError, match="PRE_UNASSIGN_DRAIN_S"):
        assert_phase20_seed_firewall(pre_unassign_drain_s=20.0)


def test_phase20_wave1_smoke_script_ast_and_hygiene() -> None:
    script_path = pathlib.Path("scripts/phase20_wave1_vulkan_egl_physics_smoke.py")
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "main"
        for node in tree.body
    )
    assert "dataclasses.replace" not in source
    assert "xfrc_applied == 0.0" in source
    assert "__SMOKE_REPORT_JSON__:" in source
    assert "PRE_UNASSIGN_DRAIN_S: float = 35.0" in source
