"""Wave 0 CPU unit tests for Phase 20 Wave 2A Track A PegInsertionSide-v1 blind evaluation."""

from __future__ import annotations

import ast
import pathlib

from scripts.phase20_wave2a_peg_blind_eval import (
    BLIND_SEEDS_P20_WAVE2A,
    EXPECTED_DINOV2_SHAS,
    EXPECTED_ENV_PACK_BYTES,
    EXPECTED_ENV_PACK_SHA256,
    FROZEN_P19A_CKPT_SHAS,
    FROZEN_SAFETY_FSM_SHA256,
    PRE_UNASSIGN_DRAIN_S,
)
from stacks.jepa_lewm.phase19a_live_peg_ibvs import (
    BASE_CAM_SEEDS_19A,
    DEMO_IBVS_SEEDS_19A,
    RL_TRAIN_SEEDS_19A,
    VAL_SEEDS_19A,
    assert_phase19a_seed_firewall,
)
from stacks.jepa_lewm.phase20_seed_firewall import assert_phase20_seed_firewall


def test_wave2a_blind_seeds_and_digest_pins() -> None:
    assert BLIND_SEEDS_P20_WAVE2A == tuple(range(9000, 9024))
    assert len(BLIND_SEEDS_P20_WAVE2A) == 24
    assert min(BLIND_SEEDS_P20_WAVE2A) >= 9000
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    assert FROZEN_SAFETY_FSM_SHA256 == (
        "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
    )
    assert EXPECTED_ENV_PACK_BYTES == 2889814132
    assert len(EXPECTED_ENV_PACK_SHA256) == 64
    assert set(EXPECTED_DINOV2_SHAS) == {"config.json", "model.safetensors"}
    assert set(FROZEN_P19A_CKPT_SHAS) == {
        "phase19a_base_localizer.pt",
        "phase19a_wrist_refiner.pt",
        "phase19a_live_ibvs.pt",
        "phase19a_residual_ppo.pt",
    }
    assert all(len(v) == 64 for v in FROZEN_P19A_CKPT_SHAS.values())

    assert_phase19a_seed_firewall(
        BASE_CAM_SEEDS_19A,
        DEMO_IBVS_SEEDS_19A,
        RL_TRAIN_SEEDS_19A,
        VAL_SEEDS_19A,
        BLIND_SEEDS_P20_WAVE2A,
    )
    fw = assert_phase20_seed_firewall(
        train_seeds=sorted(
            set(BASE_CAM_SEEDS_19A) | set(DEMO_IBVS_SEEDS_19A) | set(RL_TRAIN_SEEDS_19A)
        ),
        val_seeds=VAL_SEEDS_19A,
        blind_seeds=BLIND_SEEDS_P20_WAVE2A,
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S,
    )
    assert fw["disjoint_verified"] is True
    assert fw["blind_range"] == [9000, 9023]


def test_wave2a_script_ast_hygiene() -> None:
    script_path = pathlib.Path("scripts/phase20_wave2a_peg_blind_eval.py")
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body
    )
    assert "dataclasses.replace" not in source
    assert "assert_non_privileged_obs(" in source
    assert "__SMOKE_REPORT_JSON__:" in source
    assert "PRE_UNASSIGN_DRAIN_S: float = 35.0" in source
