"""Wave 0 CPU unit tests for Phase 20 Wave 3A Track A PegInsertionSide-v1 latch-gated compliant seating."""

from __future__ import annotations

import ast
import math
import pathlib

import numpy as np

from scripts.phase20_wave3a_peg_latch_seating_eval import (
    BLIND_SEEDS_P20_WAVE3A,
    BORE_INSERT_STEP_M_W3A,
    EXPECTED_DINOV2_SHAS,
    EXPECTED_ENV_PACK_BYTES,
    EXPECTED_ENV_PACK_SHA256,
    FROZEN_P19A_CKPT_SHAS,
    FROZEN_SAFETY_FSM_SHA256,
    MAX_EVAL_STEPS_W3A,
    POST_LATCH_RESIDUAL_GAIN_W3A,
    PRE_LATCH_RESIDUAL_GAIN_W3A,
    PRE_UNASSIGN_DRAIN_S,
    SPIRAL_WALL_PRELOAD_M_STRICT,
    USES_PRIVILEGED_BORE_POSE_W3A,
    VERIFIED_W2A_ARM_C_OUTCOMES,
    VERIFIED_W2A_ARM_D_OUTCOMES,
    WAVE2A_HORIZON_STEPS,
    compute_non_privileged_bore_admittance_w3a,
    compute_residual_gate_gain_w3a,
    gate_residual_rl_action_w3a,
)


def test_wave3a_constants_and_latch_gated_residual_attenuation() -> None:
    assert BLIND_SEEDS_P20_WAVE3A == tuple(range(9000, 9024))
    assert len(BLIND_SEEDS_P20_WAVE3A) == 24
    assert min(BLIND_SEEDS_P20_WAVE3A) >= 9000
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    assert USES_PRIVILEGED_BORE_POSE_W3A is False
    assert WAVE2A_HORIZON_STEPS == 280
    assert MAX_EVAL_STEPS_W3A == 360
    assert math.isclose(SPIRAL_WALL_PRELOAD_M_STRICT, 0.0018, abs_tol=1e-9)
    assert BORE_INSERT_STEP_M_W3A > 0.010
    assert len(VERIFIED_W2A_ARM_C_OUTCOMES) == 24 and sum(VERIFIED_W2A_ARM_C_OUTCOMES) == 7
    assert len(VERIFIED_W2A_ARM_D_OUTCOMES) == 24 and sum(VERIFIED_W2A_ARM_D_OUTCOMES) == 4
    assert FROZEN_SAFETY_FSM_SHA256 == (
        "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
    )
    assert EXPECTED_ENV_PACK_BYTES == 2889814132
    assert len(EXPECTED_ENV_PACK_SHA256) == 64
    assert set(EXPECTED_DINOV2_SHAS) == {"config.json", "model.safetensors"}
    assert len(FROZEN_P19A_CKPT_SHAS) == 4

    # Pre-latch residual gain active; post-latch or frozen-mouth residual gain strictly 0.0
    assert math.isclose(
        compute_residual_gate_gain_w3a(drop_in_latched=False, phi_frozen=False),
        PRE_LATCH_RESIDUAL_GAIN_W3A,
        abs_tol=1e-9,
    )
    assert compute_residual_gate_gain_w3a(drop_in_latched=True, phi_frozen=False) == POST_LATCH_RESIDUAL_GAIN_W3A == 0.0
    assert compute_residual_gate_gain_w3a(drop_in_latched=False, phi_frozen=True) == 0.0

    raw_act = np.ones(8, dtype=np.float32)
    pre_act = gate_residual_rl_action_w3a(raw_act, drop_in_latched=False, phi_frozen=False)
    assert np.allclose(pre_act, PRE_LATCH_RESIDUAL_GAIN_W3A)
    post_act = gate_residual_rl_action_w3a(raw_act, drop_in_latched=True, phi_frozen=False)
    assert np.allclose(post_act, 0.0)


def test_wave3a_non_privileged_bore_admittance_and_stall_dither() -> None:
    ins_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # Lateral +Y bore wall force (5.0 N) and opposing -X axial force (-8.0 N) with stalled TCP advance
    w6 = np.array([-8.0, 5.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p0 = np.array([0.10, 0.0, 0.12], dtype=np.float64)
    p1 = np.array([0.1001, 0.0, 0.12], dtype=np.float64)  # 0.1 mm < 0.3 mm stall threshold

    dp0, dr0, stalled0 = compute_non_privileged_bore_admittance_w3a(
        w6, ins_dir, tcp_pos=p1, prev_bore_tcp_pos=p0, stall_ticks=0
    )
    dp1, dr1, stalled1 = compute_non_privileged_bore_admittance_w3a(
        w6, ins_dir, tcp_pos=p1, prev_bore_tcp_pos=p0, stall_ticks=1
    )
    assert stalled0 is True and stalled1 is True
    assert dp0[1] > 0.001 and abs(dp0[0]) < 1e-9
    # Two consecutive phases must have zero-mean alternating micro-alignment orthogonal to insertion axis
    assert np.allclose(dr0 + dr1, 0.0, atol=1e-9)
    assert abs(float(np.dot(dr0, ins_dir))) < 1e-9


def test_wave3a_script_ast_hygiene() -> None:
    script_path = pathlib.Path("scripts/phase20_wave3a_peg_latch_seating_eval.py")
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)
    assert "dataclasses.replace" not in source
    assert "assert_non_privileged_obs" in source
    assert "__SMOKE_REPORT_JSON__:" in source
    assert "USES_PRIVILEGED_BORE_POSE_W3A: bool = False" in source
