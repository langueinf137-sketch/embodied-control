"""Wave 0 CPU unit tests for Phase 20 Wave 3B Unitree G1 Stand-Up -> S0 steady-balance handoff."""

from __future__ import annotations

import ast
import pathlib

import numpy as np

from scripts.phase20_wave3b_g1_standup_s0_handoff import (
    BLIND_SEEDS_P20_WAVE3B,
    EXPECTED_MJB_SHA256,
    EXPECTED_S0_CONTRACT_SHA256,
    EXPECTED_S0_POLICY_SHA256,
    FROZEN_18B_CKPT_SHA256,
    FROZEN_SAFETY_FSM_SHA256,
    HANDOFF_COSINE_BLEND_STEPS,
    PRE_UNASSIGN_DRAIN_S,
    USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF,
    build_s0_stance_obs_98d,
    cosine_blend_weight,
    estimate_non_privileged_leg_fk_heights_m,
    is_non_privileged_upright_ready,
)


def test_wave3b_constants_and_non_privileged_fk_handoff_gate() -> None:
    assert BLIND_SEEDS_P20_WAVE3B == tuple(range(9000, 9012))
    assert min(BLIND_SEEDS_P20_WAVE3B) >= 9000
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    assert USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF is False
    for digest in (
        FROZEN_SAFETY_FSM_SHA256,
        FROZEN_18B_CKPT_SHA256,
        EXPECTED_MJB_SHA256,
        EXPECTED_S0_CONTRACT_SHA256,
        EXPECTED_S0_POLICY_SHA256,
    ):
        assert len(digest) == 64

    jmap = {
        "left_hip_pitch_joint": 0,
        "left_hip_roll_joint": 1,
        "left_knee_joint": 3,
        "right_hip_pitch_joint": 6,
        "right_hip_roll_joint": 7,
        "right_knee_joint": 9,
    }
    q_stand = np.zeros(29, dtype=np.float32)
    q_stand[0] = -0.10
    q_stand[6] = -0.10
    q_stand[3] = 0.30
    q_stand[9] = 0.30

    zl, zr = estimate_non_privileged_leg_fk_heights_m(
        np.array([0.0, 0.0, -0.998], dtype=np.float32), q_stand, jmap
    )
    assert 0.74 < zl < 0.80
    assert 0.74 < zr < 0.80

    # Moderately crouched upright stance (hip_pitch=-0.55, knee=0.95 -> vertical shin) must be accepted
    q_crouch_stand = np.zeros(29, dtype=np.float32)
    q_crouch_stand[0] = -0.55
    q_crouch_stand[6] = -0.55
    q_crouch_stand[3] = 0.95
    q_crouch_stand[9] = 0.95
    ok_crouch, diag = is_non_privileged_upright_ready(
        np.array([0.0, 0.0, -0.985], dtype=np.float32),
        np.array([0.20, -0.15, 0.10], dtype=np.float32),
        q_crouch_stand,
        jmap,
    )
    assert ok_crouch is True
    assert diag["fk_support_z_m"] >= 0.65

    # L-sit / seated posture with vertical torso (hip_pitch=-1.45, knee=0.25) must be rejected by 2-link FK
    q_lsit = np.zeros(29, dtype=np.float32)
    q_lsit[0] = -1.45
    q_lsit[6] = -1.45
    q_lsit[3] = 0.25
    q_lsit[9] = 0.25
    ok_lsit, diag_lsit = is_non_privileged_upright_ready(
        np.array([0.0, 0.0, -0.998], dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        q_lsit,
        jmap,
    )
    assert ok_lsit is False
    assert diag_lsit["fk_support_z_m"] < 0.40

    # Deep kneeling on floor (hip_pitch=-0.45, knee=2.05) must be rejected by 2-link FK
    q_kneel = np.zeros(29, dtype=np.float32)
    q_kneel[0] = -0.45
    q_kneel[6] = -0.45
    q_kneel[3] = 2.05
    q_kneel[9] = 2.05
    ok_kneel, diag_kneel = is_non_privileged_upright_ready(
        np.array([0.0, 0.0, -0.995], dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        q_kneel,
        jmap,
    )
    assert ok_kneel is False
    assert diag_kneel["fk_support_z_m"] < 0.50


def test_wave3b_c1_cosine_blend_and_98d_obs() -> None:
    w0 = cosine_blend_weight(0, HANDOFF_COSINE_BLEND_STEPS)
    w_mid = cosine_blend_weight(HANDOFF_COSINE_BLEND_STEPS // 2, HANDOFF_COSINE_BLEND_STEPS)
    w_end = cosine_blend_weight(HANDOFF_COSINE_BLEND_STEPS, HANDOFF_COSINE_BLEND_STEPS)
    assert 0.0 < w0 < w_mid < w_end == 1.0

    terms = ["base_ang_vel", "projected_gravity", "command", "phase", "joint_pos", "joint_vel", "actions"]
    obs = build_s0_stance_obs_98d(
        terms,
        np.zeros(3, dtype=np.float32),
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
        np.zeros(29, dtype=np.float32),
        np.zeros(29, dtype=np.float32),
        np.zeros(29, dtype=np.float32),
        np.zeros(29, dtype=np.float32),
    )
    assert obs.shape == (98,)
    assert np.allclose(obs[6:11], 0.0)


def test_wave3b_ast_hygiene() -> None:
    src = pathlib.Path("scripts/phase20_wave3b_g1_standup_s0_handoff.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    assert "dataclasses.replace" not in src
    assert "USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF: bool = False" in src
