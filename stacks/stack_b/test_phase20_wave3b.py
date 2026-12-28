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
    is_non_privileged_upright_ready,
)


def test_wave3b_constants_and_non_privileged_handoff_gate() -> None:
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
        "left_knee_joint": 3,
        "right_hip_pitch_joint": 6,
        "right_knee_joint": 9,
    }
    q_stand = np.zeros(29, dtype=np.float32)
    q_stand[0] = -0.10
    q_stand[6] = -0.10
    q_stand[3] = 0.30
    q_stand[9] = 0.30

    ok, diag = is_non_privileged_upright_ready(
        np.array([0.0, 0.0, -0.995], dtype=np.float32),
        np.array([0.05, -0.04, 0.02], dtype=np.float32),
        q_stand,
        jmap,
    )
    assert ok is True
    assert diag["imu_tilt_deg"] < 10.0

    # Seated/kneeling posture with vertical torso must be rejected by knee/hip encoder check
    q_seated = q_stand.copy()
    q_seated[3] = 1.45
    q_seated[9] = 1.45
    ok_seat, _ = is_non_privileged_upright_ready(
        np.array([0.0, 0.0, -0.998], dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        q_seated,
        jmap,
    )
    assert ok_seat is False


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
