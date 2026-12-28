"""Wave 0 CPU unit tests for Phase 21B (D2a) Unitree G1 Soft Handoff + Pitch-Momentum CBF & QDD Tier-3 MRC."""

from __future__ import annotations

import ast
import pathlib

import numpy as np

from stacks.stack_b.phase21b_soft_handoff_cbf import (
    USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF_21B,
    ContinuousSoftHandoffController21B,
    SoftHandoffCBFConfig21B,
    c1_cosine_blend_weight_21b,
    compute_leg_vs_arm_thermal_effort_ratio_21b,
    compute_recovery_progress_and_cbf_21b,
    resolve_s0_50hz_decimation_21b,
)
from stacks.stack_b.safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier


def _mock_g1_joint_map() -> dict[str, int]:
    names = [
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_pitch_joint",
        "left_shoulder_pitch_joint",
        "right_shoulder_pitch_joint",
        "left_elbow_joint",
        "right_elbow_joint",
    ]
    return {nm: i for i, nm in enumerate(names)}


def test_d2a_cbf_blocks_premature_prone_lunge_and_allows_symmetric_stance() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF_21B is False
    jmap = _mock_g1_joint_map()
    cfg = SoftHandoffCBFConfig21B()

    # Case 1: Wave 3B failed prone pushup lunge (t ~ 1.06 s): one leg extended, right knee deeply crouched (1.45 rad)
    q_lunge = np.zeros(len(jmap), dtype=np.float32)
    q_lunge[jmap["left_hip_pitch_joint"]] = -0.15
    q_lunge[jmap["left_knee_joint"]] = 0.25
    q_lunge[jmap["right_hip_pitch_joint"]] = -0.65
    q_lunge[jmap["right_knee_joint"]] = 1.45
    pg_14deg = np.array([0.2419, 0.0, -0.9703], dtype=np.float32)
    wb_lunge = np.array([0.2, 2.55, 0.05], dtype=np.float32)

    rdy_lunge, diag_lunge = compute_recovery_progress_and_cbf_21b(pg_14deg, wb_lunge, q_lunge, jmap, cfg)
    assert rdy_lunge is False
    assert diag_lunge["h_cbf_margin"] < 0.0
    assert diag_lunge["fk_leg_asymmetry_m"] > cfg.max_fk_leg_asymmetry_m

    # Case 2: Nominal G1 bent-knee standup posture (knee ~ 0.50 rad, hip ~ -0.25 rad) passes cleanly
    q_stand = np.zeros(len(jmap), dtype=np.float32)
    q_stand[jmap["left_hip_pitch_joint"]] = -0.24
    q_stand[jmap["left_knee_joint"]] = 0.48
    q_stand[jmap["right_hip_pitch_joint"]] = -0.26
    q_stand[jmap["right_knee_joint"]] = 0.52
    pg_6deg = np.array([0.1045, 0.0, -0.9945], dtype=np.float32)
    wb_settled = np.array([0.05, 0.45, 0.02], dtype=np.float32)

    ctrl = ContinuousSoftHandoffController21B(cfg)
    w_s0 = 0.0
    for st in range(cfg.ready_consecutive_steps + cfg.cosine_blend_steps + 2):
        w_s0, d_st = ctrl.step(
            step_idx=st,
            proj_grav_3d=pg_6deg,
            ang_vel_b_3d=wb_settled,
            q_policy_order=q_stand,
            joint_name_to_idx=jmap,
        )
    assert ctrl.latched is True
    assert w_s0 == 1.0
    assert d_st["h_cbf_margin"] >= 0.0

    # Full-horizon reversible de-blend abort even AFTER cosine blend completion if tilt spikes > 21.5 deg
    pg_26deg = np.array([0.4384, 0.0, -0.8988], dtype=np.float32)
    w_abort, d_abort = ctrl.step(
        step_idx=40,
        proj_grav_3d=pg_26deg,
        ang_vel_b_3d=wb_lunge,
        q_policy_order=q_stand,
        joint_name_to_idx=jmap,
    )
    assert w_abort == 0.0
    assert d_abort["latched"] is False
    assert ctrl.deblend_aborts == 1
    assert ctrl.cooldown_remaining == cfg.deblend_cooldown_steps
    assert c1_cosine_blend_weight_21b(17, 18) == 1.0

    eff = compute_leg_vs_arm_thermal_effort_ratio_21b(q_stand, jmap)
    assert eff["leg_rms_rad"] > 0.0 and eff["arm_to_leg_ratio"] == 0.0


def test_d2a_runtime_qdd_unbraked_damping_tier3_mode_leaves_safety_fsm_untouched() -> None:
    jmap = _mock_g1_joint_map()
    n = len(jmap)
    q_def = np.zeros(n, dtype=np.float32)
    q_lo = -np.ones(n, dtype=np.float32) * 2.5
    q_hi = np.ones(n, dtype=np.float32) * 2.5

    fsm = BipedalSafetyStateMachine(
        jmap,
        q_def,
        q_lo,
        q_hi,
        cfg=SafetyConfig(tier3_mode="qdd_unbraked_damping"),
    )
    r1 = fsm.step(
        sim_t=0.0,
        cmd_vel_raw=np.zeros(3, dtype=np.float32),
        q_curr=q_def,
        base_pos=np.array([0.0, 0.0, 0.78], dtype=np.float32),
        base_lin_vel=np.zeros(3, dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32),
        roll_rad=0.0,
        pitch_rad=0.0,
        estop_trigger=True,
        estop_reason="d2a_qdd_mrc_test",
    )
    assert r1.tier == SafetyTier.TIER1_SLS_SLT

    r2 = fsm.step(
        sim_t=0.95,
        cmd_vel_raw=np.zeros(3, dtype=np.float32),
        q_curr=q_def,
        base_pos=np.array([0.0, 0.0, 0.78], dtype=np.float32),
        base_lin_vel=np.zeros(3, dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32),
        roll_rad=0.0,
        pitch_rad=0.0,
    )
    assert r2.tier == SafetyTier.TIER2_SS2_SS1_SQUAT

    r3 = r2
    for k in range(18):
        r3 = fsm.step(
            sim_t=2.50 + 0.02 * k,
            cmd_vel_raw=np.zeros(3, dtype=np.float32),
            q_curr=fsm.q_squat_mrc,
            base_pos=np.array([0.0, 0.0, 0.55], dtype=np.float32),
            base_lin_vel=np.zeros(3, dtype=np.float32),
            base_ang_vel=np.zeros(3, dtype=np.float32),
            roll_rad=0.0,
            pitch_rad=0.0,
        )
    assert r3.tier == SafetyTier.TIER3_STO_BRAKE
    assert r3.sto_active_drive_off is True
    assert r3.brake_engaged is False
    assert r3.kp_scale == 0.0
    assert r3.kd_scale > 0.0

    mod_src = pathlib.Path("stacks/stack_b/phase21b_soft_handoff_cbf.py").read_text(encoding="utf-8")
    ast.parse(mod_src)
    assert ("dataclasses." + "replace") not in mod_src


def test_d2a_s0_50hz_decimation_matches_mjb_timestep() -> None:
    assert resolve_s0_50hz_decimation_21b(0.002) == 10
    assert abs(10 * 0.002 - 0.02) < 1e-9
    assert resolve_s0_50hz_decimation_21b(0.005) == 4
    assert abs(4 * 0.005 - 0.02) < 1e-9
