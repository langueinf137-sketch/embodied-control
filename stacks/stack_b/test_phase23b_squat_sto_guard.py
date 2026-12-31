"""Wave 0 unit tests for Phase 23B-B6 44-tick supine-latch gate, 2-tick pre-lock handoff, and squat CoM guard."""
from __future__ import annotations
import numpy as np
from stacks.stack_b.phase23b_squat_sto_guard import (
    EarlySupineFlipEscape23BB1, OnboardCorridorWalkSteer23BB1, UprightGuardedHandoff23BB1,
    USES_PRIVILEGED_OBSTACLE_POSE_23B_B1, USES_PRIVILEGED_PELVIS_Z_23B_B1,
    apply_squat_angular_momentum_polygon_guard_23bb1, build_asymmetric_supine_flip_pose_23bb1,
)
from stacks.stack_b.safety_fsm import SafetyStepResult, SafetyTier

_JNAMES = ("left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint")
_JMAP = {n: i for i, n in enumerate(_JNAMES)}
_QLOW, _QHIGH = np.full(len(_JNAMES), -3.0, dtype=np.float32), np.full(len(_JNAMES), 3.0, dtype=np.float32)

def test_squat_polygon_guard_full_alpha_and_tier3_passthrough() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_23B_B1 is False and USES_PRIVILEGED_OBSTACLE_POSE_23B_B1 is False
    q0 = np.zeros(len(_JNAMES), dtype=np.float32)
    t2 = SafetyStepResult(SafetyTier.TIER2_SS2_SS1_SQUAT, "TIER2", np.zeros(3, dtype=np.float32), q0, 1.0, 1.0, 1.0, False, False, 1.0, "sq_full")
    out_back = apply_squat_angular_momentum_polygon_guard_23bb1(t2, com_rel_foot_xy_body=np.array([-0.042, 0.0], dtype=np.float32), lin_vel_body_3d=np.array([0.0, 0.0, 0.0], dtype=np.float32), ang_vel_body_3d=np.array([0.0, 0.0, 0.0], dtype=np.float32), roll_rad=0.0, pitch_rad=0.0, base_z_m=0.45, jmap=_JMAP, q_low=_QLOW, q_high=_QHIGH)
    assert out_back.q_des_override is not None and float(out_back.q_des_override[_JMAP["waist_pitch_joint"]]) > 0.10 and float(out_back.q_des_override[_JMAP["left_ankle_pitch_joint"]]) < -0.05
    t3 = SafetyStepResult(SafetyTier.TIER3_STO_BRAKE, "TIER3", np.zeros(3, dtype=np.float32), None, 0.0, 0.0, 1.0, True, False, 1.0, "sto")
    out3 = apply_squat_angular_momentum_polygon_guard_23bb1(t3, com_rel_foot_xy_body=np.zeros(2, dtype=np.float32), lin_vel_body_3d=np.zeros(3, dtype=np.float32), ang_vel_body_3d=np.zeros(3, dtype=np.float32), roll_rad=0.0, pitch_rad=0.0, base_z_m=0.35, jmap=_JMAP, q_low=_QLOW, q_high=_QHIGH)
    assert out3.kp_scale == 0.0 and out3.brake_engaged is False and out3.q_des_override is None

def test_supine_latch_44tick_and_corridor_steer() -> None:
    q0 = np.zeros(len(_JNAMES), dtype=np.float32)
    q_pos = build_asymmetric_supine_flip_pose_23bb1(q0, _JMAP, _QLOW, _QHIGH, roll_sign=1.0, phase_01=0.3)
    q_neg = build_asymmetric_supine_flip_pose_23bb1(q0, _JMAP, _QLOW, _QHIGH, roll_sign=-1.0, phase_01=0.3)
    assert float(q_pos[_JMAP["left_shoulder_pitch_joint"]]) < -2.0 and float(q_neg[_JMAP["right_shoulder_pitch_joint"]]) < -2.0
    esc = EarlySupineFlipEscape23BB1(); assert esc.base.cfg.pulse_duration_steps == 44; esc.supine_flipped = True
    w_un, _, d_esc = esc.step(proj_grav_3d=np.array([-0.5, 0.0, -0.86]), q_policy_order=q0, qd_policy_order=q0, q_default=q0, joint_name_to_idx=_JMAP, joint_limits_low=_QLOW, joint_limits_high=_QHIGH, s0_latched=False)
    assert w_un == 0.0 and d_esc["supine_flipped"] is True and d_esc["pulses_triggered"] == 0
    h = UprightGuardedHandoff23BB1(); w, d = h.step(step_idx=10, proj_grav_3d=np.array([0.0, 0.0, -1.0]), ang_vel_b_3d=np.zeros(3), q_policy_order=q0, joint_name_to_idx=_JMAP, lock_s0=True)
    assert w == 1.0 and d["latched"] is True and h.gcfg.upright_lock_ticks == 3 and h.gcfg.pre_lock_abort_confirm_ticks == 2
    steer = OnboardCorridorWalkSteer23BB1(); rgb = np.full((32, 32, 3), 20, dtype=np.uint8); rgb[8:28, 18:26] = [30, 180, 220]
    cmd = steer.compute_cmd(rgb, q0, q0, _JMAP, walk_tick=5, imu_tilt_deg=2.0, base_vx=0.35)
    assert abs(float(cmd[0]) - 0.35) < 1e-6 and float(cmd[1]) > 0.0 and float(cmd[2]) > 0.0
