"""Wave 0 unit tests for Phase 23B-B11 14deg knee-lift trim, pre-STO CoM lean, and pulse>=3 anti-jam roll."""
from __future__ import annotations
import numpy as np
from stacks.stack_b.phase23b_squat_sto_guard import (
    EarlySupineFlipEscape23BB1, OnboardCorridorWalkSteer23BB1, UprightGuardedHandoff23BB1,
    USES_PRIVILEGED_OBSTACLE_POSE_23B_B1, USES_PRIVILEGED_PELVIS_Z_23B_B1,
    apply_squat_angular_momentum_polygon_guard_23bb1, apply_upright_crouch_extension_trim_23bb1, build_asymmetric_supine_flip_pose_23bb1,
)
from stacks.stack_b.safety_fsm import SafetyStepResult, SafetyTier
_JNAMES = ("left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint")
_JMAP = {n: i for i, n in enumerate(_JNAMES)}
_QLOW, _QHIGH = np.full(len(_JNAMES), -3.0, dtype=np.float32), np.full(len(_JNAMES), 3.0, dtype=np.float32)
def test_squat_guard_and_settled_upright_crouch_trim() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_23B_B1 is False and USES_PRIVILEGED_OBSTACLE_POSE_23B_B1 is False
    q0 = np.zeros(len(_JNAMES), dtype=np.float32); q0[_JMAP["left_knee_joint"]] = q0[_JMAP["right_knee_joint"]] = 1.64
    t2 = SafetyStepResult(SafetyTier.TIER2_SS2_SS1_SQUAT, "TIER2", np.zeros(3, dtype=np.float32), q0, 1.0, 1.0, 1.0, False, False, 1.0, "sq")
    out_b = apply_squat_angular_momentum_polygon_guard_23bb1(t2, com_rel_foot_xy_body=np.array([-0.063, 0.0], dtype=np.float32), lin_vel_body_3d=np.zeros(3, dtype=np.float32), ang_vel_body_3d=np.zeros(3, dtype=np.float32), roll_rad=0.0, pitch_rad=0.0, base_z_m=0.45, jmap=_JMAP, q_low=_QLOW, q_high=_QHIGH)
    assert out_b.q_des_override is not None and float(out_b.q_des_override[_JMAP["left_knee_joint"]]) < 1.44
    q_def = np.zeros(len(_JNAMES), dtype=np.float32); q_cur = q_def.copy(); q_cur[_JMAP["left_knee_joint"]] = q_cur[_JMAP["right_knee_joint"]] = 0.70
    q_up = apply_upright_crouch_extension_trim_23bb1(q_cur, q_cur, q_def, q_def, _JMAP, _QLOW, _QHIGH, upright_established=True, w_s0=1.0, walk_on=False, in_sto=False, imu_tilt_deg=11.0)
    assert float(q_up[_JMAP["left_knee_joint"]]) < 0.25 and float(q_up[_JMAP["left_hip_pitch_joint"]]) > 0.20
    q_fast = apply_upright_crouch_extension_trim_23bb1(q_cur, q_cur, np.full(len(_JNAMES), 0.8, dtype=np.float32), q_def, _JMAP, _QLOW, _QHIGH, upright_established=True, w_s0=1.0, walk_on=False, in_sto=False, imu_tilt_deg=4.0)
    assert float(q_fast[_JMAP["left_knee_joint"]]) == float(q_cur[_JMAP["left_knee_joint"]])
    t3 = SafetyStepResult(SafetyTier.TIER3_STO_BRAKE, "TIER3", np.zeros(3, dtype=np.float32), None, 0.0, 0.0, 1.0, True, False, 1.0, "sto")
    out3 = apply_squat_angular_momentum_polygon_guard_23bb1(t3, com_rel_foot_xy_body=np.zeros(2, dtype=np.float32), lin_vel_body_3d=np.zeros(3, dtype=np.float32), ang_vel_body_3d=np.zeros(3, dtype=np.float32), roll_rad=0.0, pitch_rad=0.0, base_z_m=0.35, jmap=_JMAP, q_low=_QLOW, q_high=_QHIGH)
    assert out3.kp_scale == 0.0 and out3.brake_engaged is False and out3.q_des_override is None
def test_true_supine_gate_and_super_boost_roll() -> None:
    q0, esc, steer, handoff = np.zeros(len(_JNAMES), dtype=np.float32), EarlySupineFlipEscape23BB1(), OnboardCorridorWalkSteer23BB1(), UprightGuardedHandoff23BB1()
    assert float(build_asymmetric_supine_flip_pose_23bb1(q0, _JMAP, _QLOW, _QHIGH, roll_sign=1.0, phase_01=0.3, boost_level=2)[_JMAP["waist_yaw_joint"]]) > 1.7
    for _ in range(13): esc.step(proj_grav_3d=np.array([0.96, 0.20, -0.05]), q_policy_order=q0, qd_policy_order=q0, q_default=q0, joint_name_to_idx=_JMAP, joint_limits_low=_QLOW, joint_limits_high=_QHIGH, s0_latched=False)
    w_side, _, d_side = esc.step(proj_grav_3d=np.array([-0.30, 0.95, -0.05]), q_policy_order=q0, qd_policy_order=q0, q_default=q0, joint_name_to_idx=_JMAP, joint_limits_low=_QLOW, joint_limits_high=_QHIGH, s0_latched=False)
    assert d_side["supine_flipped"] is False and w_side > 0.0
    w_sup, _, d_sup = esc.step(proj_grav_3d=np.array([-0.82, 0.35, -0.10]), q_policy_order=q0, qd_policy_order=q0, q_default=q0, joint_name_to_idx=_JMAP, joint_limits_low=_QLOW, joint_limits_high=_QHIGH, s0_latched=False)
    assert d_sup["supine_flipped"] is True and d_sup["reset_phase_clock"] is True and w_sup == 0.0
    assert float(steer.compute_cmd(None, q0, q0, _JMAP, walk_tick=5, imu_tilt_deg=2.0)[0]) > 0.30 and handoff.latched is False
