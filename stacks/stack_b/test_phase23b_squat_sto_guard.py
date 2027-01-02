"""Wave 0 unit tests for Phase 23B-B13 FK crouch extension (7962), pre-STO CoM settle (7902), and Pulse-3 unjam."""
from __future__ import annotations
import numpy as np
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.stack_b.phase23b_squat_sto_guard import EarlySupineFlipEscape23BB1, TRAIN_P21B_FT_SEEDS_23BB13, TRAIN_P21B_SEL_SEEDS_23BB13, USES_PRIVILEGED_OBSTACLE_POSE_23B_B1, USES_PRIVILEGED_PELVIS_Z_23B_B1, apply_pre_sto_com_centering_trim_23bb1, apply_squat_angular_momentum_polygon_guard_23bb1, apply_upright_crouch_extension_trim_23bb1
from stacks.stack_b.safety_fsm import SafetyStepResult, SafetyTier
_JNAMES = ("left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint", "left_wrist_yaw_joint")
_JMAP, _QLOW, _QHIGH = {n: i for i, n in enumerate(_JNAMES)}, np.full(len(_JNAMES), -3.0, dtype=np.float32), np.full(len(_JNAMES), 3.0, dtype=np.float32)
def test_fk_crouch_trim_pre_sto_settle_and_pulse3_unjam() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_23B_B1 is False and USES_PRIVILEGED_OBSTACLE_POSE_23B_B1 is False
    assert set(TRAIN_P21B_FT_SEEDS_23BB13).isdisjoint(TRAIN_P21B_SEL_SEEDS_23BB13)
    assert guard_phase21_eval_seeds(list(TRAIN_P21B_FT_SEEDS_23BB13) + list(TRAIN_P21B_SEL_SEEDS_23BB13), mode="train_p21b")["vault_locked_clean"] is True
    q_def = np.zeros(len(_JNAMES), dtype=np.float32); q_def[_JMAP["left_knee_joint"]] = q_def[_JMAP["right_knee_joint"]] = 0.30
    q_tall = q_def.copy(); q_tall[_JMAP["left_knee_joint"]] = q_tall[_JMAP["right_knee_joint"]] = 0.22
    assert np.allclose(apply_upright_crouch_extension_trim_23bb1(q_tall, q_tall, np.zeros_like(q_tall), q_def, _JMAP, _QLOW, _QHIGH, imu_tilt_deg=3.0), q_tall, atol=1e-6)
    q_cr, qd_wr = q_def.copy(), np.zeros(len(_JNAMES), dtype=np.float32); q_cr[_JMAP["left_knee_joint"]] = q_cr[_JMAP["right_knee_joint"]] = 0.62; qd_wr[_JMAP["left_wrist_yaw_joint"]] = 3.5
    q_up = apply_upright_crouch_extension_trim_23bb1(q_cr, q_cr, qd_wr, q_def, _JMAP, _QLOW, _QHIGH, upright_established=False, s0_full_ticks=15, imu_tilt_deg=9.8)
    assert float(q_up[_JMAP["left_knee_joint"]]) < 0.42 and float(q_up[_JMAP["left_hip_pitch_joint"]]) > 0.08
    q_sto = apply_pre_sto_com_centering_trim_23bb1(q_def, com_rel_x_m=-0.051, imu_tilt_deg=0.5, jmap=_JMAP, q_low=_QLOW, q_high=_QHIGH)
    assert float(q_sto[_JMAP["left_ankle_pitch_joint"]]) < -0.05 and float(q_sto[_JMAP["waist_pitch_joint"]]) > 0.08
    q0 = np.zeros(len(_JNAMES), dtype=np.float32); q0[_JMAP["left_knee_joint"]] = q0[_JMAP["right_knee_joint"]] = 1.64
    out_b = apply_squat_angular_momentum_polygon_guard_23bb1(SafetyStepResult(SafetyTier.TIER2_SS2_SS1_SQUAT, "TIER2", np.zeros(3, dtype=np.float32), q0, 1.0, 1.0, 1.0, False, False, 1.0, "sq"), com_rel_foot_xy_body=np.array([-0.063, 0.0], dtype=np.float32), lin_vel_body_3d=np.zeros(3, dtype=np.float32), ang_vel_body_3d=np.zeros(3, dtype=np.float32), roll_rad=0.0, pitch_rad=0.0, base_z_m=0.45, jmap=_JMAP, q_low=_QLOW, q_high=_QHIGH)
    assert out_b.q_des_override is not None and float(out_b.q_des_override[_JMAP["left_hip_pitch_joint"]]) <= 0.0
    esc = EarlySupineFlipEscape23BB1(); esc.base.pulses_triggered, esc.flip_sign, esc.base.stall_streak = 2, 1.0, 11
    esc.step(proj_grav_3d=np.array([0.55, 0.65, -0.15], dtype=np.float32), q_policy_order=q_def, qd_policy_order=np.zeros_like(q_def), q_default=q_def, joint_name_to_idx=_JMAP, joint_limits_low=_QLOW, joint_limits_high=_QHIGH, s0_latched=False)
    assert esc.base.pulses_triggered == 3 and esc.flip_sign == -1.0
