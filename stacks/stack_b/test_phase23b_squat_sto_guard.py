"""Wave 0 CPU unit tests for Phase 23B-B1 Track B native-pillar walk steering & squat angular-momentum polygon guard."""
from __future__ import annotations
import numpy as np
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.stack_b.phase23b_squat_sto_guard import USES_PRIVILEGED_OBSTACLE_POSE_23B_B1, USES_PRIVILEGED_PELVIS_Z_23B_B1, VAL_SEEDS_P23B_MC100_B1, EarlySupineFlipEscape23BB1, OnboardCorridorWalkSteer23BB1, UprightGuardedHandoff23BB1, apply_squat_angular_momentum_polygon_guard_23bb1
from stacks.stack_b.safety_fsm import SafetyStepResult, SafetyTier

def _jmap() -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    names = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_pitch_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "right_ankle_pitch_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
    return {k: i for i, k in enumerate(names)}, np.zeros(len(names), dtype=np.float32), np.full(len(names), -2.5, dtype=np.float32), np.full(len(names), 2.5, dtype=np.float32)

def test_p23b_b1_zero_privilege_handoff_lock_and_rgb_corridor_steer() -> None:
    assert not USES_PRIVILEGED_PELVIS_Z_23B_B1 and not USES_PRIVILEGED_OBSTACLE_POSE_23B_B1
    g = guard_phase21_eval_seeds(VAL_SEEDS_P23B_MC100_B1, mode="val_b")
    assert g["seed_count"] == 100 and g["vault_locked_clean"] is True
    jmap, q, lo, hi = _jmap()
    ctrl, esc, steer = UprightGuardedHandoff23BB1(), EarlySupineFlipEscape23BB1(), OnboardCorridorWalkSteer23BB1()
    w_lk, _ = ctrl.step(step_idx=320, proj_grav_3d=np.array([0.65, 0.0, -0.76]), ang_vel_b_3d=np.zeros(3), q_policy_order=q, joint_name_to_idx=jmap, lock_s0=True)
    assert w_lk == 1.0 and ctrl.latched
    esc.base.pulses_triggered, esc.base.active_pulse_step = 2, 4
    _, _, u_d = esc.step(proj_grav_3d=np.array([-0.45, 0.0, -0.89]), q_policy_order=q, qd_policy_order=np.zeros_like(q), q_default=q, joint_name_to_idx=jmap, joint_limits_low=lo, joint_limits_high=hi, s0_latched=False)
    assert u_d["reset_phase_clock"] is True and u_d["supine_flipped"] is True
    rail_rgb = np.full((96, 128, 3), 120, dtype=np.uint8); rail_rgb[40:80, 40:90] = np.array([64, 115, 166], dtype=np.uint8)
    assert np.allclose(steer.compute_cmd(rail_rgb, q, q, jmap, walk_tick=0, imu_tilt_deg=2.0), np.array([0.35, 0.0, 0.0], dtype=np.float32), atol=1e-6)
    obs_rgb = np.full((96, 128, 3), 120, dtype=np.uint8); obs_rgb[36:84, 72:102] = np.array([25, 87, 220], dtype=np.uint8)
    cmd = steer.compute_cmd(obs_rgb, q, q, jmap, walk_tick=0, imu_tilt_deg=2.0)
    assert abs(float(cmd[0]) - 0.35) < 1e-6 and float(cmd[1]) > 0.15 and float(cmd[2]) > 0.45

def test_p23b_b1_squat_angular_momentum_and_polygon_guard_preserves_settle_and_tier3() -> None:
    jmap, q, lo, hi = _jmap()
    t2_mid = SafetyStepResult(SafetyTier.TIER2_SS2_SS1_SQUAT, "Tier2", np.zeros(3, dtype=np.float32), q.copy(), 0.92, 2.8, 2.4, False, False, 0.65, "squat")
    assert np.allclose(apply_squat_angular_momentum_polygon_guard_23bb1(t2_mid, com_rel_foot_xy_body=np.array([0.025, 0.0]), lin_vel_body_3d=np.zeros(3), ang_vel_body_3d=np.zeros(3), roll_rad=0.0, pitch_rad=0.0, base_z_m=0.45, jmap=jmap, q_low=lo, q_high=hi).q_des_override, q, atol=1e-6)
    r_back = apply_squat_angular_momentum_polygon_guard_23bb1(t2_mid, com_rel_foot_xy_body=np.array([-0.045, 0.0]), lin_vel_body_3d=np.array([-0.18, 0.0, 0.0]), ang_vel_body_3d=np.array([0.0, -0.95, 0.0]), roll_rad=0.0, pitch_rad=-0.22, base_z_m=0.42, jmap=jmap, q_low=lo, q_high=hi)
    assert float(r_back.q_des_override[jmap["waist_pitch_joint"]]) > 0.12 and float(r_back.q_des_override[jmap["left_knee_joint"]]) < 0.0
    t2_bot = SafetyStepResult(SafetyTier.TIER2_SS2_SS1_SQUAT, "Tier2", np.zeros(3, dtype=np.float32), q.copy(), 0.92, 2.8, 2.4, False, False, 1.0, "squat")
    assert np.allclose(apply_squat_angular_momentum_polygon_guard_23bb1(t2_bot, com_rel_foot_xy_body=np.array([0.075, 0.0]), lin_vel_body_3d=np.array([0.02, 0.0, 0.0]), ang_vel_body_3d=np.array([0.0, 0.10, 0.0]), roll_rad=0.0, pitch_rad=0.67, base_z_m=0.23, jmap=jmap, q_low=lo, q_high=hi).q_des_override, q, atol=1e-6)
    t3 = SafetyStepResult(SafetyTier.TIER3_STO_BRAKE, "Tier3", np.zeros(3, dtype=np.float32), q.copy(), 0.30, 0.0, 1.5, True, False, 1.0, "sto")
    r_t3 = apply_squat_angular_momentum_polygon_guard_23bb1(t3, com_rel_foot_xy_body=np.array([-0.08, 0.0]), lin_vel_body_3d=np.array([-0.3, 0.0, 0.0]), ang_vel_body_3d=np.array([0.0, -1.2, 0.0]), roll_rad=0.0, pitch_rad=-0.4, base_z_m=0.30, jmap=jmap, q_low=lo, q_high=hi)
    assert r_t3.kp_scale == 0.0 and not r_t3.brake_engaged and np.allclose(r_t3.q_des_override, q, atol=1e-6)
