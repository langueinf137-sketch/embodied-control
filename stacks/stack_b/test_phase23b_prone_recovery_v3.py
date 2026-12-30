"""Wave 0 CPU unit tests for Phase 23B-v3 Track B upright guard, compound supine flip & walk S0 lock."""
from __future__ import annotations
import numpy as np
from stacks.stack_b.phase23b_prone_recovery_v3 import (
    USES_PRIVILEGED_PELVIS_Z_23B_V3, VAL_SEEDS_P23B_MC100_V3, CompoundSupineFlipEscape23BV3,
    UprightGuardedHandoff23BV3, build_compound_frog_barrel_flip_pose_23bv3,
)

def _jmap() -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    names = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_elbow_joint", "right_elbow_joint"]
    n = len(names)
    return {k: i for i, k in enumerate(names)}, np.zeros(n, dtype=np.float32), np.full(n, -2.8, dtype=np.float32), np.full(n, 2.8, dtype=np.float32)

def test_post75_upright_guard_and_walk_lock_prevent_aborts() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_23B_V3 is False and len(VAL_SEEDS_P23B_MC100_V3) == 100
    jmap, q, _, _ = _jmap()
    ctrl = UprightGuardedHandoff23BV3()
    for st in range(75, 81):
        w, _ = ctrl.step(step_idx=st, proj_grav_3d=np.array([0.0, 0.0, -1.0]), ang_vel_b_3d=np.zeros(3), q_policy_order=q, joint_name_to_idx=jmap)
    assert ctrl.latched and w > 0.0
    w2, d2 = ctrl.step(step_idx=81, proj_grav_3d=np.array([0.46, 0.0, -0.88]), ang_vel_b_3d=np.zeros(3), q_policy_order=q, joint_name_to_idx=jmap)
    assert ctrl.latched and d2["deblend_aborts"] == 0 and w2 > 0.0
    w3, _ = ctrl.step(step_idx=120, proj_grav_3d=np.array([0.55, 0.0, -0.83]), ang_vel_b_3d=np.zeros(3), q_policy_order=q, joint_name_to_idx=jmap, lock_s0=True)
    assert w3 == 1.0 and ctrl.walk_locked

def test_compound_flip_preserves_20tick_pulse1_and_resets_clock_on_supine() -> None:
    jmap, q, lo, hi = _jmap()
    assert np.all(build_compound_frog_barrel_flip_pose_23bv3(q, jmap, lo, hi, roll_over_right=True, phase_01=0.2) >= lo)
    assert np.all(build_compound_frog_barrel_flip_pose_23bv3(q, jmap, lo, hi, roll_over_right=False, phase_01=0.7) <= hi)
    esc = CompoundSupineFlipEscape23BV3()
    for _ in range(18):
        w0, _, _ = esc.step(proj_grav_3d=np.array([0.88, 0.0, -0.47]), q_policy_order=q, qd_policy_order=np.zeros_like(q), q_default=q, joint_name_to_idx=jmap, joint_limits_low=lo, joint_limits_high=hi, s0_latched=False)
    assert w0 == 0.0 and esc.pulses_triggered == 0
    esc.p1.pulses_triggered, esc.p1.active_pulse_step, esc.p1.cooldown, esc.p2_step, esc.extra_pulses, esc.supine_streak = 1, -1, 0, 10, 1, 1
    w, _, diag = esc.step(proj_grav_3d=np.array([-0.45, 0.0, -0.89]), q_policy_order=q, qd_policy_order=np.zeros_like(q), q_default=q, joint_name_to_idx=jmap, joint_limits_low=lo, joint_limits_high=hi, s0_latched=False)
    assert w == 0.0 and diag["reset_phase_clock"] is True and diag["supine_flipped"] is True
