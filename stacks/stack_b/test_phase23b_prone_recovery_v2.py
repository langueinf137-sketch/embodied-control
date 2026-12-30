"""Wave 0 CPU unit tests for Phase 23B-v2 Track B upright-guarded handoff & early supine flip."""
from __future__ import annotations
import numpy as np
from stacks.stack_b.phase23b_prone_recovery_v2 import (
    USES_PRIVILEGED_PELVIS_Z_23B_V2, VAL_SEEDS_P23B_MC100_V2, EarlySupineFlipEscape23BV2,
    UprightGuardedHandoff23BV2, build_asymmetric_supine_flip_pose_23bv2,
)

def _jmap() -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    names = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "waist_yaw_joint", "waist_roll_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
    n = len(names)
    return {k: i for i, k in enumerate(names)}, np.zeros(n, dtype=np.float32), np.full(n, -2.5, dtype=np.float32), np.full(n, 2.5, dtype=np.float32)

def test_upright_guard_suppresses_post_standing_deblend_abort() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_23B_V2 is False and len(VAL_SEEDS_P23B_MC100_V2) == 100
    jmap, q, _, _ = _jmap()
    ctrl = UprightGuardedHandoff23BV2()
    for st in range(22):
        w, _ = ctrl.step(step_idx=st, proj_grav_3d=np.array([0.0, 0.0, -1.0]), ang_vel_b_3d=np.zeros(3), q_policy_order=q, joint_name_to_idx=jmap)
    assert ctrl.latched and ctrl.upright_established and w > 0.0
    w2, d2 = ctrl.step(step_idx=23, proj_grav_3d=np.array([0.41, 0.0, -0.91]), ang_vel_b_3d=np.zeros(3), q_policy_order=q, joint_name_to_idx=jmap)
    assert ctrl.latched and d2["deblend_aborts"] == 0 and w2 > 0.0

def test_early_supine_flip_pulse2_resets_phase_clock_on_supine_entry() -> None:
    jmap, q, lo, hi = _jmap()
    q_pose = build_asymmetric_supine_flip_pose_23bv2(q, jmap, lo, hi, roll_sign=1.0, phase_01=0.3)
    assert np.all(q_pose >= lo) and np.all(q_pose <= hi)
    esc = EarlySupineFlipEscape23BV2()
    esc.base.pulses_triggered, esc.base.active_pulse_step = 2, 4
    w, _, diag = esc.step(proj_grav_3d=np.array([-0.45, 0.0, -0.89]), q_policy_order=q, qd_policy_order=np.zeros_like(q), q_default=q, joint_name_to_idx=jmap, joint_limits_low=lo, joint_limits_high=hi, s0_latched=False)
    assert w == 0.0 and diag["reset_phase_clock"] is True and diag["supine_flipped"] is True
