"""Wave 0 CPU unit tests for Phase 23B Track B 100% Monte Carlo Convergence (Prone-Roll + C1 Hysteretic De-Blend)."""

from __future__ import annotations

import numpy as np
import pytest

from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.stack_b.phase23b_prone_roll_c1_deblend import (
    TRAIN_SEEDS_P23B_DEADZONE16,
    TRAIN_SEEDS_P23B_HARVEST48,
    USES_PRIVILEGED_PELVIS_Z_23B,
    VAL_SEEDS_P23B_EXTENDED68,
    VAL_SEEDS_P23B_MC100,
    AsymmetricProneEscapeGene23B,
    AsymmetricProneRollEscape23B,
    C1HystereticSoftHandoffConfig23B,
    C1HystereticSoftHandoffController23B,
    build_asymmetric_prone_escape_pose_23b,
    build_candidate_escape_population_23b,
    fuse_soft_moe_with_escape_authority_23b,
    park_all_corridor_obstacles_clear_23b,
    restore_all_corridor_obstacles_23b,
)


def _g1_contract_joint_map_and_limits() -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]
    low = np.array(
        [
            -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
            -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618,
            -2.618, -0.52, -0.52,
            -3.0892, -1.5882, -2.618, -1.0472, -1.97222, -1.61443, -1.61443,
            -3.0892, -2.2515, -2.618, -1.0472, -1.97222, -1.61443, -1.61443,
        ],
        dtype=np.float32,
    )
    high = np.array(
        [
            2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
            2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
            2.618, 0.52, 0.52,
            2.6704, 2.2515, 2.618, 2.0944, 1.97222, 1.61443, 1.61443,
            2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443,
        ],
        dtype=np.float32,
    )
    q_def = np.zeros(29, dtype=np.float32)
    return {nm: i for i, nm in enumerate(names)}, q_def, low, high


def test_p23b_seed_vault_disjointness_for_mc100_and_train64() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_23B is False
    assert len(VAL_SEEDS_P23B_MC100) == 100
    assert len(VAL_SEEDS_P23B_EXTENDED68) == 68
    g_tr = guard_phase21_eval_seeds(TRAIN_SEEDS_P23B_HARVEST48 + TRAIN_SEEDS_P23B_DEADZONE16, mode="train_p21b")
    g_mc = guard_phase21_eval_seeds(VAL_SEEDS_P23B_MC100, mode="val_b")
    assert g_tr["vault_locked_clean"] is True
    assert g_mc["vault_locked_clean"] is True
    assert g_mc["headline_blind_claim_permitted"] is False
    with pytest.raises(ValueError):
        guard_phase21_eval_seeds([9000], mode="val_b")
    with pytest.raises(PermissionError):
        guard_phase21_eval_seeds([10000], mode="val_b")


def test_p23b_c1_hysteretic_handoff_prevents_7916_7922_snap_abort_and_recaptures() -> None:
    jmap, q_stand, _, _ = _g1_contract_joint_map_and_limits()
    q_stand[jmap["left_hip_pitch_joint"]] = -0.10
    q_stand[jmap["left_knee_joint"]] = 0.25
    q_stand[jmap["right_hip_pitch_joint"]] = -0.10
    q_stand[jmap["right_knee_joint"]] = 0.25

    ctrl = C1HystereticSoftHandoffController23B(C1HystereticSoftHandoffConfig23B())
    assert ctrl.USES_PRIVILEGED_PELVIS_Z is False

    # 1. Latch cleanly to full S0 authority (w_s0 = 1.0)
    pg_up = np.array([0.05, 0.0, -0.9987], dtype=np.float32)
    wb_calm = np.zeros(3, dtype=np.float32)
    prev_w = 0.0
    for st in range(25):
        w_s0, _ = ctrl.step(
            step_idx=st,
            proj_grav_3d=pg_up,
            ang_vel_b_3d=wb_calm,
            q_policy_order=q_stand,
            joint_name_to_idx=jmap,
        )
        assert abs(w_s0 - prev_w) <= 0.20
        prev_w = w_s0
    assert ctrl.latched is True
    assert abs(prev_w - 1.0) < 1e-5

    # 2. Simulate 27.5 deg upright balance sway (like seed 7916 / 7922 stepping reflex > 21.5 deg old abort):
    # Must NOT abort because upright hysteresis holds S0 up to 32.5 deg!
    tilt_27p5 = np.deg2rad(27.5)
    pg_sway = np.array([np.sin(tilt_27p5), 0.0, -np.cos(tilt_27p5)], dtype=np.float32)
    for st in range(25, 33):
        w_s0, diag = ctrl.step(
            step_idx=st,
            proj_grav_3d=pg_sway,
            ang_vel_b_3d=np.array([0.0, 1.1, 0.0], dtype=np.float32),
            q_policy_order=q_stand,
            joint_name_to_idx=jmap,
        )
        assert ctrl.latched is True
        assert ctrl.deblend_aborts == 0
        assert abs(w_s0 - 1.0) < 1e-5
        assert diag["deblending"] is False

    # 3. Genuine severe tilt (> 32.5 deg for 3 ticks) triggers SMOOTH C1 reverse-cosine de-blend (NEVER 1-tick 0 snap!)
    tilt_35 = np.deg2rad(35.0)
    pg_severe = np.array([np.sin(tilt_35), 0.0, -np.cos(tilt_35)], dtype=np.float32)
    w_hist: list[float] = [1.0]
    for st in range(33, 39):
        w_s0, _ = ctrl.step(
            step_idx=st,
            proj_grav_3d=pg_severe,
            ang_vel_b_3d=np.array([0.0, 1.8, 0.0], dtype=np.float32),
            q_policy_order=q_stand,
            joint_name_to_idx=jmap,
        )
        w_hist.append(w_s0)
    assert ctrl.deblend_aborts == 1
    assert 0.25 < w_hist[-1] < 0.98
    for a, b in zip(w_hist, w_hist[1:]):
        assert abs(b - a) <= 0.16  # Strictly C1-smooth, zero 1.0 -> 0.0 snap!

    # 4. Live upright re-capture mid-deblend when S0+18B arrest tilt back below 19.5 deg
    tilt_14 = np.deg2rad(14.0)
    pg_recap = np.array([np.sin(tilt_14), 0.0, -np.cos(tilt_14)], dtype=np.float32)
    w_rec, diag_rec = ctrl.step(
        step_idx=40,
        proj_grav_3d=pg_recap,
        ang_vel_b_3d=wb_calm,
        q_policy_order=q_stand,
        joint_name_to_idx=jmap,
    )
    assert ctrl.latched is True
    assert ctrl.recaptures == 1
    assert diag_rec["deblending"] is False
    assert abs(w_rec - w_hist[-1]) <= 0.18


def test_p23b_asymmetric_prone_roll_escape_and_supine_phase_reset() -> None:
    jmap, q_def, q_low, q_high = _g1_contract_joint_map_and_limits()
    pop = build_candidate_escape_population_23b()
    assert len(pop) == 4

    for cand in pop:
        for r_right in (True, False):
            for ph in (0.0, 0.25, 0.50, 0.75, 1.0):
                q_pose = build_asymmetric_prone_escape_pose_23b(
                    q_def,
                    jmap,
                    q_low,
                    q_high,
                    mode=cand.pulse2_mode,
                    pulse_phase_01=ph,
                    roll_over_right=r_right,
                )
                assert q_pose.shape == (29,)
                assert np.all(q_pose >= q_low - 1e-6)
                assert np.all(q_pose <= q_high + 1e-6)

    gene = AsymmetricProneEscapeGene23B(
        first_trigger_streak_steps=4,
        first_pulse_duration_steps=6,
        first_cooldown_steps=2,
        repeat_trigger_streak_steps=3,
        roll_pulse_duration_steps=16,
        supine_release_ticks=2,
    )
    esc = AsymmetricProneRollEscape23B(gene)
    assert esc.USES_PRIVILEGED_PELVIS_Z is False

    # Prone dead-zone leaning slightly right (pg[1] = -0.12 -> should auto-pick roll_over_right = True)
    pg_prone = np.array([0.92, -0.12, -0.37], dtype=np.float32)
    qd_dead = np.full(29, 0.02, dtype=np.float32)

    # Run through Pulse 1 (symmetric tuck) -> cooldown -> Pulse 2 (asymmetric overhead barrel roll)
    saw_symmetric = False
    saw_asymmetric_high_auth = False
    for _ in range(22):
        w_u, q_u, diag = esc.step(
            proj_grav_3d=pg_prone,
            q_policy_order=q_def,
            qd_policy_order=qd_dead,
            q_default=q_def,
            joint_name_to_idx=jmap,
            joint_limits_low=q_low,
            joint_limits_high=q_high,
            s0_latched=False,
        )
        if diag["active_mode"] == "symmetric_tuck":
            saw_symmetric = True
            assert abs(float(q_u[jmap["left_knee_joint"]]) - float(q_u[jmap["right_knee_joint"]])) < 1e-6
        if diag["active_mode"] == "overhead_barrel_roll" and w_u > 0.5:
            saw_asymmetric_high_auth = True
            assert diag["high_authority_escape"] is True
            assert esc.active_roll_over_right is True
            # Drive (left) knee flexed while pivot (right) knee straight axle
            assert abs(float(q_u[jmap["left_knee_joint"]]) - float(q_u[jmap["right_knee_joint"]])) > 0.35
            # Verify Soft-MoE authority fusion prevents learned-router torque dilution
            q_fused, w_fused = fuse_soft_moe_with_escape_authority_23b(
                q_def,
                np.array([0.45, 0.55, 0.0], dtype=np.float32),
                q_u,
                w_unstall_raw=w_u,
                high_authority_escape=True,
                joint_limits_low=q_low,
                joint_limits_high=q_high,
            )
            assert float(w_fused[1]) >= 0.80
            assert np.linalg.norm(q_fused - q_def) > 0.80 * np.linalg.norm(q_u - q_def)

    assert saw_symmetric is True
    assert saw_asymmetric_high_auth is True

    # Simulate torso crossing into supine basin (`pg[0] = -0.65 <= -0.32`): must release & emit phase-clock reset!
    pg_supine = np.array([-0.65, -0.10, -0.75], dtype=np.float32)
    reset_emitted = False
    for _ in range(5):
        _, _, diag_sup = esc.step(
            proj_grav_3d=pg_supine,
            q_policy_order=q_def,
            qd_policy_order=qd_dead,
            q_default=q_def,
            joint_name_to_idx=jmap,
            joint_limits_low=q_low,
            joint_limits_high=q_high,
            s0_latched=False,
        )
        if diag_sup["reset_standup_phase_clock"]:
            reset_emitted = True
    assert esc.supine_flips_completed == 1
    assert reset_emitted is True


def test_p23b_direct_mujoco_obstacle_parking_without_wrapper_attr_names() -> None:
    class _MockModel:
        def __init__(self) -> None:
            # geom 0 = floor (body 0), geom 1 = robot foot (body 2, root 1), geom 2 = corridor pillar (body 3, root 3)
            self.ngeom = 3
            self.geom_bodyid = np.array([0, 2, 3], dtype=np.int32)
            self.body_rootid = np.array([0, 1, 1, 3], dtype=np.int32)
            self.geom_contype = np.array([1, 1, 1], dtype=np.int32)
            self.geom_conaffinity = np.array([1, 1, 1], dtype=np.int32)

    class _MockData:
        def __init__(self) -> None:
            self.mocap_pos = np.array([[2.4, 0.1, 0.0], [1.114, -0.192, 0.0]], dtype=np.float64)

    class _MockEnvNoObsAttr:
        def __init__(self) -> None:
            self.model = _MockModel()
            self.data = _MockData()
            self.torso_bid = 1  # robot root = 1; intentionally NO `obs_mocap_ids` attribute!

    env = _MockEnvNoObsAttr()
    saved = park_all_corridor_obstacles_clear_23b(env, floor_gid=0)

    # All mocap bodies parked far underground; external pillar geom 2 disabled; floor (0) & robot (1) intact!
    assert np.all(env.data.mocap_pos[:, 2] <= -9.9)
    assert int(env.model.geom_contype[0]) == 1
    assert int(env.model.geom_contype[1]) == 1
    assert int(env.model.geom_contype[2]) == 0
    assert int(env.model.geom_conaffinity[2]) == 0

    restore_all_corridor_obstacles_23b(env, saved)
    assert np.allclose(env.data.mocap_pos[1], [1.114, -0.192, 0.0])
    assert int(env.model.geom_contype[2]) == 1
    assert int(env.model.geom_conaffinity[2]) == 1
