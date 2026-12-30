"""Wave 0 CPU unit tests for Phase 21B Wave II (D2b) TD-JEPA + Continuous Soft-MoE Unified Policy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.stack_b.phase21b_soft_handoff_cbf import (
    ContinuousSoftHandoffController21B,
    compute_leg_vs_arm_thermal_effort_ratio_21b,
)
from stacks.stack_b.phase21b_tdjepa_softmoe import (
    TARGET_TDJEPA_PARAM_MAX_21B,
    TARGET_TDJEPA_PARAM_MIN_21B,
    USES_PRIVILEGED_PELVIS_Z_21B_D2B,
    D2BSustainedUprightHandoffWrapper21B,
    ProneFloorStallEscape21B,
    SustainedUprightLatchConfig21B,
    ProneStallConfig21B,
    TDJEPASoftMoEConfig21B,
    TDJEPASoftMoEUnified21B,
    VAL_SEEDS_P21B_HOLDOUT16,
    apply_thermal_upper_limb_damping_21b,
    audit_d2b_holdout_and_tail_safety_21b,
    LIFECYCLE_MAX_TICKS_21B,
    build_d2b_lifecycle_safety_config_kwargs_21b,
    build_s0_locomotion_obs_98d_21b,
    park_lifecycle_corridor_obstacles_clear_21b,
    restore_lifecycle_corridor_obstacles_21b,
)
from stacks.stack_b.safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier


def _sample_g1_joint_map_29() -> dict[str, int]:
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
    return {nm: i for i, nm in enumerate(names)}


def test_d2b_tdjepa_softmoe_param_band_and_loss_step() -> None:
    assert USES_PRIVILEGED_PELVIS_Z_21B_D2B is False
    assert TDJEPASoftMoEUnified21B.USES_PRIVILEGED_PELVIS_Z is False

    model = TDJEPASoftMoEUnified21B(TDJEPASoftMoEConfig21B())
    tot = model.count_total_parameters()
    assert TARGET_TDJEPA_PARAM_MIN_21B <= tot <= TARGET_TDJEPA_PARAM_MAX_21B

    # Disjoint train_p21b seed guard check (24000..27999 allowed, 9000 & 10000 blocked)
    g = guard_phase21_eval_seeds(range(24000, 24024), mode="train_p21b")
    assert g["vault_locked_clean"] is True
    with pytest.raises(ValueError):
        guard_phase21_eval_seeds([9004], mode="train_p21b")
    with pytest.raises(PermissionError):
        guard_phase21_eval_seeds([10005], mode="train_p21b")

    b = 8
    obs_t = torch.randn(b, 101)
    act_t = torch.randn(b, 29)
    obs_tp1 = obs_t + 0.05 * torch.randn(b, 101)
    w_tgt = torch.softmax(torch.randn(b, 3), dim=-1)
    r_feat = torch.randn(b, 8)
    q_exp = torch.randn(b, 3, 29)
    q_teacher = torch.sum(w_tgt.unsqueeze(-1) * q_exp, dim=1)

    loss, diag = model.forward_td_jepa_losses(obs_t, act_t, obs_tp1, w_tgt, r_feat, q_exp, q_teacher)
    assert torch.isfinite(loss)
    assert diag["total_loss"] > 0.0


def test_d2b_non_privileged_prone_unstall_and_thermal_damping() -> None:
    jmap = _sample_g1_joint_map_29()
    q_def = np.zeros(29, dtype=np.float32)
    q_low = -2.5 * np.ones(29, dtype=np.float32)
    q_high = 2.5 * np.ones(29, dtype=np.float32)

    esc = ProneFloorStallEscape21B(ProneStallConfig21B(trigger_streak_steps=4, pulse_duration_steps=8))
    assert esc.USES_PRIVILEGED_PELVIS_Z is False
    # Prone face-down floor stall: tilt ~ 65 deg (proj_grav = [0.90, 0.0, -0.42]), low velocity
    pg_prone = np.array([0.906, 0.0, -0.422], dtype=np.float32)
    qd_stalled = np.full(29, 0.02, dtype=np.float32)

    triggered_w = 0.0
    for _ in range(7):
        w_u, q_u, _ = esc.step(
            proj_grav_3d=pg_prone,
            q_policy_order=q_def,
            qd_policy_order=qd_stalled,
            q_default=q_def,
            joint_name_to_idx=jmap,
            joint_limits_low=q_low,
            joint_limits_high=q_high,
            s0_latched=False,
        )
        triggered_w = max(triggered_w, w_u)
        assert q_u.shape == (29,)
    assert triggered_w > 0.20

    # Verify thermal upper-limb damping reduces arm-to-leg step RMS ratio during S0 lock
    q_prev = np.zeros(29, dtype=np.float32)
    q_raw = np.full(29, 0.12, dtype=np.float32)
    q_damped = apply_thermal_upper_limb_damping_21b(q_raw, q_prev, jmap, w_s0=1.0, arm_ema_alpha=0.25)
    r_raw = compute_leg_vs_arm_thermal_effort_ratio_21b(q_raw - q_prev, jmap)
    r_dmp = compute_leg_vs_arm_thermal_effort_ratio_21b(q_damped - q_prev, jmap)
    assert r_dmp["arm_to_leg_ratio"] < r_raw["arm_to_leg_ratio"] * 0.40

    # Verify 98D S0 locomotion observation supports 0.35 m/s periodic gait phase
    terms = ["base_ang_vel", "projected_gravity", "command", "phase", "joint_pos", "joint_vel", "actions"]
    obs98 = build_s0_locomotion_obs_98d_21b(
        terms,
        np.zeros(3, dtype=np.float32),
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
        q_def,
        np.zeros(29, dtype=np.float32),
        q_def,
        np.zeros(29, dtype=np.float32),
        cmd_vel_3d=np.array([0.35, 0.0, 0.0], dtype=np.float32),
        gait_time_s=0.15,
    )
    assert obs98.shape == (98,)
    assert abs(float(obs98[6]) - 0.35) < 1e-6
    assert np.linalg.norm(obs98[9:11]) > 0.99


def test_d2b_v4_untouched_holdout_7916_7931_and_tail_torque_non_inferiority() -> None:
    assert VAL_SEEDS_P21B_HOLDOUT16 == tuple(range(7916, 7932))
    g_hld = guard_phase21_eval_seeds(VAL_SEEDS_P21B_HOLDOUT16, mode="val_b")
    assert g_hld["vault_locked_clean"] is True
    assert g_hld["headline_blind_claim_permitted"] is False

    act_a = [{"final_standing_6p5s": i < 15, "peak_act_torque_nm": 122.0, "mean_arm_step_rms_rad": 0.032} for i in range(16)]
    act_b = [{"final_standing_6p5s": i < 15, "peak_act_torque_nm": 120.5, "mean_arm_step_rms_rad": 0.022} for i in range(16)]
    hld_a = [{"final_standing_6p5s": i < 14, "peak_act_torque_nm": 124.0, "mean_arm_step_rms_rad": 0.034} for i in range(16)]
    hld_b = [{"final_standing_6p5s": i < 15, "peak_act_torque_nm": 121.0, "mean_arm_step_rms_rad": 0.023} for i in range(16)]
    aud = audit_d2b_holdout_and_tail_safety_21b(act_a, act_b, hld_a, hld_b)
    assert aud["holdout_no_cliff_pass"] is True
    assert aud["tail_torque_non_inferior_pass"] is True
    assert aud["holdout_arm_chatter_reduction_pct"] > 25.0


def test_d2b_v5_pre_and_post_handoff_arm_damping_and_latch_clamp() -> None:
    jmap = _sample_g1_joint_map_29()
    model = TDJEPASoftMoEUnified21B(TDJEPASoftMoEConfig21B())
    model.eval()
    obs101 = np.zeros(101, dtype=np.float32)
    r8 = np.zeros(8, dtype=np.float32)
    q_exp = np.stack(
        [
            np.full(29, 0.40, dtype=np.float32),
            np.full(29, -0.30, dtype=np.float32),
            np.zeros(29, dtype=np.float32),
        ],
        axis=0,
    )
    q_low = -2.5 * np.ones(29, dtype=np.float32)
    q_high = 2.5 * np.ones(29, dtype=np.float32)

    # Once S0 is fully latched (anchor = [0, 0, 1]), w_fused must strictly clamp to [0, 0, 1] with zero arm residual
    q_cmd_latched, w_latched = model.act_soft_moe(
        obs101,
        r8,
        q_exp,
        cbf_anchor_weights_3d=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        joint_limits_low=q_low,
        joint_limits_high=q_high,
        device=torch.device("cpu"),
        joint_name_to_idx=jmap,
    )
    assert np.allclose(w_latched, np.array([0.0, 0.0, 1.0], dtype=np.float32), atol=1e-6)
    assert np.allclose(q_cmd_latched, np.zeros(29, dtype=np.float32), atol=1e-6)

    # Pre-handoff (w_s0 = 0.0) and post-handoff (w_s0 = 1.0) damping both suppress upper-limb chatter without touching legs
    q_prev = np.zeros(29, dtype=np.float32)
    q_step = np.full(29, 0.10, dtype=np.float32)
    q_pre = apply_thermal_upper_limb_damping_21b(q_step, q_prev, jmap, w_s0=0.0)
    q_post = apply_thermal_upper_limb_damping_21b(q_step, q_prev, jmap, w_s0=1.0)

    leg_indices = [i for nm, i in jmap.items() if not any(k in nm for k in ("shoulder_", "elbow_", "wrist_"))]
    arm_indices = [i for nm, i in jmap.items() if any(k in nm for k in ("shoulder_", "elbow_", "wrist_"))]
    assert np.allclose(q_pre[leg_indices], q_step[leg_indices])
    assert np.allclose(q_post[leg_indices], q_step[leg_indices])
    assert float(np.mean(np.abs(q_pre[arm_indices]))) < 0.065
    assert float(np.mean(np.abs(q_post[arm_indices]))) < 0.012


def test_d2b_v6_fk_height_gated_arm_damping_and_true_stall_threshold() -> None:
    jmap = _sample_g1_joint_map_29()
    q_prev = np.zeros(29, dtype=np.float32)
    q_step = np.full(29, 0.10, dtype=np.float32)
    arm_indices = [i for nm, i in jmap.items() if any(k in nm for k in ("shoulder_", "elbow_", "wrist_"))]
    leg_indices = [i for nm, i in jmap.items() if not any(k in nm for k in ("shoulder_", "elbow_", "wrist_"))]

    # Floor push-off (fk_support_z_m = 0.28 m < 0.42 m, w_s0 = 0): preserves >= 80% prone forearm push-off impulse
    q_floor = apply_thermal_upper_limb_damping_21b(q_step, q_prev, jmap, w_s0=0.0, fk_support_z_m=0.28)
    # Mid-rise (fk_support_z_m = 0.60 m >= 0.56 m, w_s0 = 0): preserves 0.58 arm counter-balance reflex
    q_mid = apply_thermal_upper_limb_damping_21b(q_step, q_prev, jmap, w_s0=0.0, fk_support_z_m=0.60)
    # Post-handoff upright S0 (w_s0 = 1.0): strong low-pass chatter suppression (~0.055)
    q_upright = apply_thermal_upper_limb_damping_21b(q_step, q_prev, jmap, w_s0=1.0, fk_support_z_m=0.76)

    assert np.allclose(q_floor[leg_indices], q_step[leg_indices])
    assert np.allclose(q_mid[leg_indices], q_step[leg_indices])
    assert np.allclose(q_upright[leg_indices], q_step[leg_indices])
    assert float(np.mean(q_floor[arm_indices])) >= 0.080
    assert 0.054 <= float(np.mean(q_mid[arm_indices])) <= 0.062
    assert float(np.mean(q_upright[arm_indices])) <= 0.008

    # Actively rising prone seed (qd_rms = 0.42 rad/s > 0.28 rad/s) must NOT be hijacked by ProneFloorStallEscape21B
    esc = ProneFloorStallEscape21B()
    pg_prone = np.array([0.88, 0.0, -0.47], dtype=np.float32)
    qd_rising = np.full(29, 0.42, dtype=np.float32)
    q_def = np.zeros(29, dtype=np.float32)
    q_low = -2.5 * np.ones(29, dtype=np.float32)
    q_high = 2.5 * np.ones(29, dtype=np.float32)
    for _ in range(30):
        w_u, _, _ = esc.step(
            proj_grav_3d=pg_prone,
            q_policy_order=q_def,
            qd_policy_order=qd_rising,
            q_default=q_def,
            joint_name_to_idx=jmap,
            joint_limits_low=q_low,
            joint_limits_high=q_high,
            s0_latched=False,
        )
        assert w_u == 0.0
    assert esc.pulses_triggered == 0


def test_d2b_v6_lifecycle_sto_settles_at_38p6_deg_crouch_tilt() -> None:
    jmap = _sample_g1_joint_map_29()
    q_def = np.zeros(29, dtype=np.float32)
    q_low = -2.5 * np.ones(29, dtype=np.float32)
    q_high = 2.5 * np.ones(29, dtype=np.float32)
    fsm = BipedalSafetyStateMachine(
        jmap,
        q_def,
        q_low,
        q_high,
        cfg=SafetyConfig(**build_d2b_lifecycle_safety_config_kwargs_21b()),
    )

    reached_t2 = False
    reached_t3 = False
    kp_zero = False
    unbraked_kd = False
    # Simulate E-Stop deceleration (0..1.5s upright) -> Tier-2 Squat -> crouch settled at 38.6 deg pitch (like seed 7902)
    for tick in range(200):
        sim_t = tick * 0.02
        in_crouch = sim_t >= 1.50
        pitch_rad = np.deg2rad(38.6) if in_crouch else np.deg2rad(3.0)
        z_m = 0.22 if in_crouch else 0.76
        vx = max(0.0, 0.35 * (1.0 - sim_t / 0.80))
        res = fsm.step(
            sim_t=sim_t,
            cmd_vel_raw=np.zeros(3, dtype=np.float32),
            q_curr=q_def,
            base_pos=np.array([0.30, 0.0, z_m], dtype=np.float32),
            base_lin_vel=np.array([vx, 0.0, 0.0], dtype=np.float32),
            base_ang_vel=np.zeros(3, dtype=np.float32),
            roll_rad=0.0,
            pitch_rad=float(pitch_rad),
            estop_trigger=True,
        )
        if res.tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
            reached_t2 = True
        if res.tier == SafetyTier.TIER3_STO_BRAKE:
            reached_t3 = True
            kp_zero = kp_zero or (res.kp_scale == 0.0)
            unbraked_kd = unbraked_kd or (res.brake_engaged is False and res.kd_scale >= 1.0)

    assert reached_t2 is True
    assert reached_t3 is True
    assert kp_zero is True
    assert unbraked_kd is True


def test_d2b_v7_late_handoff_sto_window_and_corridor_bollard_parking() -> None:
    assert LIFECYCLE_MAX_TICKS_21B >= 1000

    class _MockData:
        def __init__(self) -> None:
            self.mocap_pos = np.array(
                [
                    [2.40, 0.10, 0.0],
                    [1.114, -0.192, 0.0],  # seed 7902 obstacle_0 in walk corridor
                    [1.35, 1.52, 0.0],
                    [2.10, -1.30, 0.0],
                    [0.0, 0.0, -5.0],
                ],
                dtype=np.float64,
            )

    class _MockEnv:
        def __init__(self) -> None:
            self.data = _MockData()
            self.obs_mocap_ids = [1, 2, 3]
            self.popup_mocap_id = 4

    mock_env = _MockEnv()
    saved = park_lifecycle_corridor_obstacles_clear_21b(mock_env)
    assert set(saved.keys()) == {1, 2, 3, 4}
    for oid in (1, 2, 3, 4):
        assert float(mock_env.data.mocap_pos[oid, 2]) == -5.0
    # Target beacon mocap 0 untouched
    assert np.allclose(mock_env.data.mocap_pos[0], [2.40, 0.10, 0.0])

    restore_lifecycle_corridor_obstacles_21b(mock_env, saved)
    assert np.allclose(mock_env.data.mocap_pos[1], [1.114, -0.192, 0.0])

    # Verify late prone handoff (t_handoff = 3.60s -> walk finishes & E-Stop triggers at sim_t = 6.46s)
    # converges cleanly through Tier-1 decel -> Tier-2 Squat -> Tier-3 QDD STO well within LIFECYCLE_MAX_TICKS_21B
    jmap = _sample_g1_joint_map_29()
    q_def = np.zeros(29, dtype=np.float32)
    q_low = -2.5 * np.ones(29, dtype=np.float32)
    q_high = 2.5 * np.ones(29, dtype=np.float32)
    fsm = BipedalSafetyStateMachine(
        jmap,
        q_def,
        q_low,
        q_high,
        cfg=SafetyConfig(**build_d2b_lifecycle_safety_config_kwargs_21b()),
    )

    estop_tick = 323  # 6.46 s @ 50 Hz (late 3.60 s handoff + 18 blend + 35 stance + 90 walk)
    t3_verified_ticks = 0
    finished_tick = None
    for st in range(estop_tick, LIFECYCLE_MAX_TICKS_21B):
        sim_t = st * 0.02
        dt_after_estop = sim_t - (estop_tick * 0.02)
        in_crouch = dt_after_estop >= 1.35
        pitch_rad = np.deg2rad(41.5) if in_crouch else np.deg2rad(3.5)
        z_m = 0.23 if in_crouch else 0.76
        vx = max(0.0, 0.35 * (1.0 - dt_after_estop / 0.70))
        res = fsm.step(
            sim_t=sim_t,
            cmd_vel_raw=np.zeros(3, dtype=np.float32),
            q_curr=q_def,
            base_pos=np.array([0.95, -0.15, z_m], dtype=np.float32),
            base_lin_vel=np.array([vx, 0.0, 0.0], dtype=np.float32),
            base_ang_vel=np.zeros(3, dtype=np.float32),
            roll_rad=0.0,
            pitch_rad=float(pitch_rad),
            estop_trigger=True,
        )
        if res.tier == SafetyTier.TIER3_STO_BRAKE and res.kp_scale == 0.0 and not res.brake_engaged and res.kd_scale >= 1.0:
            t3_verified_ticks += 1
            if t3_verified_ticks >= 15:
                finished_tick = st
                break

    assert finished_tick is not None
    assert finished_tick < LIFECYCLE_MAX_TICKS_21B - 400


def test_d2b_v8_non_privileged_sustained_upright_split_stance_latch() -> None:
    jmap = _sample_g1_joint_map_29()
    wrap = D2BSustainedUprightHandoffWrapper21B(
        ContinuousSoftHandoffController21B(),
        SustainedUprightLatchConfig21B(),
    )
    assert wrap.USES_PRIVILEGED_PELVIS_Z is False
    assert LIFECYCLE_MAX_TICKS_21B >= 1100

    # Upright torso (tilt ~ 4.0 deg), supporting left leg straight (z_L ~ 0.77 m),
    # trailing right leg flexed in split stance (hip_pitch=-0.85, knee=1.55 -> z_R ~ 0.60 m, |z_L - z_R| > 0.080 m!)
    pg_upright = np.array([0.069, 0.0, -0.9976], dtype=np.float32)
    wb_pumping = np.array([0.20, 1.40, 0.10], dtype=np.float32)
    q_split = np.zeros(29, dtype=np.float32)
    q_split[jmap["left_hip_pitch_joint"]] = -0.10
    q_split[jmap["left_knee_joint"]] = 0.22
    q_split[jmap["right_hip_pitch_joint"]] = -0.85
    q_split[jmap["right_knee_joint"]] = 1.55

    # 1. Early lunge before step_idx = 85 (< 1.70 s) must NEVER trigger secondary latch
    for st in range(60, 84):
        w_s0, diag = wrap.step(
            step_idx=st,
            proj_grav_3d=pg_upright,
            ang_vel_b_3d=wb_pumping,
            q_policy_order=q_split,
            joint_name_to_idx=jmap,
        )
        assert wrap.latched is False
        assert w_s0 == 0.0
        assert diag["fk_leg_asymmetry_m"] > 0.080

    # 2. Sustained upright split-stance after step_idx >= 85 latches cleanly at 14 ticks (0.28 s)
    latched_at = None
    for st in range(85, 110):
        w_s0, diag = wrap.step(
            step_idx=st,
            proj_grav_3d=pg_upright,
            ang_vel_b_3d=wb_pumping,
            q_policy_order=q_split,
            joint_name_to_idx=jmap,
        )
        if wrap.latched:
            latched_at = st
            assert w_s0 > 0.0
            assert diag["secondary_sustained_latch"] is True
            break
    assert latched_at == 98
