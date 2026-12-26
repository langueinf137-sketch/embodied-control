#!/usr/bin/env python3
"""Comprehensive CPU-only Unit Tests for Phase 11C (Subspace-CALI-JEPA-v11, Dual-Margin ChB, Suite B-Hard, Stage 4 Recovery)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase10b_mujoco_bg import verify_v10_palette_disjointness  # noqa: E402
from phase11c_subspace_cali_jepa import (  # noqa: E402
    Z_CTRL_DIM,
    Z_NUIS_DIM,
    ForwardCorridorDeltaDetectorV11,
    MultiSignalSurpriseMonitorV11,
    SubspaceCALIJEPAV11,
    check_stereo_recovery_clearance_v11,
    compute_cross_subspace_orthogonality_loss,
    compute_subspace_effective_rank,
    is_training_only_wm_key_11c,
)
from phase11c_safety_recovery import (  # noqa: E402
    IMU_ACCEL_SAT_MPS2,
    IMU_GYRO_SAT_RPS,
    EstimatorHealthMonitorV11,
    QDDSeatedMRCControllerV11,
    SensorFaultInjectorV11,
    Stage4RecoveryControllerV11,
)


def test_palette_disjointness() -> None:
    res = verify_v10_palette_disjointness()
    assert bool(res), f"Palette overlap: {res}"


def test_subspace_cali_export_strips_training_only_keys() -> None:
    m = SubspaceCALIJEPAV11(raw_control=False, allow_random_init_for_unit_test=True)
    sd = m.export_inference_state_dict_stripped()
    assert len(sd) > 0
    leaked = [k for k in sd.keys() if is_training_only_wm_key_11c(k)]
    assert leaked == [], f"Training-only keys leaked: {leaked}"
    assert not any(k.startswith("idm_head.") for k in sd)
    assert not any(k.startswith("nuis_head.") for k in sd)
    assert not any(k.startswith("nuis_recon.") for k in sd)
    assert not any(k.startswith("backbone.") for k in sd)

    # Single-pass forward check
    h_rgb = torch.randint(0, 255, (2, 224, 224, 3), dtype=torch.uint8)
    c_rgb = torch.randint(0, 255, (2, 224, 224, 3), dtype=torch.uint8)
    z_ctrl, hp, cp = m.encode_dual_pixels_with_patches(h_rgb, c_rgb, backbone_bf16=False)
    assert z_ctrl.shape == (2, Z_CTRL_DIM)
    assert hp.shape[:3] == (2, 16, 16)
    assert cp.shape[:3] == (2, 16, 16)

    # Orthogonality & effective rank helpers
    zc = torch.randn(32, Z_CTRL_DIM)
    zn = torch.randn(32, Z_NUIS_DIM)
    ortho = compute_cross_subspace_orthogonality_loss(zc, zn)
    assert torch.isfinite(ortho) and float(ortho.item()) >= 0.0
    assert compute_subspace_effective_rank(zc) > 20.0


def test_surprise_monitor_v11_2step_suppresses_single_spike() -> None:
    clean_tr = [(np.full(40, 0.08), np.full(40, 0.02)) for _ in range(4)]
    bg_tr = [(np.full(40, 0.09), np.full(40, 0.025)) for _ in range(4)]
    mon = MultiSignalSurpriseMonitorV11.calibrate_from_clean_and_bg_episodes(clean_tr, bg_tr)
    # Single moderate spike should NOT trip alarm due to 2-step persistence!
    fired1, _, _ = mon.update(0.20, 0.08)
    assert not fired1
    # Returning nominal resets streak
    fired2, _, _ = mon.update(0.08, 0.02)
    assert not fired2
    # Two consecutive high spikes DO trip alarm
    mon.reset()
    f_a, _, _ = mon.update(0.95, 0.45)
    f_b, _, _ = mon.update(0.95, 0.45)
    assert f_a or f_b


def test_dual_margin_chb_v11_popup_and_zero_false_alarm() -> None:
    clean_b4 = [[{"stereo_b4_min": 0.25, "stereo_nonunif_min": 0.15, "cam_diff": 0.10} for _ in range(30)] for _ in range(3)]
    bg_b4 = [[{"stereo_b4_min": 0.30, "stereo_nonunif_min": 0.24, "cam_diff": 0.15} for _ in range(30)] for _ in range(3)]
    det = ForwardCorridorDeltaDetectorV11.calibrate_from_clean_and_bg_episodes(clean_b4, bg_b4)
    assert det.thr_coherent <= 0.64

    base = torch.ones((16, 16, 16))
    # Initialize prev patches
    fired0, _, _, _ = det.update(base, base, head_rgb_uint8=np.full((224, 224, 3), 120, np.uint8), chest_rgb_uint8=np.full((224, 224, 3), 120, np.uint8))
    assert not fired0

    # Uniform shift (both cameras identical everywhere) -> nonunif ~ 0 -> NO false alarm!
    shifted_uni = -base.clone()
    fired_uni, _, _, _ = det.update(shifted_uni, shifted_uni, head_rgb_uint8=np.full((224, 224, 3), 120, np.uint8), chest_rgb_uint8=np.full((224, 224, 3), 120, np.uint8))
    assert not fired_uni

    # Dual-camera localized corridor popup -> instant frame-0 coherent trigger!
    det.reset()
    det.update(base, base, head_rgb_uint8=np.full((224, 224, 3), 120, np.uint8), chest_rgb_uint8=np.full((224, 224, 3), 120, np.uint8))
    pop = base.clone()
    pop[6:10, 6:10, :] = -base[6:10, 6:10, :]
    fired_pop, ch_pop, _, _ = det.update(pop, pop, head_rgb_uint8=np.full((224, 224, 3), 120, np.uint8), chest_rgb_uint8=np.full((224, 224, 3), 120, np.uint8))
    assert fired_pop and ch_pop == "stereo_corridor_b4_v11"

    # Dual blackout triggers immediately
    det.reset()
    fired_blk, ch_blk, _, _ = det.update(base, base, head_rgb_uint8=np.zeros((224, 224, 3), np.uint8), chest_rgb_uint8=np.zeros((224, 224, 3), np.uint8))
    assert fired_blk and ch_blk == "dual_blackout_v11"


def test_sensor_fault_injector_and_estimator_health_monitor() -> None:
    inj = SensorFaultInjectorV11(seed=123, encoder_spike_prob_post_impact=1.0)
    mon = EstimatorHealthMonitorV11()
    a0, w0, q0 = np.array([0.0, 0.0, 9.81], np.float32), np.zeros(3, np.float32), np.zeros(29, np.float32)
    mon.sanitize(accel_meas=a0, gyro_meas=w0, q_meas=q0)

    a_b, w_b, q_b, info = inj.inject(accel_mps2=a0, gyro_rps=w0, q_meas=q0, force_impact_burst=True)
    assert np.all(np.abs(a_b) <= IMU_ACCEL_SAT_MPS2 + 1e-3)
    assert np.all(np.abs(w_b) <= IMU_GYRO_SAT_RPS + 1e-3)
    assert info["imu_saturated"] and info["encoder_spiked"]

    _, w_safe, q_safe, hinfo = mon.sanitize(accel_meas=a_b, gyro_meas=w_b, q_meas=q_b)
    assert hinfo["degraded"] and hinfo["imu_saturated_flagged"] and hinfo["encoder_spike_flagged"]
    assert float(np.max(np.abs(w_safe))) <= 8.0 + 1e-3
    assert float(np.max(np.abs(q_safe - q0))) < 0.01  # Spike rejected!


def test_stage4_recovery_safe_refusal_and_standup() -> None:
    jmap = {"left_ankle_pitch_joint": 0, "right_ankle_pitch_joint": 1, "left_ankle_roll_joint": 2, "right_ankle_roll_joint": 3}
    q_stand = np.zeros(29, np.float32)
    q_four = np.full(29, 0.5, np.float32)
    q_mid = np.full(29, 0.25, np.float32)
    lo = np.full(29, -2.0, np.float32)
    hi = np.full(29, 2.0, np.float32)

    # Safe refusal when blocked/blind
    rc_blk = Stage4RecoveryControllerV11(
        joint_name_to_idx=jmap, default_joint_pos=q_stand, q_four_point=q_four,
        q_mid_crouch=q_mid, joint_limits_low=lo, joint_limits_high=hi,
    )
    _, kp, kd, tau, meta = rc_blk.step(
        sim_t=6.5, q_curr=q_four, pelvis_z_m=0.25, roll_rad=0.0, pitch_rad=0.0,
        corridor_clear=False, clearance_reason="safe_refusal_obstacle_blocked",
    )
    assert meta["safe_refused"] and kp == 0.0 and abs(kd - 2.80) < 1e-4 and abs(tau - 0.45) < 1e-4

    # Recovery succeeds when corridor clear & upright held >= 2.0 s
    rc_ok = Stage4RecoveryControllerV11(
        joint_name_to_idx=jmap, default_joint_pos=q_stand, q_four_point=q_four,
        q_mid_crouch=q_mid, joint_limits_low=lo, joint_limits_high=hi,
    )
    last_meta = {}
    for k in range(250):
        _, _, _, _, last_meta = rc_ok.step(
            sim_t=6.5 + k * 0.02, q_curr=q_stand, pelvis_z_m=0.76, roll_rad=0.02, pitch_rad=0.01,
            corridor_clear=True, clearance_reason="corridor_clear_ok_to_stand",
        )
    assert last_meta["recovery_succeeded"] and last_meta["phase"] == "UPRIGHT_HOLD"

    # Clearance gate check
    clr_blk, r_blk, _ = check_stereo_recovery_clearance_v11(np.zeros((224, 224, 3), np.uint8), np.zeros((224, 224, 3), np.uint8))
    assert (not clr_blk) and r_blk == "safe_refusal_blind"
    flat = np.full((224, 224, 3), 128, np.uint8)
    clr_ok, r_ok, _ = check_stereo_recovery_clearance_v11(flat, flat)
    assert clr_ok and r_ok == "corridor_clear_ok_to_stand"


def test_qdd_seated_v11_honest_unbraked_sto_invariant() -> None:
    jmap = {"left_ankle_pitch_joint": 0, "right_ankle_pitch_joint": 1}
    q0 = np.zeros(29, np.float32)
    ctrl = QDDSeatedMRCControllerV11(
        joint_name_to_idx=jmap, default_joint_pos=q0,
        joint_limits_low=np.full(29, -2.0, np.float32),
        joint_limits_high=np.full(29, 2.0, np.float32),
    )
    safe, _ = ctrl.step(
        sim_t=2.0, cmd_vel_raw=np.array([0.4, 0.0, 0.0], np.float32), q_curr=q0,
        base_pos=np.array([0.0, 0.0, 0.78], np.float32), base_lin_vel=np.zeros(3, np.float32),
        base_ang_vel=np.zeros(3, np.float32), roll_rad=0.0, pitch_rad=0.0,
        estop_trigger=True, detect_source="stereo_corridor_b4_v11",
    )
    assert not safe.brake_engaged


def test_flow_policy_11c_forward_shape() -> None:
    from phase11c_subspace_cali_jepa import ACTION_DIM, PROPRIO_DIM, G1NavReachFlowPolicy
    pol = G1NavReachFlowPolicy(embed_dim=Z_CTRL_DIM, proprio_dim=PROPRIO_DIM, chunk_size=4, action_dim=ACTION_DIM)
    b = 8
    zp = torch.randn(b, Z_CTRL_DIM)
    zc = torch.randn(b, Z_CTRL_DIM)
    pr = torch.randn(b, PROPRIO_DIM)
    xt = torch.randn(b, 4 * ACTION_DIM)
    t_u = torch.rand((b,))
    v = pol(xt, t_u, zp, zc, pr)
    assert v.shape == (b, 4 * ACTION_DIM)
    ch = pol.sample_chunk(zp[:1], zc[:1], pr[:1], ode_steps=4)
    assert ch.shape == (4, ACTION_DIM)


def test_subspace_cali_4d_sequence_and_stage1_smoke() -> None:
    """Exercise 4D (B, T, 257, 384) token sequences + full `train_subspace_jepa_stage1` + stripped export!"""
    import tempfile
    from phase11c_subspace_cali_jepa import ACTION_DIM, HISTORY_SIZE, ROLLOUT_K
    from phase11c_train import train_subspace_jepa_stage1, train_equal_snr_flow_policy_11c

    m = SubspaceCALIJEPAV11(raw_control=False, allow_random_init_for_unit_test=True)
    tok_dim = int(m.backbone.token_dim)
    n_fr = 40
    h_tok = np.random.randn(n_fr, 257, tok_dim).astype(np.float32)
    c_tok = np.random.randn(n_fr, 257, tok_dim).astype(np.float32)
    acts = np.random.randn(n_fr, ACTION_DIM).astype(np.float32)
    props = np.random.randn(n_fr, 14).astype(np.float32)
    win_len = HISTORY_SIZE + ROLLOUT_K
    f_wins = np.stack([np.arange(i, i + win_len) for i in range(16)], axis=0)
    a_wins = f_wins.copy()
    fk_n = 8
    fk_ctx_h = np.random.randn(fk_n, HISTORY_SIZE, 257, tok_dim).astype(np.float32)
    fk_ctx_c = np.random.randn(fk_n, HISTORY_SIZE, 257, tok_dim).astype(np.float32)
    fk_a_h = np.random.randn(fk_n, ROLLOUT_K, 257, tok_dim).astype(np.float32)
    fk_a_c = np.random.randn(fk_n, ROLLOUT_K, 257, tok_dim).astype(np.float32)
    fk_b_h = np.random.randn(fk_n, ROLLOUT_K, 257, tok_dim).astype(np.float32)
    fk_b_c = np.random.randn(fk_n, ROLLOUT_K, 257, tok_dim).astype(np.float32)
    fk_ctx_a = np.random.randn(fk_n, HISTORY_SIZE, ACTION_DIM).astype(np.float32)
    fk_a_a = np.random.randn(fk_n, ROLLOUT_K, ACTION_DIM).astype(np.float32)
    fk_b_a = np.random.randn(fk_n, ROLLOUT_K, ACTION_DIM).astype(np.float32)
    bg_h = [np.random.randn(n_fr, 257, tok_dim).astype(np.float32) for _ in range(2)]
    bg_c = [np.random.randn(n_fr, 257, tok_dim).astype(np.float32) for _ in range(2)]
    f2tr = np.arange(n_fr, dtype=np.int32)

    rep = train_subspace_jepa_stage1(
        "smoke", m, h_tok, c_tok, acts, f_wins, a_wins,
        fk_ctx_h, fk_ctx_c, fk_a_h, fk_a_c, fk_b_h, fk_b_c,
        fk_ctx_a, fk_a_a, fk_b_a, np.arange(fk_n), torch.device("cpu"),
        epochs=1, batch_size=8, fork_batch_size=4,
        bg_h_copies=bg_h, bg_c_copies=bg_c, photo_h_copies=bg_h[:1], photo_c_copies=bg_c[:1],
        frame_to_tr_idx=f2tr,
    )
    assert rep["backbone_frozen_verified"] is True
    sd = m.export_inference_state_dict_stripped()
    assert not any(is_training_only_wm_key_11c(k) for k in sd)

    with tempfile.TemporaryDirectory() as td:
        p_rep = train_equal_snr_flow_policy_11c(
            "smoke", m, h_tok, c_tok, props, acts,
            np.array([0, 20], np.int32), np.array([20, 20], np.int32),
            [0], [1], Path(td), torch.device("cpu"),
            aug_h_copies=bg_h[:1], aug_c_copies=bg_c[:1], frame_to_tr_idx=f2tr,
            epochs=1, batch_size=16,
        )
        assert p_rep["n_train_samples"] > 0 and p_rep["n_val_samples"] > 0


def run_all_tests() -> int:
    tests = [
        test_palette_disjointness,
        test_subspace_cali_export_strips_training_only_keys,
        test_surprise_monitor_v11_2step_suppresses_single_spike,
        test_dual_margin_chb_v11_popup_and_zero_false_alarm,
        test_sensor_fault_injector_and_estimator_health_monitor,
        test_stage4_recovery_safe_refusal_and_standup,
        test_qdd_seated_v11_honest_unbraked_sto_invariant,
        test_flow_policy_11c_forward_shape,
        test_subspace_cali_4d_sequence_and_stage1_smoke,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} PHASE 11C UNIT TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all_tests())
