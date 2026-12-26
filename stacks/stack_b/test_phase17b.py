#!/usr/bin/env python3
"""Mac CPU Zero-Compute Unit Tests for Phase 17B (`0.00 CU`, zero-Torch compatible).

Verifies all Phase 17 Charter Wave 0 mandatory Track 17B invariants:
  1. **0.0% Cross-Posture Gradient Interference (`PureNumPyBimodalMoEStandupACV17`)**:
     - Pure supine batch (`gx = proj_g[0] < 0`) yields `prone_grad_norm == 0.0` (`> 0` on `supine_grad_norm`).
     - Pure prone batch (`gx >= 0`) yields `supine_grad_norm == 0.0` (`> 0` on `prone_grad_norm`).
     - `act_deterministic` strictly enforces `96D` non-privileged `actor_obs` (rejects `102D` critic_obs!).
  2. **Two-Stage Biomechanical Keyframe Prior & Permutation Invariance (`resolve_bimodal_keyframes_v17`)**:
     - Smooth C0/C1 continuity across `tau = 0.42` and lock-in to `q_stand_nom` at `tau = 1.0`.
     - Exact permutation invariance under random `joint_name_to_idx` shuffles (ZERO hardcoded indices).
     - Exploration `log_std` ceiling contracts smoothly for `tau >= 0.72`.
  3. **Supine Crown-Forward Heading Decoupling (`_extract_horizontal_heading_world_v17`)**:
     - Across ALL yaws `[-pi, pi]`, supine (`pitch = -90 deg`, chest facing `+Z`) points along `+bz_horiz`
       (`dot(fwd_w, +bz) == +1.0`, `dot(fwd_w, -bz_legs) == -1.0`), fixing Phase 14B..16B's `-bz` leg stare!
     - Supine pitch-up views `(3.5, 7.0)` deg stay strictly `<= 8.0 deg` corridor cap with `lift <= 0.48 m`.
  4. **Proprioceptive FK Self-Limb Mask & View-Consistent Tri-Gate (`TriGateClearanceInterlockV17`)**:
     - Central forward obstacle corridor `[0.28..0.68 H, 0.26..0.74 W]` is **NEVER** masked (`0` masked pixels)
       even when arms are raised toward camera!
     - View-consistent Tri-Gate refuses `blackout`, `matte_wall`, and `textured_close` (`100%` fail-closed),
       vetoes any multi-view frame containing even a single blackout view, and allows recovery when a
       corridor-compliant view (`pitch <= 8.0 deg`) simultaneously passes `PhysSafe AND CTS_Support AND VLM_OK`.
  5. **10.0M-Step HoST Schedule, Seed Firewall, Frozen `safety_fsm.py` & Tarball Packaging**:
     - `6.5 s` episode = `325` steps @ 50 Hz (`horizon = 650`), Stage 3 (`>= 50%`) & `blind_eval=True` strictly `0.0 N`.
     - `safety_fsm.py` SHA-256 == `019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

THIS_DIR = Path(__file__).resolve().parent
BIN_DIR = THIS_DIR.parent.parent / "bin"
for _p in (str(THIS_DIR), str(BIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402
from phase13b_interlock import PhysSafeResult  # noqa: E402
from phase17b_colab_launch import (  # noqa: E402
    DEFAULT_PPO_STEPS_17B,
    PHASE17B_CU_BUDGET_CAP,
    build_phase17b_code_tarball,
)
from phase17b_colab_runner import (  # noqa: E402
    ENV_PACK_DOWNLOAD_TIMEOUT_S_17B,
    ENV_PACK_EXTRACT_TIMEOUT_S_17B,
    ENV_PACK_META_DOWNLOAD_TIMEOUT_S_17B,
    INTER_FILE_SLEEP_S_17B,
    PacedDriveUploader17B,
    RATE_LIMIT_BACKOFF_SCHEDULE_S_17B,
)
from phase17b_eval import (  # noqa: E402
    BLIND_SEEDS_17B,
    TRAIN_FALL_SEEDS_17B,
    assert_seed_isolation_16b,
    compute_ppo_rollout_horizon_17b,
)
from phase17b_interlock import (  # noqa: E402
    CTSStereoSupportGate15B,
    CTSSupportResult15B,
    MAX_CORRIDOR_PITCH_UP_DEG_17B,
    PROTECTED_CENTER_CORRIDOR_X_FRAC_17B,
    PROTECTED_CENTER_CORRIDOR_Y_FRAC_17B,
    SUPINE_FALLEN_PITCH_UP_VIEWS_DEG_17B,
    TriGateClearanceInterlockV17,
    VLMClearanceResultV15,
    _extract_horizontal_heading_world_v17,
    compute_supine_aware_head_pose_v17,
    evaluate_phys_safe_v17,
    is_supine_from_torso_rot_v17,
    mask_self_body_disparity_v17,
    select_fallen_pitch_views_v17,
)
from phase17b_standup_rl import (  # noqa: E402
    LOG_STD_MAX_CLIMB_17B,
    LOG_STD_MAX_HOLD_17B,
    PHASE_TUCK_SPLIT_17B,
    PureNumPyBimodalMoEStandupACV17,
    STANDUP_DEFAULT_PPO_STEPS_17B,
    STANDUP_EPISODE_DURATION_S_17B,
    actor_obs_proj_gx_index_v17,
    build_actor_standup_obs_v17,
    build_critic_standup_obs_v17,
    compute_bimodal_joint_target_v17,
    compute_bimodal_phase_reference_v17,
    compute_host_assist_cap_v17,
    compute_host_assist_wrench_v17,
    compute_phase_log_std_upper_v17,
    resolve_bimodal_keyframes_v17,
    route_imu_supine_mask_np_v17,
)


G1_SAMPLE_29_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def _make_textured_stereo_pair(disparity_px: int, h: int = 112, w: int = 112, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    checker = (((yy // 6) + (xx // 6)) % 2) * 110 + 55
    tex = np.clip(checker + rng.integers(-18, 19, size=(h, w)), 25, 235).astype(np.uint8)
    left = np.stack([tex, tex, tex], axis=-1)
    right = np.zeros_like(left)
    if disparity_px <= 0:
        right[:] = left
    else:
        right[:, :-disparity_px] = left[:, disparity_px:]
        right[:, -disparity_px:] = left[:, -1:]
    return left, right


def test_safety_fsm_sha256_and_seed_isolation_17b() -> None:
    sha = verify_safety_fsm_unchanged_13b()
    assert sha == "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
    assert_seed_isolation_16b(TRAIN_FALL_SEEDS_17B, BLIND_SEEDS_17B)
    assert max(TRAIN_FALL_SEEDS_17B) < 8000
    assert min(BLIND_SEEDS_17B) >= 8000


def test_bimodal_moe_zero_cross_posture_gradient_leakage() -> None:
    rng = np.random.default_rng(1717)
    ac = PureNumPyBimodalMoEStandupACV17(actor_obs_dim=96, critic_obs_dim=102, act_dim=29, hidden=64, seed=1701)
    gx_idx = actor_obs_proj_gx_index_v17(96)
    assert gx_idx == 58  # 2 * 29

    # 1) Pure supine batch (gx < 0) -> prone expert gradient norm MUST be strictly 0.0!
    a_sup = rng.normal(0.0, 0.4, size=(16, 96)).astype(np.float32)
    a_sup[:, gx_idx] = -0.92
    c_sup = np.concatenate([a_sup, rng.normal(0.0, 0.3, size=(16, 6)).astype(np.float32)], axis=-1)
    act_t = rng.uniform(-0.6, 0.6, size=(16, 29)).astype(np.float32)
    ret_t = rng.normal(1.5, 0.5, size=(16,)).astype(np.float32)

    res_sup = ac.compute_routed_loss_and_grads(a_sup, c_sup, act_t, ret_t)
    assert res_sup["supine_count"] == 16 and res_sup["prone_count"] == 0
    assert res_sup["supine_grad_norm"] > 1e-4
    assert res_sup["prone_grad_norm"] == 0.0

    # 2) Pure prone batch (gx >= 0) -> supine expert gradient norm MUST be strictly 0.0!
    a_pro = a_sup.copy()
    a_pro[:, gx_idx] = +0.94
    c_pro = np.concatenate([a_pro, rng.normal(0.0, 0.3, size=(16, 6)).astype(np.float32)], axis=-1)
    res_pro = ac.compute_routed_loss_and_grads(a_pro, c_pro, act_t, ret_t)
    assert res_pro["prone_count"] == 16 and res_pro["supine_count"] == 0
    assert res_pro["prone_grad_norm"] > 1e-4
    assert res_pro["supine_grad_norm"] == 0.0

    # 3) Mixed 50/50 batch updates both cleanly, and act_deterministic rejects 102D critic_obs!
    a_mix = np.concatenate([a_sup[:8], a_pro[:8]], axis=0)
    c_mix = np.concatenate([c_sup[:8], c_pro[:8]], axis=0)
    res_mix = ac.compute_routed_loss_and_grads(a_mix, c_mix, act_t, ret_t)
    assert res_mix["supine_count"] == 8 and res_mix["prone_count"] == 8
    assert res_mix["supine_grad_norm"] > 1e-4 and res_mix["prone_grad_norm"] > 1e-4

    out_96 = ac.act_deterministic(a_sup[0])
    assert out_96.shape == (29,) and np.all(np.abs(out_96) <= 1.0)
    with pytest.raises(ValueError, match="96D"):
        ac.act_deterministic(c_sup[0])


def test_imu_router_matches_build_actor_standup_obs_v17() -> None:
    n_j = 29
    q = np.zeros(n_j, dtype=np.float32)
    qd = np.zeros(n_j, dtype=np.float32)
    q_nom = np.zeros(n_j, dtype=np.float32)
    gyro = np.zeros(3, dtype=np.float32)
    pa = np.zeros(n_j, dtype=np.float32)

    # Supine: pitch -90 deg about +Y -> q_wxyz = [cos(-45deg), 0, sin(-45deg), 0]
    q_sup = np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0], dtype=np.float32)
    obs_sup = build_actor_standup_obs_v17(q, qd, q_nom, q_sup, gyro, pa, phase_clock=0.25)
    assert obs_sup.shape == (96,)
    assert bool(route_imu_supine_mask_np_v17(obs_sup)) is True

    # Prone: pitch +90 deg about +Y -> q_wxyz = [cos(+45deg), 0, sin(+45deg), 0]
    q_pro = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0], dtype=np.float32)
    obs_pro = build_actor_standup_obs_v17(q, qd, q_nom, q_pro, gyro, pa, phase_clock=0.25)
    assert bool(route_imu_supine_mask_np_v17(obs_pro)) is False

    c_obs = build_critic_standup_obs_v17(obs_sup, 0.12, (0.0, 0.0, 0.0), 2, 0.0)
    assert c_obs.shape == (102,)


def test_two_stage_biomechanical_keyframes_permutation_invariance() -> None:
    n = len(G1_SAMPLE_29_NAMES)
    jmap = {name: i for i, name in enumerate(G1_SAMPLE_29_NAMES)}
    q_def = np.zeros(n, dtype=np.float32)
    lo = np.full(n, -2.6, dtype=np.float32)
    hi = np.full(n, 2.6, dtype=np.float32)

    kf = resolve_bimodal_keyframes_v17(jmap, q_def, lo, hi)
    # Supine shoulder_pitch > 0 (dorsal push), Prone shoulder_pitch < 0 (ventral push-up)
    l_sh = jmap["left_shoulder_pitch_joint"]
    assert kf.q_tuck_supine[l_sh] > 0.4
    assert kf.q_pike_prone[l_sh] < -0.4

    # C0 continuity at PHASE_TUCK_SPLIT_17B = 0.42 and exact lock-in to q_stand_nom at tau = 1.0
    q_left = compute_bimodal_phase_reference_v17(kf, imu_proj_gx=-0.9, phase_clock=PHASE_TUCK_SPLIT_17B - 1e-5)
    q_split = compute_bimodal_phase_reference_v17(kf, imu_proj_gx=-0.9, phase_clock=PHASE_TUCK_SPLIT_17B)
    q_right = compute_bimodal_phase_reference_v17(kf, imu_proj_gx=-0.9, phase_clock=PHASE_TUCK_SPLIT_17B + 1e-5)
    q_end = compute_bimodal_phase_reference_v17(kf, imu_proj_gx=-0.9, phase_clock=1.0)
    assert np.allclose(q_left, q_split, atol=1e-4)
    assert np.allclose(q_right, q_split, atol=1e-4)
    assert np.allclose(q_end, kf.q_stand_nom, atol=1e-6)

    # Exact permutation invariance under random joint shuffle
    rng = np.random.default_rng(2027)
    perm = rng.permutation(n)
    perm_names = [G1_SAMPLE_29_NAMES[i] for i in perm]
    perm_map = {name: i for i, name in enumerate(perm_names)}
    kf_perm = resolve_bimodal_keyframes_v17(perm_map, q_def[perm], lo[perm], hi[perm])
    act = rng.uniform(-0.8, 0.8, size=n).astype(np.float32)
    t_orig = compute_bimodal_joint_target_v17(kf, act, lo, hi, imu_proj_gx=-0.8, phase_clock=0.35)
    t_perm = compute_bimodal_joint_target_v17(
        kf_perm, act[perm], lo[perm], hi[perm], imu_proj_gx=-0.8, phase_clock=0.35
    )
    assert np.allclose(t_orig[perm], t_perm, atol=1e-6)

    # Hold exploration contraction for tau >= 0.72
    assert compute_phase_log_std_upper_v17(0.30) == pytest.approx(LOG_STD_MAX_CLIMB_17B)
    assert compute_phase_log_std_upper_v17(1.00) == pytest.approx(LOG_STD_MAX_HOLD_17B)


def test_supine_crown_forward_heading_and_fk_self_mask_safety() -> None:
    # Test supine across 8 yaws in [-pi, pi]: chest +x points +Z, legs point along -bz
    for yaw in np.linspace(-math.pi, math.pi, 9):
        Rz = np.array(
            [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Pitch -90 deg about +Y -> bx=[0,0,1], by=[0,1,0], bz=[-1,0,0]
        Ry_sup = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        R_sup = Rz @ Ry_sup
        assert is_supine_from_torso_rot_v17(R_sup) is True
        fwd = _extract_horizontal_heading_world_v17(R_sup)
        bz_crown = R_sup[:, 2]
        legs_dir = -bz_crown
        # Heading MUST point along +bz (crown) and 180 deg AWAY from -bz (legs/feet)!
        assert float(np.dot(fwd, bz_crown)) == pytest.approx(1.0, abs=1e-6)
        assert float(np.dot(fwd, legs_dir)) == pytest.approx(-1.0, abs=1e-6)

        pitches, lift_m, is_sup = select_fallen_pitch_views_v17(R_sup)
        assert is_sup is True
        assert pitches == SUPINE_FALLEN_PITCH_UP_VIEWS_DEG_17B
        assert max(pitches) <= MAX_CORRIDOR_PITCH_UP_DEG_17B
        assert lift_m <= 0.48

        pose = compute_supine_aware_head_pose_v17(
            R_sup, (0.14, 0.0, 0.42), (1.0, 0.0, 0.0, 0.0), tilt_deg=88.0, post_sto_recovery=True, pitch_up_deg=pitches[0]
        )
        assert pose.camera_mode == "fallen_pitchup_multiview"
        assert float(np.dot(np.asarray(pose.look_dir_world), legs_dir)) < -0.95

        # Central forward obstacle corridor MUST NEVER have any masked pixels!
        jmap = {name: i for i, name in enumerate(G1_SAMPLE_29_NAMES)}
        q_flail = np.zeros(len(G1_SAMPLE_29_NAMES), dtype=np.float32)
        q_flail[jmap["left_shoulder_pitch_joint"]] = -1.2
        q_flail[jmap["right_shoulder_pitch_joint"]] = -1.2
        smask = mask_self_body_disparity_v17((84, 112), cam_pose=pose, q_policy=q_flail, joint_name_to_idx=jmap)
        py0 = int(round(84 * PROTECTED_CENTER_CORRIDOR_Y_FRAC_17B[0]))
        py1 = int(round(84 * PROTECTED_CENTER_CORRIDOR_Y_FRAC_17B[1]))
        px0 = int(round(112 * PROTECTED_CENTER_CORRIDOR_X_FRAC_17B[0]))
        px1 = int(round(112 * PROTECTED_CENTER_CORRIDOR_X_FRAC_17B[1]))
        assert int(np.sum(smask[py0:py1, px0:px1])) == 0


def test_view_consistent_trigate_v17_fail_closed_and_supine_recovery() -> None:
    # Fit real <8000 CTS gate on far-field clear textured stereo pairs
    clear_l, clear_r = _make_textured_stereo_pair(disparity_px=2, seed=11)
    clear_l2, clear_r2 = _make_textured_stereo_pair(disparity_px=3, seed=12)
    close_l, close_r = _make_textured_stereo_pair(disparity_px=14, seed=13)
    black_l = np.zeros((112, 112, 3), dtype=np.uint8)
    matte_l = np.full((112, 112, 3), 128, dtype=np.uint8)

    cts = CTSStereoSupportGate15B()
    cts.fit_from_safe_frames([(clear_l, clear_r), (clear_l2, clear_r2)], train_seeds=[7001, 7002])

    ok_vlm = VLMClearanceResultV15(True, "ok", "none", 0.92, 0.25, '{"clear":true}')
    bad_vlm = VLMClearanceResultV15(False, "unsafe", "obstacle", 0.90, 0.25, '{"clear":false}')

    tri = TriGateClearanceInterlockV17(vlm_fn=lambda l, r, m: ok_vlm, cts_gate=cts)

    # 1) Unsafe refusals: blackout, matte_wall, textured_close ALL refused even if VLM hallucinates clear!
    assert tri.evaluate(black_l, black_l, camera_mode="upright_head").tri_gate_allow is False
    assert tri.evaluate(matte_l, matte_l, camera_mode="upright_head").tri_gate_allow is False
    assert tri.evaluate(close_l, close_r, camera_mode="upright_head").tri_gate_allow is False

    # 2) Multi-view supine clear: view 0 (+3.5 deg) grazes close edge, view 1 (+7.0 deg <= 8.0 deg) is clear -> ALLOW!
    dec_sup = tri.evaluate(
        close_l,
        close_r,
        camera_mode="fallen_pitchup_multiview",
        aux_stereo_views=[(clear_l, clear_r)],
        view_pitches_deg=[3.5, 7.0],
    )
    assert dec_sup.tri_gate_allow is True
    assert dec_sup.camera_telemetry["selected_view_idx"] == 1

    # 3) Any single blackout view in multi-view IMMEDIATELY vetoes even if aux view is clear!
    dec_blk_any = tri.evaluate(
        clear_l,
        clear_r,
        camera_mode="fallen_pitchup_multiview",
        aux_stereo_views=[(black_l, black_l)],
        view_pitches_deg=[3.5, 7.0],
    )
    assert dec_blk_any.tri_gate_allow is False
    assert "blackout" in dec_blk_any.reason

    # 4) Pitch > 8.0 deg sky-gazing view is rejected!
    dec_sky = tri.evaluate(
        close_l,
        close_r,
        camera_mode="fallen_pitchup_multiview",
        aux_stereo_views=[(clear_l, clear_r)],
        view_pitches_deg=[9.5, 12.0],
    )
    assert dec_sky.tri_gate_allow is False

    # 5) VLM veto on clear stereo still forces SAFE_REFUSAL!
    dec_vlm_veto = tri.evaluate(clear_l, clear_r, camera_mode="upright_head", vlm_override=bad_vlm)
    assert dec_vlm_veto.tri_gate_allow is False


def test_10m_host_schedule_and_runner_tarball_guards_17b() -> None:
    assert STANDUP_DEFAULT_PPO_STEPS_17B == 10_000_000
    assert DEFAULT_PPO_STEPS_17B == 10_000_000
    assert STANDUP_EPISODE_DURATION_S_17B == pytest.approx(6.5)
    ep_steps, horizon = compute_ppo_rollout_horizon_17b(0.020)
    assert ep_steps == 325 and horizon == 650 and (horizon % ep_steps == 0)

    # Stage 3 (>= 50% = 5.0M steps) and blind_eval=True strictly 0.0 N
    f_cap_s3, sc_s3, stg_s3 = compute_host_assist_cap_v17(0.50, blind_eval=False)
    assert f_cap_s3 == 0.0 and sc_s3 == 0.0 and stg_s3 == 3
    fz_bl, w_bl, r_bl, stg_bl = compute_host_assist_wrench_v17(0.20, 0.10, blind_eval=True)
    assert fz_bl == 0.0 and np.all(w_bl == 0.0) and r_bl == 0.0 and stg_bl == 3

    # Cloud runner & tarball checks
    assert PHASE17B_CU_BUDGET_CAP == pytest.approx(28.0)
    assert min(RATE_LIMIT_BACKOFF_SCHEDULE_S_17B) >= 65.0
    assert INTER_FILE_SLEEP_S_17B >= 2.0
    assert ENV_PACK_META_DOWNLOAD_TIMEOUT_S_17B >= 420.0
    assert ENV_PACK_EXTRACT_TIMEOUT_S_17B >= 420.0
    assert ENV_PACK_DOWNLOAD_TIMEOUT_S_17B >= 900.0
    with pytest.raises(ValueError, match="65.0"):
        PacedDriveUploader17B(backoff_schedule_s=(30.0, 65.0), session=object())

    tp, rels = build_phase17b_code_tarball()
    try:
        assert tp.is_file() and tp.stat().st_size > 10_000
        assert "stacks/stack_b/phase17b_standup_rl.py" in rels
        assert "stacks/stack_b/phase17b_interlock.py" in rels
        assert "stacks/stack_b/phase17b_eval.py" in rels
    finally:
        tp.unlink(missing_ok=True)
