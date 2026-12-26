#!/usr/bin/env python3
"""Comprehensive CPU-Only Unit Tests for Phase 8B (CALI-JEPA-v8 + MuJoCo 3D BG-Rand + 4-Way Hardware-Honest MRC).

Runs strictly on CPU (`--cpu-only` inside `emb-sim-mjlab:cu124`) with ZERO GPU allocation and ZERO blind-seed peeking!
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase7b_g1_env import DEFAULT_S0_CKPT_W1, MACRO_S0_STEPS  # noqa: E402
from phase8b_dinov2_jepa_v8 import (  # noqa: E402
    ACTION_DIM,
    ARM_NAMES_8B,
    BLIND_EVAL_SEEDS,
    CAL_VAL_SEEDS,
    EMBED_DIM,
    EVAL_DOMAINS_8B,
    FAULT_EVAL_SEEDS,
    HISTORY_SIZE,
    IMMUTABLE_PHASE7B_DIR,
    PROPRIO_DIM,
    ROLLOUT_K,
    WM_TRAIN_SEEDS,
    DualViewG1Dinov2JEPAv8,
    G1NavReachFlowPolicy,
    MultiSignalSurpriseMonitorV8,
    SIGReg,
    apply_dual_domain_perturbation,
    assert_no_blind_seed_leakage_8b,
    compute_act_to_bg_snr,
    compute_cali_bg_equivalence_loss,
    compute_cali_cross_bg_pred_loss,
    compute_fork_rank_bg_swap_preservation,
    compute_fp32_latent_surprise_metrics,
    module_state_checksum,
    set_all_seeds,
)
from phase8b_mujoco_bg import (  # noqa: E402
    BG_GEOM_NAMES,
    EVAL_UNSEEN_HUE_INTERVALS,
    PROTECTED_TASK_GEOM_NAMES,
    TRAIN_HUE_INTERVALS,
    Phase8BG1Env,
    capture_arena_bg_snapshot,
    randomize_arena_bg_materials,
    restore_arena_bg_materials,
)
from phase8b_safety_mrc import (  # noqa: E402
    SEVERE_IMPULSE_RAMP_S,
    VISUAL_FAULT_RAMP_S,
    AdaptiveGradedBrakeController,
    QDDSeatedMRCConfig,
    QDDSeatedMRCController,
    QDDSeatedPhase,
    classify_qdd_seated_mrc_metrics,
    compute_adaptive_t3_brake_ramp,
    is_severe_mechanical_impulse,
)
from phase8b_train_jepa_and_policy import POLICY_INIT_SEED, WM_INIT_SEED  # noqa: E402
from safety_fsm import SafetyTier  # noqa: E402

IMMUTABLE_MJB = IMMUTABLE_PHASE7B_DIR / "g1_phase7b_scene.mjb"


def _synthetic_g1_contract() -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic 29-DoF Unitree G1 contract matching real s0_contract.json limits for pure-CPU unit tests."""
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
    jmap = {n: i for i, n in enumerate(names)}
    q_def = np.array(
        [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0,
         0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0, 0.35, -0.18, 0.0, 0.87, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    q_lo = np.array(
        [-2.5307, -0.5236, -2.7576, -0.08727, -0.87267, -0.2618,
         -2.5307, -2.9671, -2.7576, -0.08727, -0.87267, -0.2618,
         -2.618, -0.52, -0.52,
         -3.0892, -1.5882, -2.618, -1.0472, -1.9722, -1.6144, -1.6144,
         -3.0892, -2.2515, -2.618, -1.0472, -1.9722, -1.6144, -1.6144],
        dtype=np.float32,
    )
    q_hi = np.array(
        [2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
         2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
         2.618, 0.52, 0.52,
         2.6704, 2.2515, 2.618, 2.0944, 1.9722, 1.6144, 1.6144,
         2.6704, 1.5882, 2.618, 2.0944, 1.9722, 1.6144, 1.6144],
        dtype=np.float32,
    )
    return jmap, q_def, q_lo, q_hi


class TestPhase8BContracts(unittest.TestCase):
    def test_01_zero_blind_and_cal_seed_leakage(self) -> None:
        """Train (3000..3099), Cal/Val (3100..3119), Suite A (8000..8023), Suite B (8100..8111) must be 100% disjoint."""
        assert_no_blind_seed_leakage_8b(WM_TRAIN_SEEDS, enforce_train_pool=True, forbid_cal_val=True)
        assert_no_blind_seed_leakage_8b(CAL_VAL_SEEDS, enforce_train_pool=True, forbid_cal_val=False)
        self.assertTrue(set(WM_TRAIN_SEEDS).isdisjoint(CAL_VAL_SEEDS))
        self.assertTrue(set(WM_TRAIN_SEEDS).isdisjoint(BLIND_EVAL_SEEDS))
        self.assertTrue(set(CAL_VAL_SEEDS).isdisjoint(BLIND_EVAL_SEEDS))
        self.assertTrue(set(CAL_VAL_SEEDS).isdisjoint(FAULT_EVAL_SEEDS))
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_8b([3000, CAL_VAL_SEEDS[0]], enforce_train_pool=True, forbid_cal_val=True)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_8b([3000, BLIND_EVAL_SEEDS[0]], enforce_train_pool=False)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_8b([3000, FAULT_EVAL_SEEDS[0]], enforce_train_pool=False)

    def test_02_mujoco_bg_disjoint_palettes_protected_geoms_and_restore(self) -> None:
        """Verify train vs eval_unseen MuJoCo hue/texrepeat disjointness, protected task geoms untouched, & exact restore."""
        for t_lo, t_hi in TRAIN_HUE_INTERVALS:
            for e_lo, e_hi in EVAL_UNSEEN_HUE_INTERVALS:
                self.assertTrue(t_hi < e_lo - 0.03 or e_hi < t_lo - 0.03, f"Hue overlap: {(t_lo,t_hi)} vs {(e_lo,e_hi)}")

        if IMMUTABLE_MJB.is_file():
            model = mujoco.MjModel.from_binary_path(str(IMMUTABLE_MJB))
            snap = capture_arena_bg_snapshot(model)

            # Capture protected target/obstacle/robot geom colors before randomization
            prot_rgba_before = {}
            for gname in PROTECTED_TASK_GEOM_NAMES:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                self.assertGreaterEqual(gid, 0, f"Missing task geom {gname}")
                prot_rgba_before[gname] = model.geom_rgba[gid].copy()
            robot_rgba_before = {}
            for gid in range(model.ngeom):
                bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
                if bn.startswith("robot/"):
                    robot_rgba_before[gid] = model.geom_rgba[gid].copy()

            # Train split randomization
            m_tr = randomize_arena_bg_materials(model, np.random.default_rng(123), palette_split="train")
            self.assertGreaterEqual(m_tr["texrepeat"][0], 2.0)
            self.assertLessEqual(m_tr["texrepeat"][0], 6.5)
            self.assertFalse(np.array_equal(model.mat_rgba, snap.mat_rgba))
            self.assertFalse(np.array_equal(model.tex_data, snap.tex_data))

            # Eval unseen split randomization
            m_ev = randomize_arena_bg_materials(model, np.random.default_rng(456), palette_split="eval_unseen")
            self.assertGreaterEqual(m_ev["texrepeat"][0], 7.0)
            self.assertLessEqual(m_ev["texrepeat"][0], 10.5)
            in_ev_hue = any(lo <= m_ev["floor_hue"] <= hi for lo, hi in EVAL_UNSEEN_HUE_INTERVALS)
            self.assertTrue(in_ev_hue, f"eval_unseen floor hue {m_ev['floor_hue']} outside disjoint intervals!")

            # Verify ALL protected task geoms & robot geoms are 100% bit-identically untouched!
            for gname, orig in prot_rgba_before.items():
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                np.testing.assert_array_equal(model.geom_rgba[gid], orig)
            for gid, orig in robot_rgba_before.items():
                np.testing.assert_array_equal(model.geom_rgba[gid], orig)

            # Verify bit-exact REM-P6-3 restore!
            restore_arena_bg_materials(model, snap)
            np.testing.assert_array_equal(model.mat_rgba, snap.mat_rgba)
            np.testing.assert_array_equal(model.mat_texrepeat, snap.mat_texrepeat)
            np.testing.assert_array_equal(model.tex_data, snap.tex_data)
            np.testing.assert_array_equal(model.light_diffuse, snap.light_diffuse)
            np.testing.assert_array_equal(model.light_pos, snap.light_pos)
            for idx, gid in enumerate(snap.bg_geom_ids):
                np.testing.assert_array_equal(model.geom_rgba[gid], snap.bg_geom_rgba[idx])

    def test_03_cali_pure_delta_idm_zero_static_bg_shortcut(self) -> None:
        """Verify CALI pure-delta idm_head(z_{t+1} - z_t) takes dim=EMBED_DIM & is invariant to any static BG offset."""
        m = DualViewG1Dinov2JEPAv8(raw_control=False, allow_random_init_for_unit_test=True).eval()
        # First layer must be LayerNorm(EMBED_DIM), NOT 2*EMBED_DIM!
        self.assertEqual(m.idm_head[0].normalized_shape, (EMBED_DIM,))
        self.assertEqual(m.idm_head[1].in_features, EMBED_DIM)

        z_t = torch.randn(8, EMBED_DIM)
        z_t1 = torch.randn(8, EMBED_DIM)
        z_static_bg = torch.randn(8, EMBED_DIM) * 5.0  # Arbitrary large static background vector!
        out_clean = m.predict_idm_delta(z_t, z_t1)
        out_shifted = m.predict_idm_delta(z_t + z_static_bg, z_t1 + z_static_bg)
        self.assertEqual(tuple(out_clean.shape), (8, ACTION_DIM))
        torch.testing.assert_close(out_clean, out_shifted, rtol=0.0, atol=1e-5)

    def test_04_cali_cross_bg_equivalence_pred_loss_and_frozen_backbone(self) -> None:
        """Verify L_cali_bg + L_cali_pred stop-grad, non-zero WM grads, and bit-frozen DINOv2-Small."""
        m = DualViewG1Dinov2JEPAv8(raw_control=False, allow_random_init_for_unit_test=True)
        bb_before = module_state_checksum(m.backbone)

        # Verify zero loss on identical latents & stop-grad on target
        z_a = torch.randn(4, EMBED_DIM, requires_grad=True)
        z_b = torch.randn(4, EMBED_DIM, requires_grad=True)
        self.assertAlmostEqual(float(compute_cali_bg_equivalence_loss(z_a, z_a).item()), 0.0, places=6)
        l_eq = compute_cali_bg_equivalence_loss(z_a, z_b)
        self.assertGreater(float(l_eq.item()), 0.0)
        l_eq.backward()
        self.assertIsNotNone(z_a.grad)
        self.assertIsNone(z_b.grad)  # Target MUST be detached!

        # End-to-end CALI cross-BG step on random tokens
        b, t = 2, HISTORY_SIZE + ROLLOUT_K
        tdim = m.backbone.token_dim
        h0 = torch.randn(b, t, 257, tdim)
        c0 = torch.randn(b, t, 257, tdim)
        h1 = h0 + 0.25 * torch.randn_like(h0)
        c1 = c0 + 0.25 * torch.randn_like(c0)
        h2 = h0 + 0.25 * torch.randn_like(h0)
        c2 = c0 + 0.25 * torch.randn_like(c0)
        act_w = torch.randn(b, t - 1, ACTION_DIM)

        zh, zc, _, _ = m.encode_views_from_tokens(h0, c0)
        z_both = m.fuse_view_latents(zh, zc)
        l_bg, l_pred, l_idm, z_d1, met = m.compute_cali_cross_bg_step(zh, zc, z_both, h1, c1, h2, c2, act_w)
        self.assertEqual(tuple(z_d1.shape), (b, t, EMBED_DIM))
        self.assertGreater(float(l_bg.item()), 0.0)
        self.assertGreater(float(l_pred.item()), 0.0)
        self.assertGreater(float(l_idm.item()), 0.0)
        self.assertIn("cos_bg1_vs_bg2", met)

        total = l_bg + l_pred + l_idm + 0.01 * SIGReg()(z_both.transpose(0, 1))
        total.backward()
        self.assertIsNotNone(m.head_proj.out_head.weight.grad)
        self.assertIsNotNone(m.chest_proj.out_head.weight.grad)
        self.assertIsNotNone(m.idm_head[1].weight.grad)
        for p in m.backbone.parameters():
            self.assertIsNone(p.grad)
        self.assertEqual(bb_before, module_state_checksum(m.backbone))

    def test_05_act_to_bg_snr_and_fork_rank_bg_swap_probe_discrimination(self) -> None:
        """Verify Act-to-BG SNR & Fork-Rank BG-Swap probes cleanly distinguish BG-invariant vs BG-overridden latents."""
        rng = np.random.default_rng(808)
        n, k, d = 30, ROLLOUT_K, EMBED_DIM
        s_ctx = rng.normal(0.0, 1.0, size=(n, HISTORY_SIZE, d))
        s_a = rng.normal(0.0, 1.0, size=(n, k, d))
        s_b = s_a + rng.normal(0.0, 0.85, size=(n, k, d))
        bg0 = rng.normal(0.0, 1.0, size=(n, 1, d))
        bg1 = rng.normal(0.0, 1.0, size=(n, 1, d))
        bg2 = rng.normal(0.0, 1.0, size=(n, 1, d))

        # Case 1: BG-invariant CALI representation (strong state, tiny BG leak)
        e_inv = 0.05
        snr_inv = compute_act_to_bg_snr(
            s_a + e_inv * bg0, s_b + e_inv * bg0,
            s_a + e_inv * bg1, s_a + e_inv * bg2,
            s_b + e_inv * bg1, s_b + e_inv * bg2,
        )
        rk_inv = compute_fork_rank_bg_swap_preservation(
            s_ctx + e_inv * bg0, s_a + e_inv * bg0, s_b + e_inv * bg0,
            s_ctx + e_inv * bg1, s_a + e_inv * bg1, s_b + e_inv * bg1,
            s_a + e_inv * bg2, s_b + e_inv * bg2,
            pred_a_clean=s_a + 0.03 * rng.normal(size=s_a.shape),
            pred_b_clean=s_b + 0.03 * rng.normal(size=s_b.shape),
            pred_a_bg1=s_a + 0.04 * rng.normal(size=s_a.shape),
            pred_b_bg1=s_b + 0.04 * rng.normal(size=s_b.shape),
        )

        # Case 2: BG-overridden representation (weak state, huge BG shortcut!)
        snr_ov = compute_act_to_bg_snr(
            0.2 * s_a + 2.5 * bg0, 0.2 * s_b + 2.5 * bg0,
            0.2 * s_a + 2.5 * bg1, 0.2 * s_a + 2.5 * bg2,
            0.2 * s_b + 2.5 * bg1, 0.2 * s_b + 2.5 * bg2,
        )
        rk_ov = compute_fork_rank_bg_swap_preservation(
            0.2 * s_ctx + 2.5 * bg0, 0.2 * s_a + 2.5 * bg0, 0.2 * s_b + 2.5 * bg0,
            0.2 * s_ctx + 2.5 * bg1, 0.2 * s_a + 2.5 * bg1, 0.2 * s_b + 2.5 * bg1,
            0.2 * s_a + 2.5 * bg2, 0.2 * s_b + 2.5 * bg2,
            pred_a_clean=0.2 * s_a + 2.5 * bg0,
            pred_b_clean=0.2 * s_b + 2.5 * bg0,
            pred_a_bg1=0.2 * s_a + 2.5 * bg1,  # Copies bg1 instead of predicting state -> fails cross-BG!
            pred_b_bg1=0.2 * s_b + 2.5 * bg1,
        )

        self.assertGreater(snr_inv["ratio_of_means_act_to_bg_snr"], 8.0)
        self.assertLess(snr_ov["ratio_of_means_act_to_bg_snr"], 0.25)
        self.assertGreater(rk_inv["repr_pairwise_dist_spearman_clean_vs_unseen_bg1"], 0.98)
        self.assertEqual(rk_inv["cross_bg_2n_top1_retrieval_acc"], 1.0)
        self.assertLess(rk_ov["cross_bg_2n_top1_retrieval_acc"], 0.25)
        self.assertEqual(rk_inv["wm_rollout_fork_ranking"]["cross_bg1_to_unseen_bg2_fork_pair_acc"], 1.0)
        # CALI Asymmetric Action-vs-BG test: BG-invariant matches true action across BGs (1.0),
        # while BG-overridden fails (matches wrong action on same BG -> ~0.0)!
        self.assertEqual(rk_inv["wm_rollout_fork_ranking"]["asymmetric_action_beats_same_bg_acc"], 1.0)
        self.assertLess(rk_ov["wm_rollout_fork_ranking"]["asymmetric_action_beats_same_bg_acc"], 0.15)
        self.assertGreater(rk_inv["wm_rollout_fork_ranking"]["normalized_cross_bg2_margin_snr"], 10.0)
        self.assertLess(rk_ov["wm_rollout_fork_ranking"]["normalized_cross_bg2_margin_snr"], 0.10)

    def test_06_rem_p4_3_bit_identical_3arm_init_and_arm_names(self) -> None:
        """All 3 fair Phase 8B arms must match exact naming and REM-P4-3 bit-identical Flow & WM initializations."""
        self.assertEqual(ARM_NAMES_8B, ("g1_dual_raw_bg_rand_v8", "g1_dual_jepa_v8_zeroaug", "g1_dual_jepa_v8_cali_bg"))
        self.assertEqual(EVAL_DOMAINS_8B, ("clean_id", "unseen_mujoco_bg_swap", "visual_ood", "partial_occlusion"))

        shas = []
        for _ in range(3):
            set_all_seeds(POLICY_INIT_SEED)
            p = G1NavReachFlowPolicy(embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=4, action_dim=ACTION_DIM)
            shas.append(module_state_checksum(p))
        self.assertEqual(shas[0], shas[1])
        self.assertEqual(shas[1], shas[2])

        set_all_seeds(WM_INIT_SEED)
        w1 = DualViewG1Dinov2JEPAv8(raw_control=False, allow_random_init_for_unit_test=True)
        set_all_seeds(WM_INIT_SEED)
        w2 = DualViewG1Dinov2JEPAv8(raw_control=False, allow_random_init_for_unit_test=True)
        self.assertEqual(module_state_checksum(w1), module_state_checksum(w2))

    def test_07_fp32_multisignal_monitor_v8_calibration_and_monotonicity(self) -> None:
        """MultiSignalSurpriseMonitorV8 must be FP32 deterministic, zero-FPR on cal traces, and monotone under CUSUM."""
        zp = torch.linspace(-1.0, 1.0, EMBED_DIM, dtype=torch.float32)
        zo = zp + 0.2 * torch.cos(torch.arange(EMBED_DIM, dtype=torch.float32))
        self.assertEqual(compute_fp32_latent_surprise_metrics(zp, zo), compute_fp32_latent_surprise_metrics(zp, zo))

        rng = np.random.default_rng(88)
        traces = [
            (rng.normal(2.1, 0.25, size=28).clip(0.5, 4.0).tolist(), rng.normal(0.05, 0.01, size=28).clip(0.001, 0.2).tolist())
            for _ in range(20)
        ]
        mon = MultiSignalSurpriseMonitorV8.calibrate_from_closed_loop_episodes(traces)
        d = mon.to_dict()
        self.assertEqual(d["version"], "v8_fp32_multisignal_cusum")
        mon2 = MultiSignalSurpriseMonitorV8.from_dict(d)

        for l2s, cs in traces:
            mon2.reset()
            for l2v, cv in zip(l2s, cs):
                trig, _, _ = mon2.update(l2v, cv)
                self.assertFalse(trig)

        mon2.reset()
        trig_h, reason_h, _ = mon2.update(l2_err=9.5, cos_err=0.55)
        self.assertTrue(trig_h)
        self.assertIn("jepa_v8_hard_score", reason_h)

    def test_08_adaptive_t3_brake_ramp_c0_continuity_both_modes(self) -> None:
        """compute_adaptive_t3_brake_ramp preserves exact C0 holding torque across BOTH 0.15s visual & 0.04s shove modes."""
        self.assertFalse(is_severe_mechanical_impulse(detect_source="jepa_v8_latent_surprise", ext_wrench_n=0.0, tilt_deg=8.0))
        self.assertTrue(is_severe_mechanical_impulse(detect_source="s0_local_wrench_envelope", ext_wrench_n=55.0, tilt_deg=5.0))
        self.assertTrue(is_severe_mechanical_impulse(detect_source="jepa_v8_latent_surprise", ext_wrench_n=0.0, tilt_deg=19.5))

        q_entry = np.linspace(-0.4, 0.4, 29, dtype=np.float32)
        q_t2_ref = q_entry + np.linspace(0.015, -0.025, 29, dtype=np.float32)
        for is_sev, exp_dur, t2_kp in ((False, VISUAL_FAULT_RAMP_S, 2.8), (True, SEVERE_IMPULSE_RAMP_S, 3.6)):
            base_static_torque = t2_kp * (q_t2_ref - q_entry)
            for frac in (0.0, 0.25, 0.50, 0.75, 1.0, 1.5):
                dt = frac * exp_dur
                q_des, kp, kd, tau, u, ramp_s = compute_adaptive_t3_brake_ramp(
                    sim_t=4.0 + dt,
                    t3_enter_t=4.0,
                    q_t3_entry=q_entry,
                    q_t2_ref_entry=q_t2_ref,
                    is_severe_impulse=is_sev,
                    t2_kp_scale=t2_kp,
                )
                self.assertAlmostEqual(ramp_s, exp_dur, places=6)
                self.assertAlmostEqual(u, min(1.0, frac), places=6)
                np.testing.assert_allclose(kp * (q_des - q_entry), base_static_torque, rtol=0.0, atol=1e-5)
                if frac == 0.0:
                    self.assertAlmostEqual(kp, t2_kp, places=6)
                    np.testing.assert_allclose(q_des, q_t2_ref, atol=1e-6)
                if frac >= 1.0:
                    self.assertAlmostEqual(kp, 10.0, places=6)
                    self.assertAlmostEqual(kd, 6.5, places=6)
                    self.assertAlmostEqual(tau, 1.0, places=6)

    def test_09_qdd_seated_mrc_controller_limits_and_kp0_poweroff(self) -> None:
        """QDDSeatedMRCController obeys joint limits strictly via name_to_idx, lowers before kp=0 STO, & reports honest metrics."""
        jmap, q_def, q_lo, q_hi = _synthetic_g1_contract()
        ctrl = QDDSeatedMRCController(jmap, q_def, q_lo, q_hi)

        # Joint-limit safety margin check on BOTH mid-crouch and deep-seated poses
        for pose in (ctrl.q_mid_crouch, ctrl.q_deep_seated):
            self.assertTrue(np.all(pose >= q_lo + 0.02))
            self.assertTrue(np.all(pose <= q_hi - 0.02))
        # Deep seated knee flexion must be substantially deeper than mid-crouch!
        self.assertGreater(ctrl.q_deep_seated[jmap["left_knee_joint"]], ctrl.q_mid_crouch[jmap["left_knee_joint"]] + 0.4)

        # Trigger E-stop at t=2.0s; verify Tier 1 -> Tier 2 powered descent (sto=False) -> Tier 3 kp=0 ONLY when settled!
        q_curr = q_def.copy()
        entered_t2 = False
        entered_sto = False
        for step in range(160):
            sim_t = 2.0 + step * 0.02
            # Simulate progressive lowering from 0.78 -> 0.26 m once in Tier 2
            z_sim = 0.78 if not entered_t2 else max(0.26, 0.78 - 0.42 * (sim_t - 2.30))
            v_sim = np.array([0.05, 0.0, -0.25 if z_sim > 0.27 else -0.02], dtype=np.float32)
            res, meta = ctrl.step(
                sim_t=sim_t,
                cmd_vel_raw=np.array([0.5, 0.0, 0.0], dtype=np.float32),
                q_curr=q_curr,
                base_pos=np.array([1.0, 0.0, z_sim], dtype=np.float32),
                base_lin_vel=v_sim,
                base_ang_vel=np.zeros(3, dtype=np.float32),
                roll_rad=0.02,
                pitch_rad=0.10,
                estop_trigger=True,
                estop_reason="test_visual_fault",
            )
            if res.tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
                entered_t2 = True
                self.assertFalse(res.sto_active_drive_off)
                self.assertFalse(res.brake_engaged)
                self.assertGreater(res.kp_scale, 0.5)
                self.assertIsNotNone(res.q_des_override)
                self.assertTrue(np.all(res.q_des_override >= q_lo))
                self.assertTrue(np.all(res.q_des_override <= q_hi))
                np.testing.assert_array_equal(res.cmd_vel_safe, np.zeros(3, dtype=np.float32))
                # Must NOT prematurely cut power while still high (z > 0.55 m before 1.60 s timeout)!
                if z_sim > 0.55 and (sim_t - 2.30) < 1.50:
                    self.assertNotEqual(ctrl.phase, QDDSeatedPhase.TIER3_QDD_POWER_OFF_PASSIVE)
            elif res.tier == SafetyTier.TIER3_STO_BRAKE:
                entered_sto = True
                # True honest unbraked QDD STO: kp_scale == 0.0, passive kd > 0, brake_engaged == False!
                self.assertEqual(res.kp_scale, 0.0)
                self.assertGreater(res.kd_scale, 0.0)
                self.assertTrue(res.sto_active_drive_off)
                self.assertFalse(res.brake_engaged)
                self.assertLessEqual(float(meta["pelvis_z_at_sto_m"]), 0.381)
                break

        self.assertTrue(entered_t2)
        self.assertTrue(entered_sto)

        # Honest metric separation: seated pose at z=0.28m reports fell_upright=True AND controlled_low_energy_settle=True!
        hm = classify_qdd_seated_mrc_metrics(
            peak_tilt_deg=22.0,
            min_pelvis_z_m=0.28,
            final_pelvis_z_m=0.29,
            peak_az_post_fault_mps2=14.5,
            peak_az_post_sto_mps2=11.2,
            min_vz_post_fault_mps=-0.42,
            reached_sto_power_off=True,
            pelvis_z_at_sto_m=0.35,
        )
        self.assertFalse(hm["is_upright_standing_mrc"])
        self.assertTrue(hm["fell_upright"])
        self.assertTrue(hm["head_protected"])
        self.assertTrue(hm["controlled_low_energy_settle"])

    def test_10_adaptive_graded_brake_controller_source_routing(self) -> None:
        """AdaptiveGradedBrakeController routes visual faults to 0.15s smooth ramp & 55N shoves to 0.04s fast ramp."""
        jmap, q_def, q_lo, q_hi = _synthetic_g1_contract()
        ctrl = AdaptiveGradedBrakeController(jmap, q_def, q_lo, q_hi)

        # Visual fault -> 0.15 s ramp
        _, meta_v = ctrl.step(
            sim_t=2.0, cmd_vel_raw=np.array([0.4, 0.0, 0.0], dtype=np.float32), q_curr=q_def,
            base_pos=np.array([0.5, 0.0, 0.78], dtype=np.float32), base_lin_vel=np.zeros(3, dtype=np.float32),
            base_ang_vel=np.zeros(3, dtype=np.float32), roll_rad=0.0, pitch_rad=0.05,
            ext_wrench_n=0.0, estop_trigger=True, detect_source="jepa_v8_latent_surprise",
        )
        self.assertFalse(meta_v["severe_impulse_latched"])
        self.assertAlmostEqual(meta_v["selected_ramp_s"], VISUAL_FAULT_RAMP_S, places=6)

        # Severe 55N shove -> 0.04 s ramp + restored full Tier 1 torque (1.0)
        ctrl.reset()
        safe_s, meta_s = ctrl.step(
            sim_t=2.0, cmd_vel_raw=np.array([0.4, 0.0, 0.0], dtype=np.float32), q_curr=q_def,
            base_pos=np.array([0.5, 0.0, 0.78], dtype=np.float32), base_lin_vel=np.zeros(3, dtype=np.float32),
            base_ang_vel=np.zeros(3, dtype=np.float32), roll_rad=0.0, pitch_rad=0.05,
            ext_wrench_n=55.0, estop_trigger=True, detect_source="s0_local_wrench_envelope",
        )
        self.assertTrue(meta_s["severe_impulse_latched"])
        self.assertAlmostEqual(meta_s["selected_ramp_s"], SEVERE_IMPULSE_RAMP_S, places=6)
        self.assertAlmostEqual(safe_s.torque_scale, 1.0, places=6)

    def test_11_server_whitelist_dynamic_preview_and_safety_fsm_immutability(self) -> None:
        """Verify server non-privileged whitelist, dynamic preview formatting, and immutable safety_fsm.py."""
        srv_src = (THIS_DIR / "phase8b_s2s1_neural_server.py").read_text(encoding="utf-8")
        for forbidden in ("target_pos", "obstacle_pos", "world_xy", "beacon_pos", "goal_pos"):
            self.assertNotIn(forbidden, srv_src, f"Server referenced privileged key '{forbidden}'")
        for req_k in ("head_rgb_bytes", "chest_rgb_bytes", "proprio_14d"):
            self.assertIn(req_k, srv_src)

        prev_src = (THIS_DIR / "phase8b_make_preview.py").read_text(encoding="utf-8")
        self.assertNotIn("Trigger @ 15.3 ms", prev_src)
        self.assertIn("detect_latency_ms", prev_src)
        self.assertIn("Assumed Brake", prev_src)
        self.assertIn("Honest Unbraked QDD", prev_src)
        self.assertIn("Act-to-BG SNR", prev_src)
        self.assertIn("unseen_mujoco_bg_swap", prev_src)

        fsm_src = (THIS_DIR / "safety_fsm.py").read_text(encoding="utf-8")
        self.assertNotIn("phase8b", fsm_src.lower())

    def test_12_real_mjb_rem_p6_3_reset_and_cpu_mrc_physics_cal_seed_3100(self) -> None:
        """Real 29-DoF MuJoCo CPU verification on immutable g1_phase7b_scene.mjb + cal seed 3100 (ZERO GPU, ZERO blind seeds!)."""
        if not (IMMUTABLE_MJB.is_file() and (DEFAULT_S0_CKPT_W1 / "s0_contract.json").is_file()):
            self.skipTest("Immutable Phase 7B MJB / s0_ckpt_w1 not present in local scratch")

        env = Phase8BG1Env(mjb_path=IMMUTABLE_MJB, ckpt_dir=DEFAULT_S0_CKPT_W1, device="cpu", render_rgb=False)
        try:
            # 1. Verify BOTH cameras exist & REM-P6-3 restores actuators + arena materials at exact precision
            self.assertGreaterEqual(env.head_cam_id, 0)
            self.assertGreaterEqual(env.chest_cam_id, 0)
            env.reset(3100)
            env.apply_procedural_arena_bg(np.random.default_rng(77), palette_split="eval_unseen")
            env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp * 12.0
            env.model.actuator_biasprm[env.act_ids, 1] = -(env.base_kp * 12.0)
            env.model.actuator_biasprm[env.act_ids, 2] = -(env.base_kd * 10.0)
            env.model.actuator_forcerange[env.act_ids] = env.base_forcerange * 0.3
            env.reset(3101)
            np.testing.assert_allclose(env.model.actuator_gainprm[env.act_ids, 0], env.base_kp, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(env.model.actuator_biasprm[env.act_ids, 1], -env.base_kp, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(env.model.actuator_biasprm[env.act_ids, 2], -env.base_kd, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(env.model.actuator_forcerange[env.act_ids], env.base_forcerange, rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(env.model.mat_rgba, env.baseline_bg_snapshot.mat_rgba)
            np.testing.assert_array_equal(env.model.tex_data, env.baseline_bg_snapshot.tex_data)

            q_def = np.asarray(env.contract.default_joint_pos, dtype=np.float32)
            q_lo = np.asarray(env.contract.joint_limits_low, dtype=np.float32)
            q_hi = np.asarray(env.contract.joint_limits_high, dtype=np.float32)

            # 2. Real MuJoCo CPU physics check on cal seed 3100: AdaptiveGradedBrakeController under 55N torso shove!
            st = env.reset(3100)
            ctrl_a = AdaptiveGradedBrakeController(env.contract.joint_name_to_idx, q_def, q_lo, q_hi)
            peak_tilt_a, peak_az_lock_a = 0.0, 0.0
            fell_a = False
            t3_a = None
            walk_cmd = np.array([0.45, 0.0, 0.0, 0.0], dtype=np.float32)
            for s50 in range(280):  # 5.6 s @ 50 Hz
                sim_t = s50 * 0.02
                ext_f = {env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])} if (1.60 <= sim_t < 1.90) else {}
                ext_m = 55.0 if ext_f else 0.0
                det = sim_t >= 1.60
                q_now, _ = env.get_joint_state_policy_order()
                safe, ma = ctrl_a.step(
                    sim_t=sim_t, cmd_vel_raw=walk_cmd[:3], q_curr=q_now,
                    base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                    roll_rad=st["roll"], pitch_rad=st["pitch"],
                    com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                    ext_wrench_n=ext_m, estop_trigger=det,
                    detect_source="s0_local_wrench_envelope" if det else "",
                )
                if ma["t3_enter_t"] is not None and t3_a is None:
                    t3_a = float(ma["t3_enter_t"])
                st = env.step_s0_50hz(
                    np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32),
                    external_forces=ext_f, q_des_override=safe.q_des_override,
                    torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                )
                if sim_t >= 1.60:
                    peak_tilt_a = max(peak_tilt_a, float(st["tilt_deg"]))
                    if t3_a is not None and t3_a <= sim_t <= t3_a + 0.50:
                        peak_az_lock_a = max(peak_az_lock_a, float(st["max_abs_az"]))
                    if st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32:
                        fell_a = True
            self.assertTrue(ctrl_a.severe_impulse_latched)
            self.assertAlmostEqual(ctrl_a.selected_ramp_s, SEVERE_IMPULSE_RAMP_S, places=6)
            self.assertFalse(fell_a, f"AdaptiveGradedBrake fell on cal seed 3100 55N shove (tilt={peak_tilt_a:.1f}deg)")
            self.assertLess(peak_tilt_a, 45.0, f"AdaptiveGradedBrake tilt={peak_tilt_a:.1f}deg >= 45deg on cal seed 3100!")
            print(
                f"\n[cpu_phys_3100] AdaptiveBrake 55N shove: tilt={peak_tilt_a:.1f}deg, z_end={st['pos'][2]:.3f}m, "
                f"az_lock={peak_az_lock_a:.1f}m/s^2, ramp={ctrl_a.selected_ramp_s}s",
                flush=True,
            )

            # 3. Real MuJoCo CPU physics check on cal seed 3100: QDDSeatedMRCController under visual fault!
            st = env.reset(3100)
            ctrl_q = QDDSeatedMRCController(env.contract.joint_name_to_idx, q_def, q_lo, q_hi)
            peak_az_q, peak_az_q_sto = 0.0, 0.0
            min_z_q, min_vz_q = 99.0, 0.0
            for s50 in range(280):
                sim_t = s50 * 0.02
                det = sim_t >= 1.60
                q_now, _ = env.get_joint_state_policy_order()
                safe, mq = ctrl_q.step(
                    sim_t=sim_t, cmd_vel_raw=walk_cmd[:3], q_curr=q_now,
                    base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                    roll_rad=st["roll"], pitch_rad=st["pitch"],
                    com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                    estop_trigger=det, estop_reason="cal3100_visual_fault",
                )
                st = env.step_s0_50hz(
                    np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32),
                    q_des_override=safe.q_des_override,
                    torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                )
                if sim_t >= 1.60:
                    peak_az_q = max(peak_az_q, float(st["max_abs_az"]))
                    min_z_q = min(min_z_q, float(st["pos"][2]))
                    min_vz_q = min(min_vz_q, float(st["lin_vel_w"][2]))
                    if ctrl_q.sto_enter_t is not None:
                        peak_az_q_sto = max(peak_az_q_sto, float(st["max_abs_az"]))
            self.assertIsNotNone(ctrl_q.sto_enter_t, "QDDSeatedMRCController never reached kp=0 STO power-off!")
            self.assertLess(float(ctrl_q.pelvis_z_at_sto_m), 0.42, f"QDDSeatedMRC cut power too high: z={ctrl_q.pelvis_z_at_sto_m}")
            self.assertLess(peak_az_q, 25.0, f"QDDSeatedMRC peak |az| >= 25 m/s^2 on cal seed 3100: {peak_az_q:.1f}")
            self.assertLess(peak_az_lock_a, 30.0, f"AdaptiveBrake lockup |az| too high on cal seed 3100: {peak_az_lock_a:.1f}")
            print(
                f"[cpu_phys_3100] QDDSeatedMRC visual fault: z_at_sto={ctrl_q.pelvis_z_at_sto_m:.3f}m, "
                f"z_end={st['pos'][2]:.3f}m, az_post={peak_az_q:.1f}m/s^2, az_post_sto={peak_az_q_sto:.1f}m/s^2, "
                f"min_vz={min_vz_q:.2f}m/s",
                flush=True,
            )
        finally:
            env.close()

    def test_13_pipeline_preflight_guard_and_zero_2d_visual_ood_leakage(self) -> None:
        """Verify pipeline preflight GPU/VRAM/container guard & zero 2D visual_ood/occlusion leakage into BG randomization."""
        pipe_src = (THIS_DIR / "run_phase8b_pipeline.sh").read_text(encoding="utf-8")
        self.assertIn("P8B_GPU_ID", pipe_src)
        self.assertIn("500", pipe_src)
        self.assertIn("gpu0_desktop_peak_mib", pipe_src)
        self.assertIn("phase8b_collect_bg_pairs.py", pipe_src)
        self.assertIn("phase8b_train_jepa_and_policy.py", pipe_src)
        self.assertIn("phase8b_closed_loop_eval.py", pipe_src)
        self.assertIn("phase8b_make_preview.py", pipe_src)

        for fname in ("phase8b_mujoco_bg.py", "phase8b_collect_bg_pairs.py"):
            src = (THIS_DIR / fname).read_text(encoding="utf-8")
            self.assertNotIn("apply_visual_ood_frame", src, f"2D visual_ood leaked into {fname}")
            self.assertNotIn("apply_partial_occlusion_frame", src, f"Partial occlusion leaked into {fname}")

        # Verify transparent dual-camera 2D perturbation contract still holds for Suite A visual_ood / partial_occlusion
        rng = np.random.default_rng(7)
        h = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
        c = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
        ho, co = apply_dual_domain_perturbation(h, c, "visual_ood", 8000, 0)
        self.assertFalse(np.array_equal(h, ho) or np.array_equal(c, co))
        hocc, cocc = apply_dual_domain_perturbation(h, c, "partial_occlusion", 8000, 0)
        self.assertAlmostEqual(float(np.mean(np.any(hocc != h, axis=-1))), 0.18, delta=0.02)
        self.assertTrue(np.array_equal(c, cocc))

    def test_14_colab_security_shred_and_drive_target_guard(self) -> None:
        """REM-P8-5: Verify RAM-only access_token payload, unconditional zero-shred, validate_drive_target, & >=65s 403 backoff."""
        import tempfile
        import phase8b_colab_launch as p8l
        import phase8b_colab_runner as p8r

        # 1. Minimal payload strips refresh_token & client_secret completely
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_conf = td_p / "rclone.conf"
            fake_conf.write_text(
                "[gdrive]\n"
                "type = drive\n"
                "client_id = cid_dummy\n"
                "client_secret = SUPER_SECRET_CLIENT\n"
                'token = {"access_token":"tok_abc123","refresh_token":"SUPER_SECRET_REFRESH","expiry":"2099-01-01T00:00:00Z"}\n',
                encoding="utf-8",
            )
            payload = p8l.build_minimal_access_token_payload(fake_conf)
            self.assertIsNotNone(payload)
            self.assertEqual(payload["access_token"], "tok_abc123")
            self.assertNotIn("refresh_token", payload)
            self.assertNotIn("client_secret", payload)

            # 2. RefreshableGDriveClient immediately consumes & zero-shreds minimal JSON token file
            cli = p8r.RefreshableGDriveClient(conf_path=fake_conf)
            tok_file = td_p / ".rclone_refresh.json"
            tok_file.write_text(json.dumps({"access_token": "tok_fresh999", "expiry": "2099-01-01T00:00:00Z"}), encoding="utf-8")
            got = cli._read_token_from_file(tok_file, consume_and_shred=True)
            self.assertEqual(got, "tok_fresh999")
            self.assertFalse(tok_file.exists(), "Refresh token file must be immediately shredded after reading!")

            # 3. validate_drive_target hard-blocks forbidden Drive roots & traversal on BOTH download_file & upload_file
            dummy_local = td_p / "dummy.bin"
            dummy_local.write_bytes(b"123")
            for bad_rel in ("Restricted_Tenant/secret.txt", "../Restricted_Tenant/x", "OtherDir/x"):
                with self.assertRaises(ValueError):
                    cli.download_file(bad_rel, td_p / "out.bin", 999999999.0)
                with self.assertRaises(ValueError):
                    cli.upload_file(dummy_local, bad_rel, 999999999.0)

        # 4. RAM-only primary path, >=65s cumulative 403/429 backoff, and unconditional shred outside `if auto_unassign:`
        self.assertEqual(str(p8r.RCLONE_REFRESH_CONF), "/dev/shm/.rclone_refresh.json")
        self.assertGreaterEqual(sum(p8r.RATE_LIMIT_BACKOFF_SCHEDULE_S), 65.0)
        runner_src = (THIS_DIR / "phase8b_colab_runner.py").read_text(encoding="utf-8")
        self.assertIn("already_uploaded_hashes", runner_src)
        self.assertIn("shred_secret_file(secret_p)", runner_src)
        # Ensure unconditional shred appears BEFORE `report["auto_unassign_invoked"]` and NOT gated on `if auto_unassign:`
        shred_idx = runner_src.index("for secret_p in (RCLONE_SHM_CONF")
        pre_shred = runner_src[max(0, shred_idx - 180):shred_idx]
        self.assertNotIn("if auto_unassign:", pre_shred)

    def test_15_suite_b_horizon_and_preview_truthfulness(self) -> None:
        """REM-P8-1/2/3: Verify Suite B >=2.0s post-STO horizon, dynamic `tier > 0` trigger alignment, & honest chart/docstring labels."""
        import phase8b_make_preview as p8p

        # 1. Dynamic trigger index must point to first `tier > 0` (t=3.00s), NEVER `argmax(score)` (t=2.00s)!
        fake_trace = {
            "t": [1.80, 2.00, 2.40, 2.80, 3.00, 3.20],
            "score": [0.5, 6.54, 5.10, 4.90, 5.20, 4.80],  # peak at t=2.00s, below thr_hard!
            "cusum": [0.0, 5.0, 12.0, 18.0, 24.4, 28.0],   # CUSUM triggers at t=3.00s (idx 4)
            "tier": [0, 0, 0, 0, 1, 1],
        }
        trig_idx = p8p.find_trigger_trace_index(fake_trace, fault_inject_t_s=2.0, detect_latency_ms=1018.3)
        self.assertEqual(trig_idx, 4)
        self.assertAlmostEqual(fake_trace["t"][trig_idx], 3.00, places=6)

        # 2. Preview source must NOT mislabel repr pairwise-dist as Fork-Rank or use argmax(score) for trigger!
        prev_src = (THIS_DIR / "phase8b_make_preview.py").read_text(encoding="utf-8")
        self.assertIn("Repr Pairwise-Dist ρ ↑", prev_src)
        self.assertNotIn('label="Fork-Rank Spearman ρ ↑"', prev_src)
        self.assertNotIn('np.argmax(at["score"])', prev_src)
        self.assertNotIn("Clean Obstacle-Free Goal-Reach SR", prev_src)
        self.assertIn("--suite-b-json", prev_src)

        # 3. Suite B eval enforces >= 2.0s post-STO horizon & supports --suite-b-only
        eval_src = (THIS_DIR / "phase8b_closed_loop_eval.py").read_text(encoding="utf-8")
        self.assertIn("--suite-b-only", eval_src)
        self.assertIn("post_sto_horizon_complete", eval_src)
        self.assertIn("all_post_sto_horizons_complete", eval_src)

        # 4. Docstring parity on QDDSeatedMRCConfig.settle_z_threshold_m == 0.28 m
        mrc_src = (THIS_DIR / "phase8b_safety_mrc.py").read_text(encoding="utf-8")
        self.assertNotIn("z <= 0.38 m", mrc_src)
        self.assertIn("settle_z_threshold_m = 0.28 m", mrc_src)
        self.assertAlmostEqual(QDDSeatedMRCConfig().settle_z_threshold_m, 0.28, places=6)


if __name__ == "__main__":
    unittest.main()
