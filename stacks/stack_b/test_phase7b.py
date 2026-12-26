#!/usr/bin/env python3
"""Comprehensive CPU-only Unit Tests for Phase 7B (Dual-Camera G1 JEPA-v7 + Low-FPR FP32 CUSUM Trigger)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase7b_dinov2_jepa_v7 import (  # noqa: E402
    ACTION_DIM,
    BLIND_EVAL_SEEDS,
    CAL_VAL_SEEDS,
    EMBED_DIM,
    FAULT_EVAL_SEEDS,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ROLLOUT_K,
    WM_TRAIN_SEEDS,
    DualViewG1Dinov2JEPAv7,
    G1NavReachFlowPolicy,
    MultiSignalSurpriseMonitorV7,
    SIGReg,
    apply_dual_domain_perturbation,
    apply_mild_photojitter_frame,
    assert_no_blind_seed_leakage_7b,
    compute_fork_diff_loss,
    compute_fp32_latent_surprise_metrics,
    compute_smooth_t3_brake_ramp,
    module_state_checksum,
    set_all_seeds,
)
from phase7b_g1_env import (  # noqa: E402
    CHEST_CAM_SPEC,
    DEFAULT_S0_CKPT_W1,
    HEAD_CAM_SPEC,
    G1Phase7BEnv,
    build_g1_phase7b_mjb,
    forward_pitch_camera_quat_wxyz,
)


class TestPhase7BContracts(unittest.TestCase):
    def test_01_zero_blind_and_calibration_seed_leakage(self) -> None:
        """Train (3000..3099), Cal/Val (3100..3119), Suite A (8000..8023), and Suite B (8100..8111) must be 100% disjoint."""
        assert_no_blind_seed_leakage_7b(WM_TRAIN_SEEDS, enforce_train_pool=True, forbid_cal_val=True)
        assert_no_blind_seed_leakage_7b(CAL_VAL_SEEDS, enforce_train_pool=True, forbid_cal_val=False)
        self.assertTrue(set(WM_TRAIN_SEEDS).isdisjoint(CAL_VAL_SEEDS))
        self.assertTrue(set(WM_TRAIN_SEEDS).isdisjoint(BLIND_EVAL_SEEDS))
        self.assertTrue(set(CAL_VAL_SEEDS).isdisjoint(BLIND_EVAL_SEEDS))
        self.assertTrue(set(CAL_VAL_SEEDS).isdisjoint(FAULT_EVAL_SEEDS))
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_7b([3000, CAL_VAL_SEEDS[0]], enforce_train_pool=True, forbid_cal_val=True)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_7b([3000, BLIND_EVAL_SEEDS[0]], enforce_train_pool=False)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_7b([3000, FAULT_EVAL_SEEDS[0]], enforce_train_pool=False)

    def test_02_rem_p4_3_bit_identical_3arm_flow_init(self) -> None:
        """All 3 comparison arms MUST initialize bit-identical Flow policy weights."""
        shas = []
        models = []
        for _ in range(3):
            set_all_seeds(7072026)
            p = G1NavReachFlowPolicy(embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=4, action_dim=ACTION_DIM)
            shas.append(module_state_checksum(p))
            models.append(p)
        self.assertEqual(shas[0], shas[1])
        self.assertEqual(shas[1], shas[2])
        for k in models[0].state_dict():
            self.assertTrue(torch.equal(models[0].state_dict()[k], models[2].state_dict()[k]))

    def test_03_dual_cam_jepa_v7_forward_view_dropout_and_frozen_backbone(self) -> None:
        """Verify DualViewG1Dinov2JEPAv7 single-batch dual encode, view dropout, K=4 rollout, and frozen backbone."""
        m = DualViewG1Dinov2JEPAv7(raw_control=False, allow_random_init_for_unit_test=True)
        bb_before = module_state_checksum(m.backbone)
        h_rgb = torch.randint(0, 256, (2, HISTORY_SIZE, 224, 224, 3), dtype=torch.uint8)
        c_rgb = torch.randint(0, 256, (2, HISTORY_SIZE, 224, 224, 3), dtype=torch.uint8)
        h_tok, c_tok = m.extract_dual_tokens(h_rgb, c_rgb)
        self.assertEqual(h_tok.shape[:2], (2, HISTORY_SIZE))
        self.assertEqual(c_tok.shape[:2], (2, HISTORY_SIZE))

        drop_h = torch.tensor([[True, True, True], [False, False, False]])
        drop_c = torch.tensor([[False, False, False], [True, True, True]])
        z_ctx = m.encode_dual_tokens(h_tok, c_tok, drop_head_mask=drop_h, drop_chest_mask=drop_c)
        self.assertEqual(tuple(z_ctx.shape), (2, HISTORY_SIZE, EMBED_DIM))

        act_seq = torch.randn(2, HISTORY_SIZE - 1 + ROLLOUT_K, ACTION_DIM)
        preds = m.rollout_k_steps(z_ctx, act_seq)
        self.assertEqual(tuple(preds.shape), (2, ROLLOUT_K, EMBED_DIM))

        loss = compute_fork_diff_loss(preds, preds * 0.85, torch.randn_like(preds), torch.randn_like(preds)) + 0.01 * SIGReg()(
            z_ctx.transpose(0, 1)
        )
        loss.backward()
        for p in m.backbone.parameters():
            self.assertIsNone(p.grad)
        self.assertEqual(bb_before, module_state_checksum(m.backbone))

    def test_04_dual_raw_control_shape_and_non_collapse(self) -> None:
        """Arm 1 dual-cam raw control produces non-collapsed 192-d latents in single batched DINOv2 pass."""
        m = DualViewG1Dinov2JEPAv7(raw_control=True, allow_random_init_for_unit_test=True)
        h = torch.randint(0, 256, (4, 224, 224, 3), dtype=torch.uint8)
        c = torch.randint(0, 256, (4, 224, 224, 3), dtype=torch.uint8)
        z = m.encode_dual_pixels(h, c, backbone_bf16=False, force_fp32_latent=True)
        self.assertEqual(tuple(z.shape), (4, EMBED_DIM))
        self.assertEqual(z.dtype, torch.float32)
        self.assertGreater(float(z.std().item()), 0.05)

    def test_05_dual_domain_perturbation_and_mild_photojitter_contracts(self) -> None:
        """Verify visual_ood perturbs BOTH cams, partial_occlusion occludes ONLY head (~18%), and Mild-PhotoJitter stays ±15%."""
        rng = np.random.default_rng(42)
        head = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)
        chest = rng.integers(80, 180, size=(224, 224, 3), dtype=np.uint8)

        hc, cc = apply_dual_domain_perturbation(head, chest, "clean_id", 8000, 0)
        self.assertTrue(np.array_equal(head, hc) and np.array_equal(chest, cc))

        ho, co = apply_dual_domain_perturbation(head, chest, "visual_ood", 8000, 0)
        self.assertFalse(np.array_equal(head, ho))
        self.assertFalse(np.array_equal(chest, co))

        hocc, cocc = apply_dual_domain_perturbation(head, chest, "partial_occlusion", 8000, 0)
        diff_h = float(np.mean(np.any(hocc != head, axis=-1)))
        self.assertAlmostEqual(diff_h, 0.18, delta=0.02)
        self.assertTrue(np.array_equal(chest, cocc))

        # Mild-PhotoJitter preserves spatial uniformity (zero geometric cutout/waves on flat image!)
        flat = np.full((64, 64, 3), 120, dtype=np.uint8)
        jit = apply_mild_photojitter_frame(flat, np.random.default_rng(7), max_delta=0.15)
        self.assertEqual(int(jit.max() - jit.min()), 0)  # Uniform scalar transform on constant frame!
        self.assertGreaterEqual(int(jit[0, 0, 0]), int(120 * 0.84))
        self.assertLessEqual(int(jit[0, 0, 0]), int(120 * 1.16))

    def test_06_fp32_deterministic_surprise_and_cusum_monotonicity(self) -> None:
        """FP32 surprise is strictly deterministic, and CUSUM trigger is monotone and zero-FPR on clean cal traces."""
        z_pred = torch.linspace(-1.0, 1.0, EMBED_DIM, dtype=torch.float32)
        z_obs = z_pred + 0.15 * torch.sin(torch.arange(EMBED_DIM, dtype=torch.float32))
        l2_1, cos_1 = compute_fp32_latent_surprise_metrics(z_pred, z_obs)
        l2_2, cos_2 = compute_fp32_latent_surprise_metrics(z_pred, z_obs)
        self.assertEqual(l2_1, l2_2)
        self.assertEqual(cos_1, cos_2)
        self.assertGreater(l2_1, 0.0)
        self.assertGreaterEqual(cos_1, 0.0)

        rng = np.random.default_rng(77)
        cal_traces = [
            (rng.normal(2.0, 0.25, size=30).clip(0.5, 4.0).tolist(), rng.normal(0.05, 0.01, size=30).clip(0.001, 0.2).tolist())
            for _ in range(20)
        ]
        mon = MultiSignalSurpriseMonitorV7.calibrate_from_closed_loop_episodes(cal_traces)
        # Clean traces must give 0/20 false alarms
        for l2s, cs in cal_traces:
            mon.reset()
            for l2v, cv in zip(l2s, cs):
                trig, _, _ = mon.update(l2v, cv)
                self.assertFalse(trig)

        # Monotonic CUSUM escalation under sustained moderate anomaly
        mon.reset()
        prev_c = 0.0
        fired = False
        for _ in range(10):
            trig, _, info = mon.update(l2_err=3.4, cos_err=0.11)
            self.assertGreaterEqual(info["cusum"], prev_c)
            prev_c = info["cusum"]
            if trig:
                fired = True
                break
        self.assertTrue(fired)

        # Immediate hard trigger on large spike
        mon.reset()
        trig_h, reason_h, _ = mon.update(l2_err=10.0, cos_err=0.60)
        self.assertTrue(trig_h)
        self.assertIn("jepa_v7_hard_score", reason_h)

    def test_07_smooth_t3_brake_ramp_c0_torque_continuity(self) -> None:
        """Smooth 0.15 s linear T2->T3 ramp preserves exact C0 holding torque across u in [0, 1]."""
        q_entry = np.linspace(-0.5, 0.5, 29, dtype=np.float32)
        q_t2_ref = q_entry + np.linspace(0.01, -0.02, 29, dtype=np.float32)
        base_static_torque = 2.8 * (q_t2_ref - q_entry)

        for dt in (0.0, 0.04, 0.075, 0.12, 0.15, 0.30):
            q_des, kp, kd, tau, u = compute_smooth_t3_brake_ramp(
                sim_t=5.0 + dt,
                t3_enter_t=5.0,
                q_t3_entry=q_entry,
                q_t2_ref_entry=q_t2_ref,
                ramp_duration_s=0.15,
            )
            self.assertAlmostEqual(u, min(1.0, dt / 0.15), places=6)
            np.testing.assert_allclose(kp * (q_des - q_entry), base_static_torque, rtol=0.0, atol=1e-5)
            if dt == 0.0:
                self.assertAlmostEqual(kp, 2.8, places=6)
                self.assertAlmostEqual(kd, 2.4, places=6)
                np.testing.assert_allclose(q_des, q_t2_ref, atol=1e-6)
            if dt >= 0.15:
                self.assertAlmostEqual(kp, 12.0, places=6)
                self.assertAlmostEqual(kd, 10.0, places=6)
                self.assertAlmostEqual(tau, 1.0, places=6)

    def test_08_camera_quaternion_orthonormality_and_dual_mjspec_and_reset_restore(self) -> None:
        """Verify camera quats, dual-cam MjSpec compilation (when unitree repo available), and REM-P6-3 reset() restore at atol=1e-12."""
        for deg in (16.0, 10.0):
            q = np.asarray(forward_pitch_camera_quat_wxyz(deg), dtype=np.float64)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=9)
            R = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R, q)
            R = R.reshape(3, 3)
            # Optical axis (-z_cam) must point forward (+x) & pitched down (-z)
            look = -R[:, 2]
            self.assertAlmostEqual(float(look[0]), float(np.cos(np.radians(deg))), places=6)
            self.assertAlmostEqual(float(look[1]), 0.0, places=6)
            self.assertAlmostEqual(float(look[2]), float(-np.sin(np.radians(deg))), places=6)

        unitree_repo = Path("/scratch/embodied/repos/unitree_rl_mjlab")
        if unitree_repo.is_dir() and (DEFAULT_S0_CKPT_W1 / "s0_contract.json").is_file():
            with tempfile.TemporaryDirectory() as td:
                mjb = build_g1_phase7b_mjb(Path(td) / "test_g1_7b.mjb")
                env = G1Phase7BEnv(mjb_path=mjb, ckpt_dir=DEFAULT_S0_CKPT_W1, device="cpu", render_rgb=False)
                try:
                    # Verify BOTH cameras exist with exact pose & fovy
                    self.assertGreaterEqual(env.head_cam_id, 0)
                    self.assertGreaterEqual(env.chest_cam_id, 0)
                    np.testing.assert_allclose(env.model.cam_pos[env.head_cam_id], HEAD_CAM_SPEC["pos"], atol=1e-6)
                    np.testing.assert_allclose(env.model.cam_pos[env.chest_cam_id], CHEST_CAM_SPEC["pos"], atol=1e-6)
                    self.assertAlmostEqual(float(env.model.cam_fovy[env.head_cam_id]), 68.0, places=4)
                    self.assertAlmostEqual(float(env.model.cam_fovy[env.chest_cam_id]), 88.0, places=4)

                    # Verify REM-P6-3 reset restores base_kp, base_kd, base_forcerange at atol=1e-12
                    env.reset(3000)
                    env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp * 12.0
                    env.model.actuator_biasprm[env.act_ids, 1] = -(env.base_kp * 12.0)
                    env.model.actuator_biasprm[env.act_ids, 2] = -(env.base_kd * 10.0)
                    env.model.actuator_forcerange[env.act_ids] = env.base_forcerange * 0.3
                    env.reset(3001)
                    np.testing.assert_allclose(env.model.actuator_gainprm[env.act_ids, 0], env.base_kp, rtol=0.0, atol=1e-12)
                    np.testing.assert_allclose(env.model.actuator_biasprm[env.act_ids, 1], -env.base_kp, rtol=0.0, atol=1e-12)
                    np.testing.assert_allclose(env.model.actuator_biasprm[env.act_ids, 2], -env.base_kd, rtol=0.0, atol=1e-12)
                    np.testing.assert_allclose(env.model.actuator_forcerange[env.act_ids], env.base_forcerange, rtol=0.0, atol=1e-12)
                finally:
                    env.close()

    def test_09_server_nonprivileged_whitelist_and_dynamic_preview_formatting(self) -> None:
        """REM-P7-3: Verify server source reads zero privileged keys and preview chart formats trigger latency dynamically."""
        srv_src = (Path(__file__).resolve().parent / "phase7b_s2s1_neural_server.py").read_text(encoding="utf-8")
        for forbidden in ("target_pos", "obstacle_pos", "world_xy", "beacon_pos", "goal_pos"):
            self.assertNotIn(forbidden, srv_src, f"Server referenced privileged key {forbidden}")
        # Verify step_vision consumes only allowed non-privileged payload keys
        self.assertIn("head_rgb_bytes", srv_src)
        self.assertIn("chest_rgb_bytes", srv_src)
        self.assertIn("proprio_14d", srv_src)
        prev_src = (Path(__file__).resolve().parent / "phase7b_make_preview.py").read_text(encoding="utf-8")
        self.assertNotIn("Trigger @ 15.3 ms", prev_src, "Preview chart must read trigger latency dynamically from JSON")
        self.assertIn("detect_latency_ms", prev_src)


if __name__ == "__main__":
    unittest.main()
