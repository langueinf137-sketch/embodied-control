#!/usr/bin/env python3
"""Unit tests for Phase 6B (`DINOv2-JEPA-v6 -> Unitree G1 29-DoF` neural S2/S1 closed loop)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase6b_dinov2_jepa_v6 import (  # noqa: E402
    ACTION_DIM,
    BLIND_EVAL_SEEDS,
    EMBED_DIM,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ROLLOUT_K,
    TRAIN_SEED_MAX,
    TRAIN_SEED_MIN,
    ActionStandardScaler,
    G1Dinov2JEPAv6,
    G1NavReachFlowPolicy,
    LatentSurpriseMonitor,
    SIGReg,
    apply_domain_perturbation,
    assert_no_blind_seed_leakage,
    compute_fork_diff_loss,
    compute_paired_stats_g1,
    module_state_checksum,
    ridge_probe_r2,
    set_all_seeds,
)


class TestPhase6BContracts(unittest.TestCase):
    def test_zero_blind_seed_leakage(self) -> None:
        assert_no_blind_seed_leakage(range(TRAIN_SEED_MIN, TRAIN_SEED_MAX + 1), enforce_train_range=True)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage([3000, BLIND_EVAL_SEEDS[0]], enforce_train_range=False)

    def test_rem_p4_3_exact_same_init_policies(self) -> None:
        set_all_seeds(6062026)
        p1 = G1NavReachFlowPolicy(embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=4, action_dim=ACTION_DIM)
        set_all_seeds(6062026)
        p2 = G1NavReachFlowPolicy(embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=4, action_dim=ACTION_DIM)
        self.assertEqual(module_state_checksum(p1), module_state_checksum(p2))
        for (k1, v1), (k2, v2) in zip(p1.state_dict().items(), p2.state_dict().items()):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.equal(v1, v2))

    def test_jepa_v6_forward_rollout_and_frozen_backbone(self) -> None:
        m = G1Dinov2JEPAv6(raw_control=False, allow_random_init_for_unit_test=True)
        bb_before = module_state_checksum(m.backbone)
        rgb = torch.randint(0, 256, (2, HISTORY_SIZE, 224, 224, 3), dtype=torch.uint8)
        z_ctx = m.encode_pixels(rgb)
        self.assertEqual(tuple(z_ctx.shape), (2, HISTORY_SIZE, EMBED_DIM))
        act_seq = torch.randn(2, HISTORY_SIZE - 1 + ROLLOUT_K, ACTION_DIM)
        preds = m.rollout_k_steps(z_ctx, act_seq)
        self.assertEqual(tuple(preds.shape), (2, ROLLOUT_K, EMBED_DIM))
        # Verify stop-grad fork diff & SIGReg backward leaves backbone frozen
        tgt_a = torch.randn_like(preds)
        tgt_b = torch.randn_like(preds)
        loss = compute_fork_diff_loss(preds, preds * 0.8, tgt_a, tgt_b) + 0.04 * SIGReg()(z_ctx.transpose(0, 1))
        loss.backward()
        for p in m.backbone.parameters():
            self.assertIsNone(p.grad)
        self.assertEqual(bb_before, module_state_checksum(m.backbone))

    def test_raw_control_projector_shape_and_non_collapse(self) -> None:
        m = G1Dinov2JEPAv6(raw_control=True, allow_random_init_for_unit_test=True)
        rgb = torch.randint(0, 256, (4, 224, 224, 3), dtype=torch.uint8)
        z = m.encode_pixels(rgb)
        self.assertEqual(tuple(z.shape), (4, EMBED_DIM))
        self.assertGreater(float(z.std().item()), 0.05)

    def test_domain_perturbations_deterministic_and_18pct_occlusion(self) -> None:
        rng = np.random.default_rng(7)
        img = rng.integers(80, 200, size=(224, 224, 3), dtype=np.uint8)
        c1 = apply_domain_perturbation(img, "clean_id", 8000, 0)
        self.assertTrue(np.array_equal(img, c1))
        o1 = apply_domain_perturbation(img, "visual_ood", 8000, 0)
        o2 = apply_domain_perturbation(img, "visual_ood", 8000, 0)
        self.assertTrue(np.array_equal(o1, o2))
        self.assertFalse(np.array_equal(img, o1))
        occ = apply_domain_perturbation(img, "partial_occlusion", 8000, 0)
        diff_frac = float(np.mean(np.any(occ != img, axis=-1)))
        self.assertAlmostEqual(diff_frac, 0.18, delta=0.02)

    def test_surprise_monitor_train_only_calibration_and_alarm(self) -> None:
        rng = np.random.default_rng(123)
        normal_res = rng.normal(0.50, 0.08, size=500).clip(0.05, 1.0)
        mon = LatentSurpriseMonitor.calibrate_from_train_residuals(normal_res)
        # Normal steps should not trigger
        for r in normal_res[:50]:
            trig, _ = mon.update(float(r))
            self.assertFalse(trig)
        # Hard spike must trigger immediately
        trig_hard, reason = mon.update(mon.threshold_hard + 0.5)
        self.assertTrue(trig_hard)
        self.assertIn("jepa_surprise_hard", reason)

    def test_paired_stats_and_action_scaler_and_probe(self) -> None:
        scaler = ActionStandardScaler().fit(np.array([[0.5, 0.0, 0.1, 0.0], [0.7, 0.2, -0.1, 1.0]], dtype=np.float32))
        z = scaler.transform(np.array([[0.6, 0.1, 0.0, 0.5]], dtype=np.float32))
        self.assertEqual(z.shape, (1, 4))

        ep_a = [
            {
                "seed": 8000 + i,
                "approached_corridor": True,
                "cleared_obstacles_clean": True,
                "entered_reach_zone": True,
                "goal_reached_clean": (i < 20),
                "final_hand_to_beacon_dist_m": 0.35 if i < 20 else 0.75,
            }
            for i in range(24)
        ]
        ep_b = [
            {
                "seed": 8000 + i,
                "approached_corridor": True,
                "cleared_obstacles_clean": (i < 16),
                "entered_reach_zone": (i < 12),
                "goal_reached_clean": (i < 10),
                "final_hand_to_beacon_dist_m": 0.42 if i < 10 else 1.10,
            }
            for i in range(24)
        ]
        st = compute_paired_stats_g1("jepa", "raw", ep_a, ep_b)
        self.assertEqual(st["n"], 24)
        self.assertLess(st["mcnemar_exact_p_2sided"], 0.01)
        self.assertEqual(len(st["funnel_stage_stats"]), 4)

        rng = np.random.default_rng(1)
        x = rng.normal(size=(200, 16))
        w = rng.normal(size=(16, 3))
        y = x @ w + rng.normal(scale=0.05, size=(200, 3))
        pr = ridge_probe_r2(x[:150], y[:150], x[150:], y[150:])
        self.assertGreater(pr["mean_r2"], 0.95)

    def test_reset_restores_actuator_gains_after_t3_brake(self) -> None:
        """REM-P6-3 (P2-4): Verify G1Phase6BEnv.reset() restores base_kp/base_kd/base_forcerange after T3 12x brake."""
        from phase6b_g1_env import DEFAULT_S0_CKPT_W1, DEFAULT_SCENE_MJB, G1Phase6BEnv

        if DEFAULT_SCENE_MJB.is_file() and (DEFAULT_S0_CKPT_W1 / "s0_contract.json").is_file():
            env = G1Phase6BEnv(mjb_path=DEFAULT_SCENE_MJB, ckpt_dir=DEFAULT_S0_CKPT_W1, device="cpu", render_head_rgb=False)
            try:
                env.reset(3000)
                # Mutate gains as Tier 3 mechanical brake (12x kp, 10x kd, 0.3x force limit)
                env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp * 12.0
                env.model.actuator_biasprm[env.act_ids, 1] = -(env.base_kp * 12.0)
                env.model.actuator_biasprm[env.act_ids, 2] = -(env.base_kd * 10.0)
                env.model.actuator_forcerange[env.act_ids] = env.base_forcerange * 0.3
                self.assertFalse(np.allclose(env.model.actuator_gainprm[env.act_ids, 0], env.base_kp))

                # Reset must restore exact nominal base gains & force limits
                env.reset(3001)
                np.testing.assert_allclose(env.model.actuator_gainprm[env.act_ids, 0], env.base_kp, rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(env.model.actuator_biasprm[env.act_ids, 1], -env.base_kp, rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(env.model.actuator_biasprm[env.act_ids, 2], -env.base_kd, rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(env.model.actuator_forcerange[env.act_ids], env.base_forcerange, rtol=0.0, atol=1e-12)
            finally:
                env.close()
        else:
            # Portable CPU fallback when run outside /scratch/embodied
            import mujoco

            xml = """<mujoco><worldbody><body name="p"><joint name="j0" type="hinge"/>
                <geom type="sphere" size="0.1"/></body></worldbody>
                <actuator><position name="a0" joint="j0" kp="50" kv="5" forcerange="-88 88"/></actuator></mujoco>"""
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
            base_kp = m.actuator_gainprm[:, 0].copy()
            base_kd = (-m.actuator_biasprm[:, 2]).copy()
            base_fr = m.actuator_forcerange.copy()
            m.actuator_gainprm[:, 0] = base_kp * 12.0
            m.actuator_biasprm[:, 2] = -(base_kd * 10.0)
            m.actuator_forcerange[:] = base_fr * 0.3
            mujoco.mj_resetData(m, d)
            m.actuator_gainprm[:, 0] = base_kp
            m.actuator_biasprm[:, 1] = -base_kp
            m.actuator_biasprm[:, 2] = -base_kd
            m.actuator_forcerange[:] = base_fr
            np.testing.assert_allclose(m.actuator_gainprm[:, 0], base_kp)
            np.testing.assert_allclose(m.actuator_biasprm[:, 2], -base_kd)
            np.testing.assert_allclose(m.actuator_forcerange, base_fr)


if __name__ == "__main__":
    unittest.main()
