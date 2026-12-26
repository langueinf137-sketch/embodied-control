#!/usr/bin/env python3
"""CPU-only unit-test gate for Phase 4B (V-JEPA 2-AC S2->S1 Distillation & Async Dual-Rate Hierarchy)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import vjepa2_s2_s1_phase4b as p4b  # noqa: E402


class TestPhase4BS2S1(unittest.TestCase):
    def test_1_s1_distillation_losses_and_zero_inference_overhead(self) -> None:
        torch.manual_seed(11)
        m_std = p4b.S1DINOv2WorldModel(token_dim=96, grid_hw=(4, 4), has_cls_token=True, embed_dim=48, action_dim=8, history_size=3, use_s2_distill_head=False)
        m_dis = p4b.S1DINOv2WorldModel(token_dim=96, grid_hw=(4, 4), has_cls_token=True, embed_dim=48, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=48)
        # Exact identical inference parameter count (training-only s2_align_head is dropped at inference!)
        self.assertEqual(m_std.inference_param_count(), m_dis.inference_param_count())

        tok = torch.randn(4, 7, 17, 96)
        act = torch.randn(4, 7, 8)
        z_s2 = torch.randn(4, 7, 48, requires_grad=True)

        z_s1 = m_dis.encode_tokens(tok)
        a_emb = m_dis.action_encoder(act)
        roll = z_s1[:, :3]
        preds = []
        for k in range(4):
            pn = m_dis.predict(roll[:, -3:], a_emb[:, k : k + 3])[:, -1:]
            preds.append(pn)
            roll = torch.cat([roll, pn], dim=1)

        loss_d, l_rel, l_dyn = p4b.compute_s2_to_s1_distill_losses(z_s1, preds, z_s2, m_dis.s2_align_head, history_size=3)
        self.assertTrue(torch.isfinite(loss_d).item())
        self.assertGreater(float(loss_d.item()), 0.0)
        loss_d.backward()
        # Teacher S2 tensor MUST stay strictly detached (zero gradient!)
        self.assertIsNone(z_s2.grad)
        self.assertGreater(float(m_dis.projector.out_head.weight.grad.abs().sum().item()), 0.0)

    def test_2_pickcube_equal_snr_flow_zero_goal_zero_privileged(self) -> None:
        rng = np.random.default_rng(42)
        N_ep, L = 10, 14
        N = N_ep * L
        qpos = rng.normal(0.0, 0.3, size=(N, 9)).astype(np.float32)
        tcp = rng.normal(0.0, 0.2, size=(N, 7)).astype(np.float32)
        prop16 = np.concatenate([qpos, tcp], axis=-1)
        actions = np.concatenate([qpos[:, :7] + rng.normal(0.0, 0.05, size=(N, 7)), rng.choice([-1.0, 1.0], size=(N, 1))], axis=-1).astype(np.float32)
        ep_starts = np.arange(0, N, L, dtype=np.int64)
        ep_lengths = np.full((N_ep,), L, dtype=np.int64)

        with tempfile.TemporaryDirectory() as td:
            snrs = []
            for scale in (0.05, 0.95):
                z_f = rng.normal(1.5, scale, size=(N, 32)).astype(np.float32)
                fd = p4b.build_pickcube_equal_snr_flow_data(z_f, prop16, actions, qpos, ep_starts, ep_lengths, chunk_size=8)
                pol, meta = p4b.train_pickcube_equal_snr_flow(
                    fd, chunk_size=8, epochs=2, batch_size=32, lr=1e-3, latent_noise_std=0.08,
                    seed=7, device=torch.device("cpu"), ckpt_path=Path(td) / f"f_{scale}.safetensors",
                )
                self.assertTrue(meta["equal_snr_standardized_before_noise"])
                self.assertAlmostEqual(meta["post_norm_zt_mean_dim_std"], 1.0, delta=0.03)
                snrs.append(meta["effective_relative_noise_snr_zt"])
                # Verify sample_chunks works purely from (z_t, 16D proprio) with ZERO goal input
                samp = pol.sample_chunks(torch.randn(1, 32), torch.randn(1, 16), num_samples=8, ode_steps=4)
                self.assertEqual(tuple(samp.shape), (8, 8, 8))
            self.assertAlmostEqual(snrs[0], snrs[1], places=4)

    def test_3_s2_progress_critic_training_and_auroc(self) -> None:
        torch.manual_seed(17)
        rng = np.random.default_rng(17)
        wm = p4b.VJEPA2AdaptedWorldModel(in_dim=32, num_tokens=4, embed_dim=32, action_dim=8, history_size=3)
        N_ep, L = 12, 14
        N = N_ep * L
        # Construct monotonic progress latents so forward t+4 is cleanly separable from backward t-4
        t_axis = np.tile(np.linspace(0.0, 1.0, L, dtype=np.float32), N_ep)[:, None]
        z_s2 = np.concatenate([t_axis * np.ones((N, 16), dtype=np.float32), rng.normal(0.0, 0.1, size=(N, 16)).astype(np.float32)], axis=-1)
        rel_act = rng.normal(0.0, 0.5, size=(N, 8)).astype(np.float32)
        ep_starts = np.arange(0, N, L, dtype=np.int64)
        ep_lengths = np.full((N_ep,), L, dtype=np.int64)
        with tempfile.TemporaryDirectory() as td:
            critic, meta = p4b.train_s2_progress_critic(
                wm, z_s2, rel_act, ep_starts, ep_lengths, n_train_ep=10,
                device=torch.device("cpu"), out_ckpt=Path(td) / "critic.safetensors",
                horizon=4, history_size=3, epochs=8, seed=17,
            )
            self.assertTrue((Path(td) / "critic.safetensors").is_file())
            self.assertEqual(len(meta["checkpoint_sha256"]), 64)
            self.assertGreater(meta["val_auroc"], 0.65)
            sc = critic(torch.randn(8, 32), torch.randn(8, 32))
            self.assertEqual(tuple(sc.shape), (8,))

    def test_4_async_dual_rate_trigger_policy(self) -> None:
        self.assertEqual(p4b.should_trigger_s2(0, 0.01, 0.01, k_s2=8), (True, "periodic_k8"))
        self.assertEqual(p4b.should_trigger_s2(8, 0.01, 0.01, k_s2=8), (True, "periodic_k8"))
        self.assertEqual(p4b.should_trigger_s2(3, 0.02, 0.05, k_s2=8, disp_thresh=0.08, jump_thresh=0.25), (False, "s1_fast_only"))
        self.assertEqual(p4b.should_trigger_s2(3, 0.12, 0.05, k_s2=8, disp_thresh=0.08, jump_thresh=0.25), (True, "high_dispersion"))
        self.assertEqual(p4b.should_trigger_s2(3, 0.02, 0.40, k_s2=8, disp_thresh=0.08, jump_thresh=0.25), (True, "visual_jump"))

    def test_5_3d_physical_probes_include_non_degenerate_cube_z(self) -> None:
        rng = np.random.default_rng(99)
        N = 200
        phys = rng.normal(0.0, 0.2, size=(N, 9)).astype(np.float32)
        W = rng.normal(0.0, 1.0, size=(9, 32)).astype(np.float32)
        z_c = phys @ W + rng.normal(0.0, 0.02, size=(N, 32)).astype(np.float32)
        z_o = z_c + rng.normal(0.0, 0.05, size=(N, 32)).astype(np.float32)
        z_m = z_c + rng.normal(0.0, 0.08, size=(N, 32)).astype(np.float32)
        res = p4b.evaluate_3d_physical_probes(z_c, z_o, z_m, phys, tr_end=160)
        self.assertGreater(res["9d_full_3d"]["clean_id"]["r2_mean"], 0.90)
        self.assertGreater(res["1d_cube_z"]["clean_id"]["r2_mean"], 0.90)
        self.assertIn("visual_ood", res["1d_cube_z"])
        self.assertIn("partial_occlusion", res["1d_cube_z"])

    def test_6_complete_18_pair_statistics_matrix(self) -> None:
        seeds = list(range(8000, 8012))
        eval_matrix = {}
        for d_i, dom in enumerate(p4b.THREE_DOMAINS):
            eval_matrix[dom] = {}
            for a_i, arm in enumerate(p4b.FOUR_ARMS):
                eps = []
                for s_i, s in enumerate(seeds):
                    solved = bool((s_i + a_i + d_i) % 2 == 0)
                    eps.append({
                        "seed": s,
                        "reached_cube": True,
                        "grasped_cube": solved or (s_i % 3 == 0),
                        "lifted_cube": solved,
                        "solved": solved,
                        "final_cube_to_goal_dist_m": 0.02 + 0.01 * ((s_i + a_i) % 5),
                    })
                eval_matrix[dom][arm] = {"episodes": eps}
        st = p4b.compute_phase4b_complete_paired_stats(eval_matrix, seeds)
        self.assertEqual(st["num_pairs_total"], 18)
        for dom in p4b.THREE_DOMAINS:
            self.assertEqual(len(st["by_domain"][dom]), 6)
            for pair_val in st["by_domain"][dom].values():
                self.assertIn("mcnemar_exact_p_2sided", pair_val)
                self.assertIn("fisher_exact_p_2sided", pair_val)
                self.assertIn("err_paired_t_p", pair_val)
                self.assertIn("err_wilcoxon_p", pair_val)
                self.assertIn("grasped_cube_stats", pair_val)
                self.assertIn("lifted_cube_stats", pair_val)

    def test_s1_standalone_vs_distilled_identical_init_under_same_seed(self) -> None:
        """REM-P4-3 (P2-4): pre-instantiation set_all_seeds yields 100% bit-identical shared weights."""
        seed = 9410
        p4b.set_all_seeds(seed)
        m_std = p4b.S1DINOv2WorldModel(
            token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False,
        )
        p4b.set_all_seeds(seed)
        m_dis = p4b.S1DINOv2WorldModel(
            token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192,
        )
        self.assertIsNone(m_std.s2_align_head)
        self.assertIsNotNone(m_dis.s2_align_head)
        self.assertEqual(m_std.inference_param_count(), m_dis.inference_param_count())
        self.assertEqual(m_std.inference_param_count(), 8542562)

        shared_std = dict(m_std.state_dict())
        shared_dis = {k: v for k, v in m_dis.state_dict().items() if not k.startswith("s2_align_head.")}
        self.assertEqual(set(shared_std.keys()), set(shared_dis.keys()))
        self.assertEqual(len(shared_std), 129)
        for name, tensor_std in shared_std.items():
            self.assertTrue(
                torch.equal(tensor_std, shared_dis[name]),
                f"Shared state_dict tensor mismatch under identical pre-instantiation seed: {name}",
            )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
