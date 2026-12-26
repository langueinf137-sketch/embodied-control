#!/usr/bin/env python3
"""CPU-only unit-test gate (9 tests) for Phase 5B: DualView OOD Resolution & 3-Task Generalist S1-Distilled-v5."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    THIS_DIR,
    Path("/workspace/stacks/jepa_lewm"),
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
    Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"),
    Path("/scratch/embodied/repos/le-wm"),
    Path("/scratch/embodied/repos/vjepa2"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import collect_pullcube_phase5 as cp5  # noqa: E402
import make_phase5b_preview as mp5  # noqa: E402
import phase5b_dualview_multitask as p5b  # noqa: E402
from maniskill_fork_jepa import ActionStandardScaler  # noqa: E402
from phase4_eval_contract import BLIND_EVAL_SEEDS, EVAL_DOMAINS, assert_no_blind_seed_leakage  # noqa: E402
from vjepa2_ac_phase3b import (  # noqa: E402
    DemoWindowGridDataset,
    ForkGridDataset,
    VJEPA2AdaptedWorldModel,
    set_all_seeds,
    train_vjepa2_adapted_v3,
)
from vjepa2_s2_s1_phase4b import S1DINOv2WorldModel, compute_s2_to_s1_distill_losses  # noqa: E402


class TestPhase5BMultitask(unittest.TestCase):
    def test_1_pullcube_apache2_license_firewall_and_seed_guard(self) -> None:
        # HC-6 allowlist accepts procedural Apache-2.0 tasks and rejects YCB/NC tasks
        for ok_task in ("PushCube-v1", "PullCube-v1", "PickCube-v1"):
            cp5.assert_commercial_safe_phase5_task(ok_task)
        with self.assertRaises(ValueError):
            cp5.assert_commercial_safe_phase5_task("PickSingleYCB-v1")
        with self.assertRaises(ValueError):
            cp5.assert_commercial_safe_phase5_task("OpenCabinetDrawer-v1")

        # Verify PullCube-v1 ManiSkill source is 100% procedural (zero YCB/mesh assets)
        lic = cp5.verify_pullcube_procedural_apache2()
        self.assertTrue(lic["procedural_primitives_only"])
        self.assertEqual(lic["forbidden_asset_hits"], [])
        self.assertEqual(lic["license_tier"], "commercial_safe")

        # Seed leakage guard accepts 3000..3199 and hard-blocks overlap with 8000..8047
        assert_no_blind_seed_leakage(range(3000, 3200), enforce_train_range=True)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage([3000, 8000], enforce_train_range=False)

    def test_2_dualview_view_dropout_never_drops_both_and_zero_inference_overhead(self) -> None:
        g = torch.Generator()
        g.manual_seed(123)
        vm = p5b.sample_view_dropout_mask(2000, p_drop=0.20, generator=g)
        self.assertEqual(tuple(vm.shape), (2000, 2))
        # Never [0, 0]
        self.assertTrue(bool((vm.sum(dim=-1) >= 1.0).all().item()))
        both_frac = float(((vm[:, 0] == 1.0) & (vm[:, 1] == 1.0)).float().mean().item())
        b_only_frac = float(((vm[:, 0] == 1.0) & (vm[:, 1] == 0.0)).float().mean().item())
        h_only_frac = float(((vm[:, 0] == 0.0) & (vm[:, 1] == 1.0)).float().mean().item())
        self.assertAlmostEqual(both_frac, 0.80, delta=0.04)
        self.assertAlmostEqual(b_only_frac, 0.10, delta=0.03)
        self.assertAlmostEqual(h_only_frac, 0.10, delta=0.03)

        # DualViewS1DINOv2WorldModel zero inference overhead + teacher detached
        set_all_seeds(77)
        m_no = p5b.DualViewS1DINOv2WorldModel(token_dim=96, grid_hw=(4, 4), embed_dim=48, use_s2_distill_head=False)
        set_all_seeds(77)
        m_yes = p5b.DualViewS1DINOv2WorldModel(token_dim=96, grid_hw=(4, 4), embed_dim=48, use_s2_distill_head=True, s2_dim=48)
        self.assertEqual(m_no.inference_param_count(), m_yes.inference_param_count())
        sd_no = dict(m_no.state_dict())
        sd_yes = {k: v for k, v in m_yes.state_dict().items() if not k.startswith("s2_align_head.")}
        self.assertEqual(set(sd_no.keys()), set(sd_yes.keys()))
        for k in sd_no:
            self.assertTrue(torch.equal(sd_no[k], sd_yes[k]), f"DualView init mismatch: {k}")

        bt = torch.randn(4, 7, 17, 96)
        ht = torch.randn(4, 7, 17, 96)
        act = torch.randn(4, 7, 8)
        z_s2 = torch.randn(4, 7, 48, requires_grad=True)
        vm_b = p5b.sample_view_dropout_mask(4, p_drop=0.20, generator=g)
        z_dv = m_yes.encode_dual_tokens(bt, ht, view_mask=vm_b)
        self.assertEqual(tuple(z_dv.shape), (4, 7, 48))
        a_emb = m_yes.action_encoder(act)
        roll = z_dv[:, :3]
        preds = []
        for k in range(4):
            pn = m_yes.predict(roll[:, -3:], a_emb[:, k : k + 3])[:, -1:]
            preds.append(pn)
            roll = torch.cat([roll, pn], dim=1)
        loss_d, _, _ = compute_s2_to_s1_distill_losses(z_dv, preds, z_s2, m_yes.s2_align_head, history_size=3)
        loss_d.backward()
        self.assertIsNone(z_s2.grad)

    def test_3_mild_photojitter_strictly_distinct_from_visual_ood(self) -> None:
        # On a spatially uniform constant RGB image, Mild-PhotoJitter MUST remain 100% spatially uniform
        # (proving ZERO spatial lighting gradients, ZERO sinusoidal waves, ZERO clutter shapes, ZERO occlusion boxes!)
        flat = np.full((64, 64, 3), [120, 140, 160], dtype=np.uint8)
        rng = np.random.default_rng(42)
        changed_any = False
        for _ in range(10):
            out = p5b.apply_mild_photojitter(flat, rng=rng, strength=0.15)
            self.assertEqual(out.shape, flat.shape)
            self.assertEqual(out.dtype, np.uint8)
            # Every single pixel must be identical -> spatial std strictly 0.0!
            self.assertEqual(float(out.astype(np.float32).std(axis=(0, 1)).max()), 0.0)
            if not np.array_equal(out, flat):
                changed_any = True
        self.assertTrue(changed_any)

    def test_4_pre_instantiation_same_seed_identical_weights_multitask_s1(self) -> None:
        # REM-P4-3: S1-Standalone vs S1-Distilled-v5 share 129/129 bit-exact init state_dict tensors
        set_all_seeds(9500)
        m_std = S1DINOv2WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False)
        set_all_seeds(9500)
        m_dis = S1DINOv2WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192)
        self.assertEqual(m_std.inference_param_count(), m_dis.inference_param_count())
        self.assertEqual(m_std.inference_param_count(), 8542562)
        sd_std = dict(m_std.state_dict())
        sd_dis = {k: v for k, v in m_dis.state_dict().items() if not k.startswith("s2_align_head.")}
        self.assertEqual(len(sd_std), 129)
        self.assertEqual(set(sd_std.keys()), set(sd_dis.keys()))
        for k in sd_std:
            self.assertTrue(torch.equal(sd_std[k], sd_dis[k]), f"REM-P4-3 mismatch: {k}")

        # Same pre-instantiation alignment on GoalConditionedFlowPolicy
        set_all_seeds(9530)
        f1 = p5b.GoalConditionedFlowPolicy(embed_dim=192, task_dim=3, chunk_size=8)
        set_all_seeds(9530)
        f2 = p5b.GoalConditionedFlowPolicy(embed_dim=192, task_dim=3, chunk_size=8)
        for k, v in f1.state_dict().items():
            self.assertTrue(torch.equal(v, f2.state_dict()[k]), f"Flow init mismatch: {k}")

    def test_5_goal_conditioned_and_multitask_equal_snr_flow(self) -> None:
        rng = np.random.default_rng(55)
        n_ep, L = 12, 12
        N = n_ep * L
        qpos = rng.normal(0.0, 0.3, size=(N, 9)).astype(np.float32)
        tcp = rng.normal(0.0, 0.2, size=(N, 7)).astype(np.float32)
        prop16 = np.concatenate([qpos, tcp], axis=-1)
        goal3 = rng.normal(0.1, 0.1, size=(N, 3)).astype(np.float32)
        acts = np.concatenate([qpos[:, :7] + rng.normal(0.0, 0.04, size=(N, 7)), rng.choice([-1.0, 1.0], size=(N, 1))], axis=-1).astype(np.float32)
        ep_starts = np.arange(0, N, L, dtype=np.int64)
        ep_lengths = np.full((n_ep,), L, dtype=np.int64)
        ep_tids = np.array([i % 3 for i in range(n_ep)], dtype=np.int64)
        tr_mask = np.array([i < 9 for i in range(n_ep)], dtype=bool)

        # Verify causal proprio-gated goal feature stays EXACT 0.0 for empty-closed (Push/Pull) and open-hand (Pick reach),
        # and activates strictly when holding 4cm cube (0.008 < fw < 0.032)
        p_closed = np.zeros((16,), dtype=np.float32)  # fw = 0.0 -> Push/Pull
        p_open = np.zeros((16,), dtype=np.float32); p_open[7:9] = 0.04  # fw = 0.04 -> PickCube reach
        p_hold = np.zeros((16,), dtype=np.float32); p_hold[7:9] = 0.018; p_hold[9:12] = [0.1, 0.2, 0.3]
        g_xyz = np.array([0.3, 0.2, 0.5], dtype=np.float32)
        self.assertTrue(np.allclose(p5b.compute_causal_goal_feature_np(p_closed, g_xyz), 0.0))
        self.assertTrue(np.allclose(p5b.compute_causal_goal_feature_np(p_open, g_xyz), 0.0))
        cg_hold = p5b.compute_causal_goal_feature_np(p_hold, g_xyz)
        self.assertTrue(np.allclose(cg_hold, [0.2, 0.0, 0.2, 1.0], atol=1e-6))

        with tempfile.TemporaryDirectory() as td:
            snrs = []
            for scale in (0.04, 1.15):
                z = rng.normal(2.0, scale, size=(N, 32)).astype(np.float32)
                fd = p5b.build_goal_flow_dataset(
                    [z], prop16, goal3, acts, qpos, ep_starts, ep_lengths,
                    ep_task_ids=ep_tids, chunk_size=8, train_ep_mask=tr_mask,
                )
                self.assertTrue(np.allclose(fd["g_mean"], 0.0))
                pol, meta = p5b.train_goal_equal_snr_flow(
                    fd, epochs=2, batch_size=32, lr=1e-3, latent_noise_std=0.08, seed=19,
                    device=torch.device("cpu"), ckpt_path=Path(td) / f"mt_{scale}.safetensors", task_balanced=True,
                )
                self.assertTrue(meta["equal_snr_standardized_before_noise"])
                self.assertAlmostEqual(meta["post_norm_z_mean_dim_std"], 1.0, delta=0.03)
                snrs.append(meta["effective_relative_noise_snr_zt"])
                samp = pol.sample_chunks(torch.randn(1, 32), torch.randn(1, 16), torch.randn(1, 4), task_oh=torch.tensor([[0.0, 1.0, 0.0]]), num_samples=4, ode_steps=4)
                self.assertEqual(tuple(samp.shape), (4, 8, 8))
            self.assertAlmostEqual(snrs[0], snrs[1], places=4)

    def test_6_dual_latency_and_multitask_pooled_exact_stats(self) -> None:
        # Verify per-task (n=48), per-domain pooled (n=144), and grand-pooled (n=432) exact McNemar
        seeds = list(BLIND_EVAL_SEEDS)
        ev = {d: {t: {} for t in p5b.THREE_TASKS} for d in EVAL_DOMAINS}
        expected_gain = 0
        expected_reg = 0
        for di, dom in enumerate(EVAL_DOMAINS):
            for ti, task in enumerate(p5b.THREE_TASKS):
                eps_a, eps_b = [], []
                for si, s in enumerate(seeds):
                    sa = (si % 3 != 0)
                    sb = (si % 4 == 0)
                    if sa and not sb:
                        expected_gain += 1
                    elif sb and not sa:
                        expected_reg += 1
                    row_a = {
                        "seed": s, "solved": sa, "final_cube_to_goal_dist_m": 0.03 if sa else 0.18,
                        "reached_cube": True, "grasped_cube": sa or (si % 2 == 0), "lifted_cube": sa,
                    }
                    row_b = {
                        "seed": s, "solved": sb, "final_cube_to_goal_dist_m": 0.04 if sb else 0.22,
                        "reached_cube": True, "grasped_cube": sb, "lifted_cube": sb,
                    }
                    eps_a.append(row_a)
                    eps_b.append(row_b)
                ev[dom][task]["multitask_s1_distilled_v5"] = {"episodes": eps_a}
                ev[dom][task]["multitask_s1_standalone"] = {"episodes": eps_b}

        st = p5b.compute_multitask_paired_stats(ev)
        self.assertEqual(st["by_domain_task_n48"]["clean_id"]["PickCube-v1"]["n"], 48)
        self.assertIn("funnel_stage_stats", st["by_domain_task_n48"]["clean_id"]["PickCube-v1"])
        self.assertEqual(st["by_domain_pooled_n144"]["clean_id"]["n"], 144)
        gp = st["grand_pooled_n432"]
        self.assertEqual(gp["n"], 432)
        self.assertEqual(gp["paired_counts"]["FT_gain"], expected_gain)
        self.assertEqual(gp["paired_counts"]["TF_regression"], expected_reg)
        ref_p = float(binomtest(expected_gain, expected_gain + expected_reg, 0.5, alternative="two-sided").pvalue)
        self.assertAlmostEqual(gp["mcnemar_exact_p_2sided"], ref_p, places=12)

    def test_7_multitask_resume_auto_roundtrip_cpu(self) -> None:
        rng = np.random.default_rng(88)
        n_ep, L = 24, 10  # 24 * 4 = 96 windows >= batch_size=64
        N = n_ep * L
        grid = rng.normal(0.0, 0.5, size=(N, 16, 32)).astype(np.float32)
        rel_a = rng.normal(0.0, 1.0, size=(N, 8)).astype(np.float32)
        ep_starts = np.arange(0, N, L, dtype=np.int64)
        ep_lens = np.full((n_ep,), L, dtype=np.int64)
        n_f = 40  # >= fork batch_size=32
        f_ctx = rng.normal(0.0, 0.5, size=(n_f, 3, 16, 32)).astype(np.float32)
        f_f1 = rng.normal(0.0, 0.5, size=(n_f, 16, 32)).astype(np.float32)
        f_f2 = rng.normal(0.0, 0.5, size=(n_f, 16, 32)).astype(np.float32)
        f_ca = rng.normal(0.0, 1.0, size=(n_f, 2, 8)).astype(np.float32)
        f_a1 = rng.normal(0.0, 1.0, size=(n_f, 8)).astype(np.float32)
        f_a2 = rng.normal(0.0, 1.0, size=(n_f, 8)).astype(np.float32)

        demo_ds = DemoWindowGridDataset(grid, rel_a, ep_starts, ep_lens, list(range(n_ep)), win_len=7)
        fork_ds = ForkGridDataset(f_ctx, f_f1, f_f2, f_ca, f_a1, f_a2, np.arange(n_f))
        scaler = ActionStandardScaler.fit(rel_a)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "s2_mt"
            m1 = VJEPA2AdaptedWorldModel(in_dim=32, num_tokens=16, embed_dim=32, action_dim=8, history_size=3)
            r1 = train_vjepa2_adapted_v3(m1, demo_ds, fork_ds, scaler, out_dir=out_dir, epochs=2, resume_mode="fresh", device=torch.device("cpu"), seed=41)
            self.assertEqual(r1["resumed_from_epoch"], 0)
            self.assertEqual(r1["final_epoch"], 2)
            self.assertTrue(np.isfinite(r1["final_loss"]))
            sha1 = r1["checkpoint_meta"]["model_sha256"]

            m2 = VJEPA2AdaptedWorldModel(in_dim=32, num_tokens=16, embed_dim=32, action_dim=8, history_size=3)
            r2 = train_vjepa2_adapted_v3(m2, demo_ds, fork_ds, scaler, out_dir=out_dir, epochs=4, resume_mode="auto", device=torch.device("cpu"), seed=41)
            self.assertEqual(r2["resumed_from_epoch"], 2)
            self.assertEqual(r2["final_epoch"], 4)
            self.assertTrue(np.isfinite(r2["final_loss"]))
            sha2 = r2["checkpoint_meta"]["model_sha256"]
            self.assertEqual(len(sha2), 64)
            self.assertNotEqual(sha1, sha2)

    def test_8_preview_script_smoke_under_1mb(self) -> None:
        # Build minimal synthetic report JSON matching Phase 5B schema and verify PNG generation < 1 MB
        def _mk_arm(sr: float, gr: float, step_ms: float, rep_ms: float) -> dict:
            return {
                "success_rate": sr,
                "funnel": {"grasped_cube_rate": gr, "lifted_cube_rate": sr},
                "mean_step_latency_ms": step_ms,
                "mean_replan_latency_ms": rep_ms,
            }

        fake_rep = {
            "part_5b1_dualview_ood": {
                "closed_loop_eval_matrix": {
                    d: {
                        "singleview_s1_distilled_19d": _mk_arm(0.50, 0.70, 8.4, 16.7),
                        "dualview_s1_distilled_drop20": _mk_arm(0.60, 0.80, 15.2, 30.1),
                        "dualview_s1_distilled_photojitter": _mk_arm(0.75, 0.88, 15.3, 30.2),
                    }
                    for d in EVAL_DOMAINS
                }
            },
            "part_5b2_multitask_generalist": {
                "closed_loop_eval_matrix": {
                    d: {
                        t: {
                            "multitask_s1_standalone": _mk_arm(0.45, 0.55, 8.6, 17.1),
                            "multitask_s1_distilled_v5": _mk_arm(0.68, 0.78, 8.4, 16.8),
                        }
                        for t in p5b.THREE_TASKS
                    }
                    for d in EVAL_DOMAINS
                },
                "paired_stats": {
                    "by_domain_pooled_n144": {
                        d: {"a_sr": 0.68, "b_sr": 0.45, "mcnemar_exact_p_2sided": 0.0012}
                        for d in EVAL_DOMAINS
                    },
                    "grand_pooled_n432": {"a_sr": 0.68, "b_sr": 0.45, "mcnemar_exact_p_2sided": 1.2e-6},
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            rj = Path(td) / "rep.json"
            png = Path(td) / "preview.png"
            rj.write_text(json.dumps(fake_rep), encoding="utf-8")
            info = mp5.generate_phase5b_preview(rj, png)
            self.assertTrue(png.is_file())
            self.assertLess(info["size_kb"], 1024.0)
            self.assertGreater(info["size_kb"], 10.0)
            self.assertEqual(len(info["sha256"]), 64)

    def test_9_train_dualview_s1_wm_end_to_end_cpu(self) -> None:
        from safetensors.torch import load_file as safetensors_load  # noqa: PLC0415

        rng = np.random.default_rng(707)
        n_ep, L = 24, 10
        N = n_ep * L
        b_tok = rng.normal(0.0, 0.3, size=(N, 17, 64)).astype(np.float32)
        h_tok = rng.normal(0.0, 0.3, size=(N, 17, 64)).astype(np.float32)
        b_jit = b_tok + rng.normal(0.0, 0.05, size=b_tok.shape).astype(np.float32)
        h_jit = h_tok + rng.normal(0.0, 0.05, size=h_tok.shape).astype(np.float32)
        rel_a = rng.normal(0.0, 1.0, size=(N, 8)).astype(np.float32)
        s2_z = rng.normal(0.0, 0.5, size=(N, 48)).astype(np.float32)
        ep_starts = np.arange(0, N, L, dtype=np.int64)
        ep_lens = np.full((n_ep,), L, dtype=np.int64)

        n_f = 36
        ctx_b = rng.normal(0.0, 0.3, size=(n_f, 3, 17, 64)).astype(np.float32)
        f1_b = rng.normal(0.0, 0.3, size=(n_f, 17, 64)).astype(np.float32)
        f2_b = rng.normal(0.0, 0.3, size=(n_f, 17, 64)).astype(np.float32)
        ctx_h = rng.normal(0.0, 0.3, size=(n_f, 3, 17, 64)).astype(np.float32)
        f1_h = rng.normal(0.0, 0.3, size=(n_f, 17, 64)).astype(np.float32)
        f2_h = rng.normal(0.0, 0.3, size=(n_f, 17, 64)).astype(np.float32)
        ctx_a = rng.normal(0.0, 1.0, size=(n_f, 2, 8)).astype(np.float32)
        a1 = rng.normal(0.0, 1.0, size=(n_f, 8)).astype(np.float32)
        a2 = rng.normal(0.0, 1.0, size=(n_f, 8)).astype(np.float32)
        s2_ctx = rng.normal(0.0, 0.5, size=(n_f, 3, 48)).astype(np.float32)
        s2_f1 = rng.normal(0.0, 0.5, size=(n_f, 48)).astype(np.float32)
        s2_f2 = rng.normal(0.0, 0.5, size=(n_f, 48)).astype(np.float32)

        demo_ds = p5b.DualViewDemoWindowDataset(
            b_tok, h_tok, rel_a, ep_starts, ep_lens, range(n_ep), win_len=7, s2_teacher_z=s2_z,
            base_tokens_jitter=b_jit, hand_tokens_jitter=h_jit, jitter_prob=0.50,
        )
        fork_ds = p5b.DualViewForkDataset(
            ctx_b, f1_b, f2_b, ctx_h, f1_h, f2_h, ctx_a, a1, a2, np.arange(n_f), s2_ctx, s2_f1, s2_f2,
        )
        set_all_seeds(707)
        m = p5b.DualViewS1DINOv2WorldModel(token_dim=64, grid_hw=(4, 4), embed_dim=48, use_s2_distill_head=True, s2_dim=48)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "dv_s1.safetensors"
            meta = p5b.train_dualview_s1_world_model(
                m, demo_ds, fork_ds, ckpt, epochs=1, device=torch.device("cpu"),
                lambda_distill=0.35, view_dropout_p=0.20, seed=707, tag="test_dv_wm",
            )
            self.assertTrue(ckpt.is_file())
            self.assertEqual(len(meta["checkpoint_sha256"]), 64)
            sd = safetensors_load(str(ckpt))
            # Verify training-only s2_align_head was cleanly stripped on save!
            self.assertFalse(any(k.startswith("s2_align_head.") for k in sd.keys()))
            self.assertEqual(len(sd), meta["saved_tensor_count"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
