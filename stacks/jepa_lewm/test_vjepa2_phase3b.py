#!/usr/bin/env python3
"""Unit tests for Phase 3B V-JEPA 2-AC real loader, DROID 7D mapping, 9-Bug adapter, and Equal-SNR Flow."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import vjepa2_ac_phase3b as p3b  # noqa: E402


class TestPhase3BVJEPA2(unittest.TestCase):
    def test_droid_pose7_and_diff_math(self) -> None:
        # 90 deg rotation around Z + translation
        q_xyzw = Rotation.from_euler("xyz", [0.1, -0.2, 0.3], degrees=False).as_quat()
        tcp_a = np.array([0.1, 0.2, 0.3, q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)
        q2_xyzw = Rotation.from_euler("xyz", [0.15, -0.15, 0.35], degrees=False).as_quat()
        tcp_b = np.array([0.15, 0.22, 0.28, q2_xyzw[3], q2_xyzw[0], q2_xyzw[1], q2_xyzw[2]], dtype=np.float32)

        pa = p3b.ms3_tcp_to_droid_pose7(tcp_a, gripper_cmd=-1.0, world2cam_4x4=None)
        pb = p3b.ms3_tcp_to_droid_pose7(tcp_b, gripper_cmd=1.0, world2cam_4x4=None)
        self.assertAlmostEqual(float(pa[6]), 1.0, places=5)  # closed -> 1.0
        self.assertAlmostEqual(float(pb[6]), 0.0, places=5)  # open -> 0.0
        diff = p3b.droid_pose_diff_7d(pa, pb)
        np.testing.assert_allclose(diff[:3], [0.05, 0.02, -0.02], atol=1e-5)
        self.assertAlmostEqual(float(diff[6]), -1.0, places=5)

        # Camera extrinsic frame preserves Euclidean norm of translation delta
        ext = np.eye(4, dtype=np.float32)
        ext[:3, :3] = Rotation.from_euler("z", np.pi / 2.0).as_matrix()
        ext[:3, 3] = [0.5, -0.3, 0.8]
        pa_c = p3b.ms3_tcp_to_droid_pose7(tcp_a, gripper_cmd=-1.0, world2cam_4x4=ext)
        pb_c = p3b.ms3_tcp_to_droid_pose7(tcp_b, gripper_cmd=-1.0, world2cam_4x4=ext)
        diff_c = p3b.droid_pose_diff_7d(pa_c, pb_c)
        self.assertAlmostEqual(float(np.linalg.norm(diff_c[:3])), float(np.linalg.norm(diff[:3])), places=5)

    def test_adapted_wm_shapes_and_stopgrad_fork_diff(self) -> None:
        wm = p3b.VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3)
        g_ctx = torch.randn(4, 3, 16, 1408)
        g_f1 = torch.randn(4, 16, 1408, requires_grad=True)
        g_f2 = torch.randn(4, 16, 1408, requires_grad=True)

        z_ctx = wm.encode_grid(g_ctx)
        z1 = wm.encode_grid(g_f1)
        z2 = wm.encode_grid(g_f2)
        self.assertEqual(tuple(z_ctx.shape), (4, 3, 192))
        self.assertEqual(tuple(z1.shape), (4, 192))

        a1 = torch.randn(4, 3, 8)
        a2 = torch.randn(4, 3, 8)
        p1 = wm.predict(z_ctx.detach(), wm.action_encoder(a1))[:, -1]
        p2 = wm.predict(z_ctx.detach(), wm.action_encoder(a2))[:, -1]
        loss_fd, _, _ = p3b.compute_fork_diff_loss(p1, p2, z1, z2, cos_weight=0.15)
        loss_fd.backward()
        # Bug #1 stop-grad invariant: ZERO gradient from fork_diff_loss into future targets g_f1/g_f2
        self.assertIsNone(g_f1.grad)
        self.assertIsNone(g_f2.grad)

    def test_equal_snr_flow_standardization(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            h5p = Path(td) / "mini_demos.h5"
            N_ep, L = 10, 12
            N = N_ep * L
            with h5py.File(h5p, "w") as f:
                f.create_dataset("actions", data=np.random.randn(N, 8).astype(np.float32) * 0.1)
                f.create_dataset("qpos", data=np.random.randn(N, 9).astype(np.float32) * 0.2)
                f.create_dataset("ep_starts", data=np.arange(0, N, L, dtype=np.int32))
                f.create_dataset("ep_lengths", data=np.full((N_ep,), L, dtype=np.int32))
            z_frames = np.random.randn(N, 1408).astype(np.float32) * 0.35 + 2.0
            z_goals = np.random.randn(N_ep, 1408).astype(np.float32) * 0.35 + 2.0
            data = p3b.build_equal_snr_flow_data_from_embeddings(z_frames, z_goals, h5p, chunk_size=6)
            tr_std = ((data["tr_zt"] - data["zt_mean"]) / data["zt_std"]).std(axis=0).mean()
            self.assertGreaterEqual(float(tr_std), 0.99)
            self.assertLessEqual(float(tr_std), 1.01)

    def test_resume_auto_checkpoint_roundtrip_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ckpt_test"
            wm = p3b.VJEPA2AdaptedWorldModel(in_dim=64, num_tokens=4, embed_dim=32, action_dim=8, history_size=3)
            opt = torch.optim.AdamW(wm.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
            scaler = p3b.ActionStandardScaler.fit(np.random.randn(32, 8).astype(np.float32))
            m1 = p3b.save_adapter_checkpoint(out_dir / "latest", wm, opt, sched, scaler, epoch=5, resumed_from_epoch=0, history=[{"epoch": 5, "total_loss": 1.0}])
            self.assertEqual(m1["backbone_mode"], p3b.BACKBONE_MODE_REAL_MIT)
            self.assertEqual(len(m1["model_sha256"]), 64)
            st = torch.load(str(out_dir / "latest" / "training_state.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(st["epoch"], 5)
            wm2 = p3b.VJEPA2AdaptedWorldModel(in_dim=64, num_tokens=4, embed_dim=32, action_dim=8, history_size=3)
            wm2.load_state_dict(st["model_state_dict"], strict=True)

    def test_real_loader_refuses_missing_checkpoint(self) -> None:
        with self.assertRaises(FileNotFoundError):
            p3b.load_real_vjepa2_ac(Path("/nonexistent/vjepa2-ac-vitg.pt"), device=torch.device("cpu"))

    def test_rem4_train_jepa_colab_backbone_mode_honesty(self) -> None:
        from train_jepa_colab import resolve_vjepa2_backbone_mode

        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "vjepa2"
            d.mkdir()
            # Dir exists without real loaded weights -> MUST remain compat label (REM-4)
            m_no, p_no = resolve_vjepa2_backbone_mode(d, vjepa2_ckpt_loaded=False)
            self.assertEqual(m_no, "vjepa2_ac_compat_vit_small_local")
            self.assertTrue(p_no)
            # Real loaded weights -> emits exact MIT pretrained mode
            m_yes, p_yes = resolve_vjepa2_backbone_mode(d, vjepa2_ckpt_loaded=True)
            self.assertEqual(m_yes, p3b.BACKBONE_MODE_REAL_MIT)
            self.assertTrue(p_yes)

    def test_rollout_cost_short_context_h_ctx_lt_history_size(self) -> None:
        """REM-P3-2: Verify rollout_cost exact action-window alignment when H_ctx < history_size (1 and 2)."""
        torch.manual_seed(7)
        wm = p3b.VJEPA2AdaptedWorldModel(in_dim=64, num_tokens=4, embed_dim=32, action_dim=8, history_size=3)
        wm.eval()
        for h_ctx in (1, 2, 3):
            horizon = 4
            N = 3
            z_ctx = torch.randn(N, h_ctx, 32)
            act_seq = torch.randn(N, (h_ctx - 1) + horizon, 8)
            z_goal = torch.randn(1, 32)
            costs = wm.rollout_cost(z_ctx, act_seq, z_goal, horizon=horizon)
            self.assertEqual(tuple(costs.shape), (N,))
            self.assertTrue(torch.isfinite(costs).all().item())

            # Manually verify step-by-step exact action window alignment
            with torch.no_grad():
                emb = z_ctx
                a_emb = wm.action_encoder(act_seq)
                for k in range(horizon):
                    ctx_e = emb[:, -3:]
                    t_win = ctx_e.shape[1]
                    a_end = (h_ctx - 1) + k + 1
                    a_start = a_end - t_win
                    self.assertGreaterEqual(a_start, 0)
                    self.assertEqual(a_end - a_start, t_win)
                    pred_next = wm.predict(ctx_e, a_emb[:, a_start:a_end])[:, -1:]
                    emb = torch.cat([emb, pred_next], dim=1)
                expected = (emb[:, -1].float() - z_goal.float()).pow(2).sum(dim=-1)
            torch.testing.assert_close(costs, expected, atol=1e-6, rtol=1e-6)

    def test_3b2c_aligned_metric_and_offline_recompute(self) -> None:
        """REM-P3-1: Verify Phase 3A/Exp B2 basis (c+0.5*t, <=2.5cm & <=6.0cm) & immutable offline recompute."""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "phase3b_vjepa2_report.json"
            dst = Path(td) / "b2_aligned_stats_p3a_basis.json"
            methods = [
                "hm_flow_n1__vjepa2_adapted_v3",
                "hm_rerank16__vjepa2_adapted_v3",
                "hm_cem__vjepa2_adapted_v3",
                "hm_flow_n1__vjepa2_raw",
                "hm_rerank16_droid__vjepa2_raw",
            ]
            # Exact boundary points: (0.025, 0.060) -> hit=True, comb=0.055; (0.0251, 0.030) -> hit=False;
            # (0.020, 0.061) -> hit=False; (0.010, 0.040) -> hit=True (strict35mm=False!), comb=0.030
            base_cases = [
                (8000, 0.025, 0.060),
                (8001, 0.0251, 0.030),
                (8002, 0.020, 0.061),
                (8003, 0.010, 0.040),
            ]
            b2_mock = {}
            for m_idx, mk in enumerate(methods):
                eps = []
                for s, ce, te in base_cases:
                    ce_m = ce + (0.04 if mk == "hm_cem__vjepa2_adapted_v3" else 0.002 * m_idx)
                    eps.append({
                        "seed": s,
                        "subgoal_hit": bool(ce_m < 0.025 and te < 0.035),
                        "final_cube_err_m": round(ce_m, 5),
                        "final_tcp_err_m": round(te, 5),
                        "combined_err_m": round(0.5 * (ce_m + te), 5),
                    })
                b2_mock[mk] = {
                    "method": mk,
                    "mode": "mock",
                    "subgoal_hit_count": sum(int(e["subgoal_hit"]) for e in eps),
                    "subgoal_hit_rate": sum(int(e["subgoal_hit"]) for e in eps) / len(eps),
                    "mean_combined_err_m": float(np.mean([e["combined_err_m"] for e in eps])),
                    "episodes": eps,
                }
            src_txt = json.dumps({"exp_3b2_b2_horizon_matched": b2_mock}, indent=2)
            src.write_text(src_txt, encoding="utf-8")
            out = p3b.recompute_b2_aligned_stats(src, dst, phase3a_cem_ref_err_m=0.12608)
            self.assertEqual(src.read_text(encoding="utf-8"), src_txt)
            self.assertTrue(dst.is_file())
            self.assertEqual(out["num_methods"], 5)
            self.assertEqual(out["num_pairs"], 6)
            m0 = out["b2_horizon_matched_aligned"]["hm_flow_n1__vjepa2_adapted_v3"]
            # For m_idx=0: seeds 8000 (0.025, 0.060) & 8003 (0.010, 0.040) hit; 8001 & 8002 miss -> 2/4 = 0.50
            self.assertEqual(m0["subgoal_hit_count"], 2)
            self.assertAlmostEqual(m0["subgoal_hit_rate"], 0.5, places=4)
            expected_mean_comb = np.mean([0.025 + 0.030, 0.0251 + 0.015, 0.020 + 0.0305, 0.010 + 0.020])
            self.assertAlmostEqual(m0["mean_combined_err_m"], expected_mean_comb, places=5)
            self.assertIn("phase3a_cem_comparison", out)
            self.assertIn("hm_flow_n1__vjepa2_adapted_v3__vs__hm_flow_n1__vjepa2_raw", out["b2_paired_stats_aligned"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
