#!/usr/bin/env python3
"""Comprehensive Mac CPU Unit Tests for Phase 15A Charter v2 (`0.00 CU`).

Verifies EVERY Charter v2 breakthrough & Phase 14A inherited invariant:
  1. Dual-view (`base_camera` + `hand_camera`) 4x4 spatial feature extraction (distinct channels,
     spatial dim > 384, genuine 3 mm localized patch sensitivity, `assert_non_privileged_obs`).
  2. DexPrism (`arXiv:2612.29869`): exact zero-init `f_res == 0.0`, stop-grad isolation of
     `h_obs.detach()` / `e_tau.detach()` / `r_flow.detach()`, nonzero residual learning under
     `< 8000` training, and 100% physical removal of privileged modules at deploy (`seed >= 8000`).
  3. CoWM (`arXiv:2612.28519`) + LeWM (`arXiv:2612.32755`): all 3 modes (`prediction`, `selection`,
     `refinement`), exact online endpoint-residual formula `0.5 * (v^T u)/(||u||^2 + 1e-8) * e_prev`,
     strict clip-before-score, and top-1 single candidate selection (NO naive elite averaging).
  4. `CartesianAdmittanceFilter15A`: strict contact-force spike reduction on `PureCPUMockDualViewPegEnv`,
     zero free-space interference (`||F|| <= 4.0 N`), non-privileged `local=True + R_tcp` Jacobian.
  5. Phase 14A `P2-1` exact `scipy.stats.wilcoxon(..., method="exact")` parity + zero-diff fallback.
  6. JEPA-CTS (`arXiv:2612.09657`): strict `< 8000` compile seed firewall, recorded-edges-only
     reachability, off-support -> `RE_HOME_TO_READY` trigger, and single-step grounding score.
  7. `ReHomeRecoveryBridge15A`: smooth interpolation to `READY_QPOS_PANDA` (`gripper=+1.0`),
     `AbsoluteChunkEnsembleBuffer` flush & `prev_rgb` reset, `max_retries=2`, zero 3D GT leakage.
  8. Full 7-axis x 12-seed (84 eps/arm) CPU mock rollout confirming EXACT `28/28/28` symmetric
     fault injection, `prev_grip_cmd < 0.0` no-false-slip gate, `s1_interruptions_during_normal == 0`,
     `Arm 2` faulted-28 recovery (`> Arm 1`), `faulted_subset_sr` (28) + `clean_subset_sr` (56) = 84.
  9. Dedicated local-timer `inject_timeout_2s_test`, `0o600` atomic secrets + post-stop 5s wait +
     `--dry-run`, AST audit (zero `mplib`/`toppra`/`nn.Tanh`/paid APIs, `local=True` Jacobian),
     and zero-overlap 4-panel `phase15a_make_preview.py` rendering (`ylim = 2.15 * max_lat`,
     inset `[0.56, 0.65, 0.40, 0.29]`, `< 1 MB`).
"""

from __future__ import annotations

import ast
import base64
import json
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13a_recoverable_fsm import DesktopFSMState  # noqa: E402
from phase13a_tier1_env import (  # noqa: E402
    OOD_AXES_7_13A,
    NoisyWristFTSensor,
    assert_non_privileged_obs,
    sample_axis_perturbation,
)
from phase13a_vlm_client import SubgoalCommand, VLMClientConfig, VLMPlannerClient  # noqa: E402
from phase14a_eval_pipeline import (  # noqa: E402
    VLMTelemetryTracker,
    run_timeout_2s_injection_test,
    sample_symmetric_physical_fault,
)
from phase14a_peg_expert import assert_peg_seed_isolation  # noqa: E402
from phase15a_colab_launch import (  # noqa: E402
    MAX_CU_BUDGET_15A,
    POST_STOP_SETTLE_S_15A,
    _zero_shred,
    build_remote_shm_write_0600_snippet,
    write_secret_file_0600,
)
from phase15a_colab_runner import DRIVE_RUN_BASE_15A, write_shm_secret_0600  # noqa: E402
from phase15a_eval_pipeline import (  # noqa: E402
    ARMS_15A,
    BLIND_SEEDS_15A,
    CTS_COMPILE_SEEDS_15A,
    compute_non_privileged_cts_latent_15a,
    run_single_episode_15a,
)
from phase15a_make_preview import (  # noqa: E402
    PANEL_C_INSET_BOUNDS_15A,
    PANEL_C_YLIM_SCALE_15A,
    render_preview_15a,
)
from phase15a_peg_policy import (  # noqa: E402
    DEFAULT_CHUNK_SIZE_15A,
    DEFAULT_LATENT_DIM_15A,
    DEFAULT_PRIV_STATE_DIM_15A,
    PEG_BLIND_SEEDS_15A,
    PEG_TRAIN_SEEDS_15A,
    PEG_VAL_SEEDS_15A,
    AdmittanceConfig15A,
    CartesianAdmittanceFilter15A,
    DualViewSpatialFeatureExtractor15A,
    LeWMOnlineResidualCalibrator15A,
    PureCPUMockDualViewPegEnv,
    PureNumPyDexPrismCoWMModel15A,
    TemporalChunkEnsemble15A,
    build_dexprism_cowm_policy_15a,
    clip_relative_chunk_to_action_bounds_15a,
    cowm_infer_action_chunk_15a,
    cowm_select_top1_candidate_np,
    exact_wilcoxon_15a,
    extract_dual_view_rgb_15a,
)
from phase15a_recovery_skills import (  # noqa: E402
    READY_QPOS_PANDA,
    JEPACTSCompiledMemory15A,
    ReHomeBridgeConfig15A,
    ReHomeBridgePhase,
    ReHomeRecoveryBridge15A,
    summarize_faulted_and_clean_subsets_15a,
)


class _MockDINOv2SpatialBackbone:
    """Fast deterministic pure-NumPy mock DINOv2-small producing `(B, 1 + 16*16, 384)` spatial patch tokens."""

    def __init__(self, token_dim: int = 384, grid_hw: Tuple[int, int] = (16, 16)) -> None:
        self.token_dim = int(token_dim)
        self.grid_hw = grid_hw
        self.has_cls_token = True
        rng = np.random.default_rng(1515)
        self._proj = rng.standard_normal((3, self.token_dim)).astype(np.float32) * 0.25

    def extract_tokens(self, rgb_batch: Any) -> np.ndarray:
        arr = np.asarray(rgb_batch, dtype=np.float32) / 255.0
        if arr.ndim == 4 and arr.shape[-1] == 3:
            arr = np.transpose(arr, (0, 3, 1, 2))  # (B, 3, H, W)
        pooled = DualViewSpatialFeatureExtractor15A._adaptive_avg_pool2d_np(arr, self.grid_hw)  # (B, 3, 16, 16)
        bsz = pooled.shape[0]
        patches_rgb = np.transpose(pooled.reshape(bsz, 3, -1), (0, 2, 1))  # (B, 256, 3)
        patch_toks = patches_rgb @ self._proj                              # (B, 256, 384)
        cls_tok = patch_toks.mean(axis=1, keepdims=True)                   # (B, 1, 384)
        return np.concatenate([cls_tok, patch_toks], axis=1).astype(np.float32)


class _MockReHomeTabletopEnv15A:
    """Deterministic Mac CPU mock where disturbed episodes ONLY succeed after RETRACT + RE_HOME_TO_READY!"""

    def __init__(self) -> None:
        self.act_low = np.array([-2.89, -1.76, -2.89, -3.07, -2.89, -0.01, -2.89, -1.0], dtype=np.float32)
        self.act_high = np.array([2.89, 1.76, 2.89, -0.06, 2.89, 3.75, 2.89, 1.0], dtype=np.float32)
        self.q = np.zeros(9, dtype=np.float32)
        self.step_count = 0
        self.disturbed = False
        self.rehomed_after_disturb = False
        self.steps_after_rehome = 0
        self.slip_events_received: List[Tuple[float, float]] = []

    def reset(self, seed: int) -> Dict[str, Any]:
        self.q = np.zeros(9, dtype=np.float32)
        self.q[:7] = READY_QPOS_PANDA.copy()
        self.q[7:9] = 0.04
        self.step_count = 0
        self.disturbed = False
        self.rehomed_after_disturb = False
        self.steps_after_rehome = 0
        self.slip_events_received = []
        return self._obs(is_grasped=False, is_success=False)

    def apply_mock_physical_slip(self, dx: float, dy: float) -> None:
        self.slip_events_received.append((float(dx), float(dy)))
        self.disturbed = True

    def _obs(self, *, is_grasped: bool, is_success: bool) -> Dict[str, Any]:
        val = int(np.clip(120 + 25.0 * float(self.q[1]), 20, 235))
        base_rgb = np.full((24, 24, 3), val, dtype=np.uint8)
        hand_rgb = np.full((24, 24, 3), max(10, 255 - val), dtype=np.uint8)
        tcp = np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return {
            "base_rgb": base_rgb,
            "hand_rgb": hand_rgb,
            "proprio_16d": np.concatenate([self.q, tcp], axis=0).astype(np.float32),
            "is_grasped": bool(is_grasped),
            "is_success": bool(is_success),
        }

    def step_action(self, act: np.ndarray, repeat: int = 2) -> Dict[str, Any]:
        self.step_count += 1
        a = np.asarray(act, dtype=np.float32).reshape(8)
        self.q[:7] = np.clip(a[:7], self.act_low[:7], self.act_high[:7])
        # Disturbed episode recovers ONLY if robot smoothly returns near READY_QPOS_PANDA with open gripper!
        if self.disturbed and (not self.rehomed_after_disturb):
            err_home = float(np.max(np.abs(self.q[:7] - READY_QPOS_PANDA)))
            if err_home <= 0.12 and a[7] > 0.5:
                self.rehomed_after_disturb = True
                self.steps_after_rehome = 0
        elif self.rehomed_after_disturb:
            self.steps_after_rehome += 1

        if not self.disturbed:
            grasped = 5 <= self.step_count <= 16
            success = self.step_count >= 18
        else:
            grasped = self.rehomed_after_disturb and (self.steps_after_rehome >= 3)
            success = self.rehomed_after_disturb and (self.steps_after_rehome >= 8)
        return self._obs(is_grasped=grasped, is_success=success)


class TestPhase15A(unittest.TestCase):
    def test_01_dual_view_4x4_spatial_extraction_and_sensitivity(self) -> None:
        env = PureCPUMockDualViewPegEnv()
        obs, _ = env.reset(seed=4000)
        b_rgb, w_rgb, has_dw, b_key, w_key = extract_dual_view_rgb_15a(obs)
        self.assertTrue(has_dw, "PureCPUMockDualViewPegEnv must expose distinct hand_camera!")
        self.assertEqual(b_key, "base_camera")
        self.assertEqual(w_key, "hand_camera")
        self.assertFalse(np.array_equal(b_rgb, w_rgb))

        bb = _MockDINOv2SpatialBackbone(token_dim=384)
        ext = DualViewSpatialFeatureExtractor15A(bb, grid_hw=(4, 4), spatial_proj_dim=32, seed=15001)
        self.assertGreater(ext.out_dim, 384)
        self.assertEqual(ext.out_dim, 2 * (384 + 16 * 32))

        feat_1 = ext.extract_pair(b_rgb, w_rgb, device=None)
        self.assertEqual(feat_1.shape, (ext.out_dim,))
        self.assertTrue(np.all(np.isfinite(feat_1)))

        # Shift a localized patch in wrist camera (simulating 3 mm offset!) with SAME global mean -> spatial pool MUST detect!
        w_shifted = w_rgb.copy()
        w_shifted[:] = 45
        w_shifted[4:8, 4:8] = [30, 220, 240]
        w_shifted_b = w_rgb.copy()
        w_shifted_b[:] = 45
        w_shifted_b[20:24, 20:24] = [30, 220, 240]
        f_a = ext.extract_pair(b_rgb, w_shifted, device=None)
        f_b = ext.extract_pair(b_rgb, w_shifted_b, device=None)
        # Global CLS is identical (same spatial mean), so ONLY the 4x4 spatial grid distinguishes them!
        cls_diff = float(np.linalg.norm(f_a[ext.per_view_dim : ext.per_view_dim + 384] - f_b[ext.per_view_dim : ext.per_view_dim + 384]))
        spatial_diff = float(np.linalg.norm(f_a[ext.per_view_dim + 384 :] - f_b[ext.per_view_dim + 384 :]))
        self.assertLess(cls_diff, 1e-5, "CLS mean token is blind to pure spatial shift")
        self.assertGreater(spatial_diff, 0.1, "4x4 spatial pooled features MUST resolve localized spatial shifts!")

        # Check batch parity & normalized latent projection
        batch_feats = ext.extract_batch([b_rgb, b_rgb], [w_shifted, w_shifted_b], device=None, batch_size=2)
        self.assertTrue(np.allclose(batch_feats[0], f_a, atol=1e-5))
        self.assertTrue(np.allclose(batch_feats[1], f_b, atol=1e-5))
        z_lat = ext.project_to_normalized_latent(batch_feats)
        self.assertEqual(z_lat.shape, (2, DEFAULT_LATENT_DIM_15A))
        self.assertTrue(np.allclose(np.linalg.norm(z_lat, axis=-1), 1.0, atol=1e-5))

        # Non-privileged check
        assert_non_privileged_obs(
            {
                "base_rgb": b_rgb,
                "wrist_rgb": w_rgb,
                "proprio": np.zeros(18, dtype=np.float32),
                "wrench_7d_noisy": np.zeros(7, dtype=np.float32),
                "instruction": "Insert peg.",
                "nominal_camera_meta": {"fovy_deg": 60.0},
            }
        )

    def test_02_dexprism_zero_init_stopgrad_and_deploy_stripping(self) -> None:
        # 1) Verify PyTorch implementation source invariants (zero-init, stop-grad, deploy stripping)
        peg_src = (THIS_DIR / "phase15a_peg_policy.py").read_text(encoding="utf-8")
        for req_tok in (
            "nn.init.zeros_(self.res_out.weight)",
            "nn.init.zeros_(self.res_out.bias)",
            "r_flow = (v_priv - v_base).detach()",
            "self.forward_residual_adapter(h_obs.detach(), x_tau, e_tau.detach())",
            "self.future_align_head = None",
            "self.priv_encoder = None",
            "self.deploy_stripped = True",
            "pol.strip_privileged_modules_for_deploy()",
        ):
            self.assertIn(req_tok, peg_src, f"Missing DexPrism invariant {req_tok!r} in phase15a_peg_policy.py")

        # 2) Pure-NumPy behavioral verification (runs natively on Mac without torch!)
        rng = np.random.default_rng(1502)
        m = PureNumPyDexPrismCoWMModel15A(in_dim=48, chunk_size=DEFAULT_CHUNK_SIZE_15A, act_dim=8, latent_dim=24, hidden_dim=32, time_dim=16)
        x_obs = rng.standard_normal((4, 48)).astype(np.float32)
        h_obs = m.encode_obs(x_obs)
        x_tau = rng.standard_normal((4, DEFAULT_CHUNK_SIZE_15A * 8)).astype(np.float32)
        e_tau = rng.standard_normal((4, 16)).astype(np.float32)

        # Exact zero-init: f_res == 0.0 identically at initialization!
        r0 = m.forward_residual_adapter(h_obs, x_tau, e_tau)
        self.assertTrue(np.allclose(r0, 0.0, atol=1e-12), "f_res MUST start at exact 0.0!")

        # Stop-grad residual update: ONLY res_W / res_b change; W_obs, W_flow, priv_encoder stay bit-identical!
        w_obs_before = m.W_obs.copy()
        w_flow_before = m.W_flow.copy()
        priv_before = m.priv_encoder.copy()
        a_gt = rng.standard_normal((4, DEFAULT_CHUNK_SIZE_15A, 8)).astype(np.float32) * 0.2
        z_fut = rng.standard_normal((4, 24)).astype(np.float32)
        priv_s = rng.standard_normal((4, DEFAULT_PRIV_STATE_DIM_15A)).astype(np.float32)
        for st in range(3):
            out_l = m.train_dexprism_residual_step_stopgrad(x_obs, a_gt, z_fut, priv_s, lr=0.05, seed=st)
            self.assertGreater(out_l["loss_res"], 0.0)
        self.assertTrue(np.array_equal(m.W_obs, w_obs_before), "Stop-grad violated on obs_encoder!")
        self.assertTrue(np.array_equal(m.W_flow, w_flow_before), "Stop-grad violated on flow_backbone!")
        self.assertTrue(np.array_equal(m.priv_encoder, priv_before), "Stop-grad violated on priv_encoder!")
        r_after = m.forward_residual_adapter(h_obs, x_tau, e_tau)
        self.assertGreater(float(np.max(np.abs(r_after))), 1e-5, "Residual adapter must learn nonzero correction!")

        # HARD DEPLOYMENT INVARIANT: strip_privileged_modules_for_deploy() physically removes privileged modules!
        m.strip_privileged_modules_for_deploy()
        self.assertTrue(m.deploy_stripped)
        self.assertIsNone(m.future_align_head)
        self.assertIsNone(m.priv_encoder)
        with self.assertRaises(RuntimeError):
            m.train_dexprism_residual_step_stopgrad(x_obs, a_gt, z_fut, priv_s)
        tau_d = np.full((4, 1), 0.5, dtype=np.float32)
        v_only = m.forward_velocity_deploy(h_obs, x_tau, tau_d, use_dexprism_res=False)
        v_dep = m.forward_velocity_deploy(h_obs, x_tau, tau_d, use_dexprism_res=True)
        self.assertFalse(np.allclose(v_only, v_dep), "Deployed DexPrism velocity must include f_res!")

        # 3) If PyTorch is installed (e.g. Colab/Linux), also run live PyTorch autograd stop-grad verification!
        try:
            import torch  # type: ignore
        except ImportError:
            torch = None
        if torch is not None:
            torch.manual_seed(1502)
            pol = build_dexprism_cowm_policy_15a(
                in_dim=48, chunk_size=DEFAULT_CHUNK_SIZE_15A, act_dim=8, latent_dim=24,
                priv_state_dim=DEFAULT_PRIV_STATE_DIM_15A, hidden_dim=48, time_dim=16,
            )
            xt = torch.randn(4, 48)
            ht = pol.encode_obs(xt)
            xtt = torch.randn(4, DEFAULT_CHUNK_SIZE_15A * 8)
            ett = torch.randn(4, 16)
            self.assertTrue(torch.allclose(pol.forward_residual_adapter(ht, xtt, ett), torch.zeros_like(xtt), atol=1e-12))
            pol.strip_privileged_modules_for_deploy()
            self.assertIsNone(pol.future_align_head)
            self.assertIsNone(pol.priv_encoder)

    def test_03_cowm_modes_lewm_online_cal_and_clip_before_score(self) -> None:
        # 1) Exact LeWM online endpoint-residual calibration formula check (`alpha = 0.5`)
        cal = LeWMOnlineResidualCalibrator15A(alpha=0.5, max_ratio=5.0)
        z_start = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        z_hat_prev = np.array([2.0, 0.0, 0.0], dtype=np.float64)  # u = [1, 0, 0]
        z_real_prev = np.array([2.0, 0.4, 0.0], dtype=np.float64) # e_prev = [0, 0.4, 0]
        cal.record_prediction(z_start, z_hat_prev)
        err = cal.observe_realized_latent(z_real_prev)
        self.assertIsNotNone(err)
        self.assertTrue(np.allclose(err, [0.0, 0.4, 0.0]))

        # Same direction candidate: v = [1, 0, 0] => ratio = 1.0 => correction = 0.5 * e_prev = [0, 0.2, 0]
        corr_aligned = cal.compute_correction(np.array([1.0, 0.0, 0.0]))
        expected_aligned = 0.5 * (1.0 / (1.0 + 1e-8)) * np.array([0.0, 0.4, 0.0])
        self.assertTrue(np.allclose(corr_aligned, expected_aligned, atol=1e-7))

        # Orthogonal candidate: v = [0, 1, 0] => v^T u = 0 => correction == [0, 0, 0]
        corr_orth = cal.compute_correction(np.array([0.0, 1.0, 0.0]))
        self.assertTrue(np.allclose(corr_orth, np.zeros(3), atol=1e-9))

        # 1b) [P1-1] Horizon-aligned FIFO queue regression (`replan_every=4`, `chunk_size=8`):
        #     A zero-error predictor MUST stay pending at step_i=4 (NEVER compare z_4 vs z_hat_8!)
        #     and yield EXACT zero residual `e_prev == 0.0` at step_i=8 and step_i=12!
        cal_h = LeWMOnlineResidualCalibrator15A(alpha=0.5)
        z_seq = {t: np.array([float(t) * 0.1, float(t) * 0.05, 1.0], dtype=np.float64) for t in range(20)}
        # Step 0: predict z_{0+8} = z_8 exactly
        self.assertIsNone(cal_h.observe_realized_latent(z_seq[0], step_idx=0))
        cal_h.record_prediction(z_seq[0], z_seq[8], target_step=8)
        # Step 4: target_step=8 is NOT due yet -> must return None & keep has_calibration=False!
        self.assertIsNone(cal_h.observe_realized_latent(z_seq[4], step_idx=4))
        self.assertFalse(cal_h.has_calibration, "Must NOT compare z_4 against z_hat_8!")
        cal_h.record_prediction(z_seq[4], z_seq[12], target_step=12)
        # Step 8: pops target_step=8 -> exact match against z_8 -> e_prev == 0.0!
        e8 = cal_h.observe_realized_latent(z_seq[8], step_idx=8)
        self.assertIsNotNone(e8)
        self.assertTrue(np.allclose(e8, 0.0, atol=1e-12), f"Expected exact zero residual at step 8, got {e8}")
        self.assertTrue(cal_h.has_calibration)
        # Step 12: pops target_step=12 -> exact match against z_12 -> e_prev == 0.0!
        e12 = cal_h.observe_realized_latent(z_seq[12], step_idx=12)
        self.assertIsNotNone(e12)
        self.assertTrue(np.allclose(e12, 0.0, atol=1e-12), f"Expected exact zero residual at step 12, got {e12}")

        # 2) Clip-Before-Score check
        act_low = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        act_high = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        qpos_7 = np.array([0.9, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        wild_rel = np.full((DEFAULT_CHUNK_SIZE_15A, 8), 5.0, dtype=np.float32)
        clipped = clip_relative_chunk_to_action_bounds_15a(wild_rel, qpos_7=qpos_7, act_low=act_low, act_high=act_high)
        abs_arm = qpos_7[None, :] + clipped[:, :7]
        self.assertTrue(np.all(abs_arm <= act_high[None, :7] + 1e-6))
        self.assertTrue(np.all(abs_arm >= act_low[None, :7] - 1e-6))
        self.assertTrue(np.all(clipped[:, 7] <= 1.0 + 1e-6))

        # 3) Top-1 single candidate selection (NO naive elite averaging across multimodal modes!)
        cand_left = np.full((DEFAULT_CHUNK_SIZE_15A, 8), -0.5, dtype=np.float32)
        cand_right = np.full((DEFAULT_CHUNK_SIZE_15A, 8), +0.5, dtype=np.float32)
        z_p = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        z_t = np.array([0.0, 1.0], dtype=np.float32)
        idx_top, chosen_top, _, _, _ = cowm_select_top1_candidate_np([cand_left, cand_right], z_p, z_t, np.zeros(2))
        self.assertEqual(idx_top, 1)
        self.assertTrue(np.array_equal(chosen_top, cand_right), "Must select exact single top-1 candidate, NOT average!")

        # 4) All 3 CoWM modes (`prediction`, `selection`, `refinement`) + TemporalChunkEnsemble15A
        m = PureNumPyDexPrismCoWMModel15A(in_dim=32, chunk_size=DEFAULT_CHUNK_SIZE_15A, act_dim=8, latent_dim=16, hidden_dim=48, time_dim=16)
        m.strip_privileged_modules_for_deploy()
        x1 = np.random.default_rng(1503).standard_normal(32).astype(np.float32)
        z_cur = np.ones(16, dtype=np.float32) / 4.0
        d_scale = np.full(7, 0.2, dtype=np.float32)
        cal2 = LeWMOnlineResidualCalibrator15A(alpha=0.5)

        c_pred, m_pred = m.infer_cowm(
            x1, z_cur_vis=z_cur, qpos_7=qpos_7, delta_scale_7=d_scale,
            act_low=act_low, act_high=act_high, mode="prediction", calibrator=cal2, seed=42,
        )
        self.assertEqual(c_pred.shape, (DEFAULT_CHUNK_SIZE_15A, 8))
        self.assertEqual(m_pred["k"], 1)

        cal2.observe_realized_latent(z_cur + 0.05)
        c_sel, m_sel = m.infer_cowm(
            x1, z_cur_vis=z_cur, qpos_7=qpos_7, delta_scale_7=d_scale,
            act_low=act_low, act_high=act_high, mode="selection", num_candidates=8, calibrator=cal2, seed=42,
        )
        self.assertEqual(c_sel.shape, (DEFAULT_CHUNK_SIZE_15A, 8))
        self.assertEqual(m_sel["k"], 8)
        self.assertTrue(m_sel["calibrated"])
        self.assertGreaterEqual(cal2.applied_steps, 1)

        c_ref, m_ref = m.infer_cowm(
            x1, z_cur_vis=z_cur, qpos_7=qpos_7, delta_scale_7=d_scale,
            act_low=act_low, act_high=act_high, mode="refinement", num_candidates=4,
            calibrator=cal2, refinement_steps=2, seed=42,
        )
        self.assertEqual(c_ref.shape, (DEFAULT_CHUNK_SIZE_15A, 8))
        self.assertTrue(np.all(np.isfinite(c_ref)))
        self.assertEqual(m_ref["mode"], "refinement")

        # Verify TemporalChunkEnsemble15A blending & reset
        ens = TemporalChunkEnsemble15A(chunk_size=8, act_low=act_low, act_high=act_high, k_ema=0.25)
        ens.push_relative_chunk(0, qpos_7, c_sel)
        a0 = ens.get_action(0)
        self.assertEqual(a0.shape, (8,))
        ens.push_relative_chunk(4, qpos_7, c_ref)
        a4 = ens.get_action(4)
        self.assertEqual(a4.shape, (8,))
        self.assertTrue(np.all(a4 >= act_low - 1e-6) and np.all(a4 <= act_high + 1e-6))

    def test_04_cartesian_admittance_reduces_contact_force_spikes_and_exact_wilcoxon(self) -> None:
        # 1) Verify zero interference in free space (`||F|| <= 4.0 N`)
        adm = CartesianAdmittanceFilter15A(AdmittanceConfig15A(force_contact_thresh_n=4.0))
        env = PureCPUMockDualViewPegEnv()
        env.reset(seed=4000)
        snap = env.get_snapshot()
        raw_act = np.concatenate([snap.qpos_7.astype(np.float32) + 0.02, np.array([-1.0], dtype=np.float32)])
        out_free, meta_free = adm.filter_action(
            raw_act,
            qpos_7=snap.qpos_7,
            jacobian_world_6x7=snap.jacobian_6x7,
            noisy_w6=np.array([1.0, -0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float32),
            act_low=env.act_low,
            act_high=env.act_high,
            step_idx=0,
        )
        self.assertEqual(meta_free["adm_active"], 0.0)
        self.assertTrue(np.allclose(out_free, raw_act, atol=1e-6))

        # 2) Drive peg directly into box wall off-center with and without CartesianAdmittanceFilter15A!
        def _run_wall_push(use_adm: bool) -> float:
            e = PureCPUMockDualViewPegEnv()
            e.reset(seed=4001)
            # Position peg grasped right in front of wall, off-center laterally by 2.2 cm!
            e.is_grasped = True
            e.peg_pos = np.array([e.hole_pos[0] - 2.0 * e.peg_half_sizes[0] - 0.002, e.hole_pos[1] + 0.022, e.hole_pos[2]], dtype=np.float64)
            e.tcp_pos = e.peg_pos.copy()
            e._grasp_offset = np.zeros(3, dtype=np.float64)
            ft = NoisyWristFTSensor(seed=4001)
            ft.reset(seed=4001)
            filt = CartesianAdmittanceFilter15A()
            peak_f = 0.0
            for t in range(18):
                sn = e.get_snapshot()
                # Open-loop policy blindly tries to push +X into the wall
                dq_push = np.linalg.lstsq(sn.jacobian_6x7[:3, :], np.array([0.008, 0.0, 0.0]), rcond=None)[0]
                act = np.concatenate([sn.qpos_7 + dq_push, np.array([-1.0])]).astype(np.float32)
                noisy_w6 = ft.measure(sn.wrench_6d)
                if use_adm:
                    act, _ = filt.filter_action(
                        act,
                        qpos_7=sn.qpos_7,
                        jacobian_world_6x7=sn.jacobian_6x7,
                        noisy_w6=noisy_w6,
                        act_low=e.act_low,
                        act_high=e.act_high,
                        step_idx=t,
                    )
                e.step(act)
                peak_f = max(peak_f, float(np.linalg.norm(e.wrench_6d[:3])))
            return peak_f

        peak_raw = _run_wall_push(use_adm=False)
        peak_adm = _run_wall_push(use_adm=True)
        self.assertGreater(peak_raw, 30.0, "Un-damped wall push must generate high contact force spike!")
        self.assertLess(peak_adm, peak_raw * 0.70, f"Admittance must strictly reduce peak force: adm={peak_adm:.2f} vs raw={peak_raw:.2f}")

        # 3) Phase 14A P2-1 Fix: scipy.stats.wilcoxon(..., method='exact') parity
        a_f = [10.2, 11.5, 9.8, 12.1, 8.7, 10.9, 11.0, 9.4]
        b_f = [35.4, 41.2, 29.8, 38.6, 33.1, 44.0, 36.2, 31.7]
        w_res = exact_wilcoxon_15a(a_f, b_f)
        ref_p = float(stats.wilcoxon(a_f, b_f, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
        self.assertEqual(w_res["method"], "exact")
        self.assertAlmostEqual(w_res["p_value"], round(ref_p, 6), places=6)
        self.assertLess(w_res["mean_diff_n"], -20.0)

        w_zero = exact_wilcoxon_15a([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
        self.assertEqual(w_zero["n_nonzero"], 0)
        self.assertEqual(w_zero["p_value"], 1.0)

    def test_05_jepa_cts_compiled_memory_and_rehome_bridge(self) -> None:
        # 1) JEPA-CTS strict < 8000 compile seed firewall
        cts = JEPACTSCompiledMemory15A(support_radius_r=0.30)
        tr_ok = np.stack([np.array([0.0, 0.0, float(k) * 0.1], dtype=np.float32) for k in range(6)], axis=0)
        with self.assertRaises(AssertionError):
            cts.compile_from_trajectories([tr_ok], train_seeds=[8000])

        info = cts.compile_from_trajectories([tr_ok], train_seeds=[7991], success_flags=[True])
        self.assertTrue(info["compiled"])
        self.assertLess(info["train_seed_max"], 8000)
        self.assertGreaterEqual(info["n_directed_edges"], 2)

        # In-support reachable state
        r_in = cts.check_reachability(np.array([0.0, 0.0, 0.1], dtype=np.float32))
        self.assertTrue(r_in.in_support)
        self.assertTrue(r_in.goal_reachable)
        self.assertEqual(r_in.recommended_action_mode, "s1_policy")

        # Off-support retracted OOD state -> MUST trigger RE_HOME_TO_READY!
        r_out = cts.check_reachability(np.array([2.5, -1.8, 0.0], dtype=np.float32))
        self.assertFalse(r_out.in_support)
        self.assertFalse(r_out.goal_reachable)
        self.assertEqual(r_out.recommended_action_mode, "RE_HOME_TO_READY")
        self.assertEqual(cts.off_support_triggers, 1)

        # Single-step grounding scores forward recorded transition higher than off-manifold jump
        sc_good = cts.score_single_step_grounding(np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, 0.2]))
        sc_bad = cts.score_single_step_grounding(np.array([0.0, 0.0, 0.1]), np.array([3.0, 3.0, 3.0]))
        self.assertGreater(sc_good, sc_bad)

        # 2) ReHomeRecoveryBridge15A full transition cycle & max_retries=2
        bridge = ReHomeRecoveryBridge15A(ReHomeBridgeConfig15A(re_home_steps=10, settle_steps=1, max_retries=2))
        cmd_ok = SubgoalCommand("stack", (0.5, 0.5), (0.5, 0.5), 35.0, 6.0, status="ok")
        retracted_q = READY_QPOS_PANDA + np.array([0.4, -0.5, 0.3, -0.4, 0.2, -0.3, 0.2], dtype=np.float32)

        started = bridge.maybe_start_rehome(
            fsm_state=DesktopFSMState.RETRY,
            fsm_retry_count=1,
            active_cmd=cmd_ok,
            cur_q7=retracted_q,
            cts_memory=cts,
            z_cur_latent=np.array([2.5, -1.8, 0.0], dtype=np.float32),
        )
        self.assertTrue(started)
        self.assertEqual(bridge.phase, ReHomeBridgePhase.RE_HOMING)
        self.assertEqual(bridge.stats.cts_off_support_triggers, 1)

        cur_q = retracted_q.copy()
        handed_off = False
        for _ in range(15):
            out = bridge.step(cur_q7=cur_q)
            self.assertTrue(out.active)
            self.assertIsNotNone(out.action_8)
            self.assertAlmostEqual(float(out.action_8[7]), 1.0, places=5, msg="Gripper must be OPEN during re-home!")
            self.assertTrue(out.flush_s1_buffer)
            cur_q = out.action_8[:7].copy()
            if out.handoff_to_s1:
                self.assertTrue(out.reset_prev_rgb)
                handed_off = True
                break
        self.assertTrue(handed_off)
        self.assertEqual(bridge.phase, ReHomeBridgePhase.IDLE)
        self.assertLess(float(np.max(np.abs(cur_q - READY_QPOS_PANDA))), 0.08)
        self.assertEqual(bridge.summary()["rehome_completed"], 1)

        # Respects max_retries = 2 (retry 2 allowed, retry 3 refused)
        self.assertTrue(
            bridge.maybe_start_rehome(
                fsm_state=DesktopFSMState.RETRY, fsm_retry_count=2, active_cmd=cmd_ok, cur_q7=retracted_q
            )
        )
        for _ in range(15):
            if not bridge.is_active:
                break
            out = bridge.step(cur_q7=cur_q)
            cur_q = out.action_8[:7].copy()
        self.assertFalse(
            bridge.maybe_start_rehome(
                fsm_state=DesktopFSMState.RETRY, fsm_retry_count=3, active_cmd=cmd_ok, cur_q7=retracted_q
            )
        )

    def test_06_symmetric_28_28_28_faults_and_arm2_rehome_recovery_84eps(self) -> None:
        env = _MockReHomeTabletopEnv15A()
        telemetry = VLMTelemetryTracker()
        vlm = VLMPlannerClient(
            VLMClientConfig(),
            mock_generate_fn=lambda rgb, p: (
                '{"skill_id":"stack","target_uv":[0.5,0.5],"goal_uv":[0.5,0.5],"max_force_n":35,"timeout_s":6,"rationale":"ok"}'
            ),
        )

        # Compile JEPA-CTS from < 8000 nominal trajectories on the mock env
        cts = JEPACTSCompiledMemory15A(support_radius_r=0.45)
        nom_traj = []
        st0 = env.reset(seed=7995)
        for k in range(10):
            nom_traj.append(compute_non_privileged_cts_latent_15a(st0["proprio_16d"], st0["base_rgb"], st0["hand_rgb"]))
            act = np.concatenate([READY_QPOS_PANDA + 0.01 * k, np.array([-1.0], dtype=np.float32)])
            st0 = env.step_action(act)
        cts.compile_from_trajectories([np.stack(nom_traj, axis=0)], train_seeds=[7995], success_flags=[True])

        all_outcomes: Dict[str, List[int]] = {a: [] for a in ARMS_15A}
        all_faults: Dict[str, List[bool]] = {a: [] for a in ARMS_15A}
        arm2_rh: List[int] = []
        fault_eps_by_arm: Dict[str, int] = {a: 0 for a in ARMS_15A}
        overforce_by_arm: Dict[str, int] = {a: 0 for a in ARMS_15A}
        normal_interrupts = 0
        cowm_rec_sel = 0
        lewm_cal_steps_faulted = 0
        lewm_cal_steps_clean = 0

        def _mock_s1_step_with_cowm_lewm(
            step_i: int,
            b: np.ndarray,
            w: np.ndarray,
            prop: np.ndarray,
            pb: Optional[np.ndarray],
            ph: Optional[np.ndarray],
            fr: bool,
            use_cowm_sel: bool,
            lewm_cal_ep: Optional[LeWMOnlineResidualCalibrator15A] = None,
        ) -> np.ndarray:
            base_act = np.concatenate(
                [
                    READY_QPOS_PANDA + np.array([0.05, 0.15, 0.0, 0.10, 0.0, 0.0, 0.0], dtype=np.float32),
                    np.array([1.0 if step_i >= 16 else -1.0], dtype=np.float32),
                ]
            )
            if use_cowm_sel and lewm_cal_ep is not None:
                cur_z = compute_non_privileged_cts_latent_15a(prop, b, w)
                # Build 4 candidate 1-step predictions (matched 1-step horizon)
                cand_a = base_act.copy()
                cand_b = base_act.copy()
                cand_b[1] -= 0.03
                cand_c = base_act.copy()
                cand_c[0] += 0.02
                cand_d = base_act.copy()
                cand_d[3] -= 0.02
                cands = [cand_a, cand_b, cand_c, cand_d]
                z_nexts = []
                for ca in cands:
                    zn = cur_z.copy()
                    zn[:7] = ca[:7]
                    z_nexts.append(zn)
                z_batch = np.stack(z_nexts, axis=0)
                if lewm_cal_ep.has_calibration:
                    z_cal = lewm_cal_ep.calibrate_candidates(cur_z, z_batch)
                else:
                    z_cal = z_batch
                scores = [cts.score_single_step_grounding(cur_z, z_cal[ci]) for ci in range(len(cands))]
                return cands[int(np.argmax(scores))]
            return base_act

        try:
            seeds_12 = BLIND_SEEDS_15A[:12]  # 8000..8011 -> 4 faulted / 8 clean per axis -> 28 / 56 across 7 axes!
            for axis in OOD_AXES_7_13A:
                for s in seeds_12:
                    spec = sample_axis_perturbation(axis, s)
                    fspec = sample_symmetric_physical_fault(s)
                    for arm in ARMS_15A:
                        res = run_single_episode_15a(
                            env=env,
                            arm_name=arm,
                            axis=axis,
                            seed=s,
                            spec=spec,
                            fault_spec=fspec,
                            instr="Stack the red cube onto the green cube.",
                            s1_policy_step_fn=_mock_s1_step_with_cowm_lewm,
                            reset_s1_buffer_fn=lambda: None,
                            extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                            vlm=(vlm if arm != "arm0_flat" else None),
                            telemetry=telemetry,
                            cts_memory=cts,
                            max_steps=45,
                            ready_qpos_7=READY_QPOS_PANDA,
                            rehome_cfg=ReHomeBridgeConfig15A(re_home_steps=6, settle_steps=1, max_retries=2),
                        )
                        all_outcomes[arm].append(res.success)
                        all_faults[arm].append(res.fault_injected_episode)
                        if res.fault_injected_episode:
                            fault_eps_by_arm[arm] += 1
                        overforce_by_arm[arm] += res.injected_overforce_events
                        normal_interrupts += res.s1_interruptions_during_normal
                        if arm == "arm2_vlm_cali_cts_rehome_fsm":
                            arm2_rh.append(res.rehome_invocations)
                            cowm_rec_sel += res.cowm_recovery_selections
                            if res.fault_injected_episode:
                                lewm_cal_steps_faulted += res.lewm_online_cal_applied_steps
                            else:
                                lewm_cal_steps_clean += res.lewm_online_cal_applied_steps
        finally:
            vlm.close()

        # EXACT 28/28/28 symmetric fault injection across all 3 arms!
        self.assertEqual(
            fault_eps_by_arm,
            {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, "arm2_vlm_cali_cts_rehome_fsm": 28},
        )
        self.assertEqual(
            overforce_by_arm,
            {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, "arm2_vlm_cali_cts_rehome_fsm": 28},
        )
        self.assertEqual(normal_interrupts, 0)
        # [P1-2] ZERO no-op LeWM calibration calls on healthy clean episodes; exact 28 on recovery CoWM-Selection!
        self.assertEqual(lewm_cal_steps_clean, 0, "Healthy NORMAL steps must NOT run discarded LeWM no-op!")
        self.assertEqual(cowm_rec_sel, 28)
        self.assertEqual(lewm_cal_steps_faulted, 28)

        # Verify LeWM online calibration genuinely alters candidate selection under directional bias!
        cts_dir = JEPACTSCompiledMemory15A(support_radius_r=0.30)
        cts_dir.compile_from_trajectories(
            [np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float32)],
            train_seeds=[7992],
            success_flags=[True],
        )
        cal_bias = LeWMOnlineResidualCalibrator15A(alpha=0.5, max_ratio=2.0)
        # Previous step predicted [1.0, 0.0] from [0.0, 0.0] (u=[1,0]), realized [0.0, 0.0] => e_prev=[-1, 0]!
        cal_bias.record_prediction(np.array([0.0, 0.0]), np.array([1.0, 0.0]), target_step=1)
        cal_bias.observe_realized_latent(np.array([0.0, 0.0]), step_idx=1)
        z_cur_d = np.array([0.0, 0.0], dtype=np.float32)
        # Candidate 0 predicts [1.0, 0.0] (uncalibrated hits node 1, but calibrated shifts back to [0.5, 0.0])
        # Candidate 1 predicts [1.9, 0.0] (uncalibrated far from [1,0], but calibrated shifts to [0.95, 0.0] right onto node 1!)
        cands_z = np.array([[1.0, 0.0], [1.9, 0.0]], dtype=np.float32)
        raw_scores = [cts_dir.score_single_step_grounding(z_cur_d, cands_z[i]) for i in range(2)]
        cal_z = cal_bias.calibrate_candidates(z_cur_d, cands_z)
        cal_scores = [cts_dir.score_single_step_grounding(z_cur_d, cal_z[i]) for i in range(2)]
        self.assertEqual(int(np.argmax(raw_scores)), 0)
        self.assertEqual(int(np.argmax(cal_scores)), 1, "LeWM calibration must genuinely influence candidate selection!")

        sub = summarize_faulted_and_clean_subsets_15a(all_outcomes, all_faults, arm2_rh)
        self.assertEqual(sub["faulted_subset_sr"]["arm0_flat"]["n"], 28)
        self.assertEqual(sub["clean_subset_sr"]["arm0_flat"]["n"], 56)
        self.assertEqual(sub["faulted_subset_sr"]["arm1_vlm_cali_no_rec"]["k"], 0)
        self.assertEqual(sub["faulted_subset_sr"]["arm2_vlm_cali_cts_rehome_fsm"]["k"], 28)
        self.assertEqual(sub["faulted_episodes_recovered_success"], 28)
        self.assertEqual(sub["clean_subset_sr"]["arm2_vlm_cali_cts_rehome_fsm"]["k"], 56)

    def test_07_timeout_2s_local_timer(self) -> None:
        time.sleep(0.10)
        rep = run_timeout_2s_injection_test(timeout_s=2.0, mock_sleep_s=2.3)
        self.assertEqual(rep["cmd_status"], "timeout")
        self.assertEqual(rep["fsm_state"], "FAULT_DETECTED")
        self.assertEqual(rep["fsm_action_mode"], "hold")
        self.assertTrue(rep["non_blocking_s1_ok"])
        self.assertTrue(rep["within_expected_band"])
        self.assertGreaterEqual(rep["elapsed_s"], 1.8)
        self.assertLessEqual(rep["elapsed_s"], 4.0)

    def test_08_ast_audit_seed_isolation_0600_secrets_and_dry_run(self) -> None:
        # Strict seed isolation
        self.assertGreaterEqual(len(PEG_TRAIN_SEEDS_15A), 220)
        assert_peg_seed_isolation(PEG_TRAIN_SEEDS_15A, PEG_BLIND_SEEDS_15A, val_seeds=PEG_VAL_SEEDS_15A)
        self.assertLess(max(CTS_COMPILE_SEEDS_15A), 8000)
        self.assertGreaterEqual(min(BLIND_SEEDS_15A), 8000)

        p15a_files = (
            "phase15a_peg_policy.py",
            "phase15a_recovery_skills.py",
            "phase15a_eval_pipeline.py",
            "phase15a_colab_runner.py",
            "phase15a_colab_launch.py",
            "phase15a_make_preview.py",
        )
        for fn in p15a_files:
            src = (THIS_DIR / fn).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for forbidden in ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com", "Restricted_Tenant"):
                self.assertNotIn(forbidden, src, f"Forbidden token {forbidden!r} in {fn}")
            # Zero mplib / toppra / solvePegInsertionSide imports & zero nn.Tanh()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for al in node.names:
                        for bad in ("mplib", "toppra", "solvepeginsertionside"):
                            self.assertNotIn(bad, al.name.lower())
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or "").lower()
                    for bad in ("mplib", "toppra", "solvepeginsertionside"):
                        self.assertNotIn(bad, mod)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(node.func.attr, "Tanh", f"nn.Tanh() forbidden in {fn}")
                    if node.func.attr == "get_link_jacobian":
                        kw_map = {kw.arg: kw.value for kw in node.keywords}
                        self.assertIn("local", kw_map)
                        self.assertIsInstance(kw_map["local"], ast.Constant)
                        self.assertIs(kw_map["local"].value, True)

        # Atomic 0o600 secret writes + zero shred
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "tok_launch.json"
            write_secret_file_0600(p1, '{"access_token":"p15"}')
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o600)
            _zero_shred(p1)
            self.assertFalse(p1.exists())

            p2 = Path(td) / "tok_runner.json"
            write_shm_secret_0600(p2, '{"access_token":"p15r"}')
            self.assertEqual(stat.S_IMODE(p2.stat().st_mode), 0o600)
            _zero_shred(p2)
            self.assertFalse(p2.exists())

            p3 = Path(td) / "remote_refresh.json"
            b64 = base64.b64encode(b'{"access_token":"t15"}').decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(str(p3), b64)
            self.assertIn("os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600", snippet)
            self.assertIn("os.replace(", snippet)
            exec(compile(snippet, "<p15a_shm_test>", "exec"), {})
            self.assertEqual(stat.S_IMODE(p3.stat().st_mode), 0o600)
            self.assertEqual(json.loads(p3.read_text(encoding="utf-8"))["access_token"], "t15")

        launch_src = (THIS_DIR / "phase15a_colab_launch.py").read_text(encoding="utf-8")
        self.assertLessEqual(MAX_CU_BUDGET_15A, 26.0)
        self.assertEqual(POST_STOP_SETTLE_S_15A, 5.0)
        for req in ("os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600", "wait(60.0)", "time.sleep(POST_STOP_SETTLE_S_15A)", "--force"):
            self.assertIn(req, launch_src)

        runner_src = (THIS_DIR / "phase15a_colab_runner.py").read_text(encoding="utf-8")
        self.assertEqual(DRIVE_RUN_BASE_15A, "Embodied_AI_Cloud/runs/phase15_a")
        for req in ("stop_and_save", "unassign_runtime", "upload_ok", "shred_secret_file", "0o600", "time.monotonic()"):
            self.assertIn(req, runner_src)

        out = subprocess.check_output(
            [
                sys.executable,
                str(THIS_DIR / "phase15a_colab_launch.py"),
                "--gpu", "L4",
                "--fallback-gpu", "T4",
                "--high-mem",
                "--cu-budget", "26.0",
                "--dry-run",
            ],
            text=True,
        )
        dry = json.loads(out)
        self.assertTrue(dry["dry_run_ok"])
        self.assertTrue(dry["tarball_ok"])
        self.assertEqual(dry["peg_train_demos"], 160)
        self.assertGreaterEqual(len(dry["phase15a_files"]), 6)

    def test_09_preview_rendering_panel_c_no_overlap(self) -> None:
        self.assertGreaterEqual(PANEL_C_YLIM_SCALE_15A, 2.15)
        self.assertEqual(PANEL_C_INSET_BOUNDS_15A, (0.56, 0.65, 0.40, 0.29))

        arm2_k = "arm2_vlm_cali_cts_rehome_fsm"
        rep = {
            "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
            "fault_injection_symmetric": True,
            "injected_fault_counts_by_arm": {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, arm2_k: 28},
            "smoke_test": {"peak_vram_gib": 8.4},
            "vlm_json_valid_wilson95": {"k": 196, "n": 196, "pct": 100.0, "ci95_low_pct": 98.1, "ci95_high_pct": 100.0},
            "vlm_telemetry": {
                "sync_vlm_calls": 168,
                "sync_json_valid": 168,
                "sync_p50_s": 2.95,
                "sync_p95_s": 8.90,
                "async_vlm_calls": 28,
                "async_json_valid": 28,
                "async_p50_s": 3.10,
                "async_p95_s": 8.85,
                "async_timeouts": 0,
            },
            "inject_timeout_2s_test": {"cmd_status": "timeout", "elapsed_s": 2.02, "fsm_action_mode": "hold"},
            "cts_off_support_triggers": 28,
            "rehome_invocations": 28,
            "rehome_completed": 28,
            "lewm_online_cal_applied_steps": 1420,
            "pooled_7axis": {
                "arm0_flat": {"pct": 52.4, "ci95_low_pct": 41.8, "ci95_high_pct": 62.7},
                "arm1_vlm_cali_no_rec": {"pct": 48.8, "ci95_low_pct": 38.4, "ci95_high_pct": 59.3},
                arm2_k: {"pct": 71.4, "ci95_low_pct": 61.0, "ci95_high_pct": 80.0},
                "faulted_subset_sr": {
                    "arm0_flat": {"pct": 10.7, "ci95_low_pct": 3.7, "ci95_high_pct": 27.2},
                    "arm1_vlm_cali_no_rec": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 12.1},
                    arm2_k: {"pct": 57.1, "ci95_low_pct": 39.1, "ci95_high_pct": 73.5},
                    "mcnemar_a2_vs_a1": {"p_value": 0.0001},
                },
                "clean_subset_sr": {
                    "arm0_flat": {"pct": 73.2, "ci95_low_pct": 60.4, "ci95_high_pct": 83.0},
                    "arm1_vlm_cali_no_rec": {"pct": 73.2, "ci95_low_pct": 60.4, "ci95_high_pct": 83.0},
                    arm2_k: {"pct": 78.6, "ci95_low_pct": 66.2, "ci95_high_pct": 87.3},
                },
                "recovery_summary": {
                    "cts_off_support_triggers": 28,
                    "rehome_invocations": 28,
                    "rehome_completed": 28,
                    "faulted_episodes_recovered_success": 16,
                },
            },
            "libero_plus_7axis": {
                ax: {
                    "arm0_flat": {"pct": 50.0, "ci95_low_pct": 25.4, "ci95_high_pct": 74.6},
                    "arm1_vlm_cali_no_rec": {"pct": 50.0, "ci95_low_pct": 25.4, "ci95_high_pct": 74.6},
                    arm2_k: {"pct": 75.0, "ci95_low_pct": 46.8, "ci95_high_pct": 91.1},
                }
                for ax in OOD_AXES_7_13A
            },
            "peg_insertion_paired": {
                "status": "OK",
                "demo_successes": 160,
                "arms": {
                    "vision_flow_base": {"sr_wilson95": {"pct": 16.7, "ci95_low_pct": 6.7, "ci95_high_pct": 35.8}, "mean_peak_force_n": 42.1},
                    "dexprism_cowm_vision": {"sr_wilson95": {"pct": 37.5, "ci95_low_pct": 21.2, "ci95_high_pct": 57.3}, "mean_peak_force_n": 36.4},
                    "dexprism_cowm_ft_admittance": {"sr_wilson95": {"pct": 54.2, "ci95_low_pct": 35.1, "ci95_high_pct": 72.1}, "mean_peak_force_n": 14.8},
                },
                "mcnemar_ft_vs_base": {"p_value": 0.0039},
                "wilcoxon_peak_force_ft_vs_base": {"p_value": 0.0001},
            },
        }
        vram_mock = {
            "gpu_peak_mib": 8520,
            "gpu_total_mib": 22564,
            "vram_series_mib": [4000 + (i % 40) * 110 for i in range(250)],
        }

        with tempfile.TemporaryDirectory() as td:
            import matplotlib.pyplot as _plt

            orig_savefig = _plt.Figure.savefig
            captured_labels: List[Tuple[str, str]] = []
            panel_c_ylim: List[Tuple[float, float]] = []

            def _spy_savefig(fig_self: Any, *a: Any, **kw: Any) -> Any:
                for ax in fig_self.axes[:4]:
                    captured_labels.append((ax.get_xlabel(), ax.get_ylabel()))
                panel_c_ylim.append(fig_self.axes[2].get_ylim())
                return orig_savefig(fig_self, *a, **kw)

            _plt.Figure.savefig = _spy_savefig  # type: ignore[method-assign]
            try:
                out_png = render_preview_15a(rep, Path(td) / "phase15a_3layer_preview.png", vram_data=vram_mock)
            finally:
                _plt.Figure.savefig = orig_savefig  # type: ignore[method-assign]

            self.assertEqual(len(captured_labels), 4)
            for idx, (xl, yl) in enumerate(captured_labels):
                self.assertTrue(len(xl.strip()) > 0, f"Panel {idx} missing xlabel!")
                self.assertTrue(len(yl.strip()) > 0, f"Panel {idx} missing ylabel!")
            self.assertGreaterEqual(panel_c_ylim[0][1], 8.90 * 2.14, "Panel C ylim must be >= 2.15 * max_lat!")
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 15_000)
            self.assertLess(out_png.stat().st_size, 1_000_000)

    def test_10_p2_1_s0_safety_precedence_overrides_active_rehome(self) -> None:
        """[P2-1] Real >35 N overforce mid-RE_HOMING MUST immediately abort RE_HOMING & obey S0 hold/retract."""
        env = _MockReHomeTabletopEnv15A()
        telemetry = VLMTelemetryTracker()
        vlm = VLMPlannerClient(
            VLMClientConfig(),
            mock_generate_fn=lambda rgb, p: (
                '{"skill_id":"stack","target_uv":[0.5,0.5],"goal_uv":[0.5,0.5],"max_force_n":35,"timeout_s":6,"rationale":"ok"}'
            ),
        )
        wrench_step = {"i": 0}

        def _mid_rehome_overforce_wrench() -> np.ndarray:
            t = wrench_step["i"]
            wrench_step["i"] += 1
            # Inject an unexpected real 60 N collision right in the middle of RE_HOMING (step ~18)!
            if t == 18:
                return np.array([0.0, 0.0, -60.0, 0.0, 0.0, 0.0], dtype=np.float32)
            return np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32)

        try:
            res = run_single_episode_15a(
                env=env,
                arm_name="arm2_vlm_cali_cts_rehome_fsm",
                axis="lighting_shift",
                seed=8001,  # faulted seed (s % 3 == 0) -> triggers RE_HOMING around step 15
                spec=sample_axis_perturbation("lighting_shift", 8001),
                fault_spec=sample_symmetric_physical_fault(8001),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=lambda step_i, b, w, prop, pb, ph, fr, ucs, cal=None: np.concatenate(
                    [READY_QPOS_PANDA + 0.15, np.array([-1.0], dtype=np.float32)]
                ),
                reset_s1_buffer_fn=lambda: None,
                extract_wrench_fn=_mid_rehome_overforce_wrench,
                vlm=vlm,
                telemetry=telemetry,
                max_steps=40,
                ready_qpos_7=READY_QPOS_PANDA,
                rehome_cfg=ReHomeBridgeConfig15A(re_home_steps=10, settle_steps=1, max_retries=2),
            )
            self.assertIsNotNone(res.rehome_summary)
            self.assertGreaterEqual(
                res.rehome_summary["rehome_aborted_safety"],
                1,
                "S0 safety hold/retract MUST immediately abort active RE_HOMING on mid-rehome overforce!",
            )
            self.assertGreaterEqual(res.fsm_summary["force_vetoes"], 2)
        finally:
            vlm.close()


if __name__ == "__main__":
    unittest.main()
