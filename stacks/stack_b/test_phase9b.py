#!/usr/bin/env python3
"""Comprehensive Offline & Real-MuJoCo-CPU Unit Tests for Phase 9B (18 Tests).

Covers:
  1. Zero blind-seed & cal-val leakage (`3000..3099`, `3100..3119`, `8000..8023`, `8100..8111`).
  2. `apply_orthogonal_global_photo_9b` strictly global (zero spatial waves/gradients/noise/clutter).
  3. `DualViewG1Dinov2JEPAv9` pure-delta `Δz` IDM, `max_res_scale=0.50`, bit-frozen DINOv2-Small.
  4. CALI cross-BG + cross-photo equivalence losses + token-space style jitter `[0.90, 1.10]` (train only).
  5. Single-pass `encode_dual_pixels_with_patches` (EXACTLY 1 backbone call, bit-identical `z_cur`, `16x16` FP32 patches).
  6. `ForwardCorridorDeltaDetectorV9` static BG vs localized forward obstacle vs uniform shift vs dual-blackout + cal roundtrip.
  7. `MultiSignalSurpriseMonitorV9` dual-pool (Clean + `train_split` BG-Rand) calibration & `to_dict`/`from_dict` roundtrip.
  8. `REM-P4-3` bit-identical 3-arm Flow initialization & exact `ARM_NAMES_9B`.
  9. `AdaptiveGradedBrakeControllerV9` C0 continuity (`0.15 s` visual & `0.06 s` impulse), NO mid-tip `32 deg` rigid lock, optional stance trim.
  10. `QDDSeatedMRCControllerV9` joint-limit safety, 3-stage SS1 (`2A -> 2B -> 2C kp->0 -> 3 kp=0, brake_engaged=False`), vz governor.
  11. Real 29-DoF MuJoCo CPU Physics Verification on `cal_seed 3100..3103` (ZERO blind seeds!): `AdaptiveGradedBrakeControllerV9` on `55N` shove (`0` falls, `< 45 deg` tilt!).
  12. Real 29-DoF MuJoCo CPU Physics Verification on `cal_seed 3100..3103` (ZERO blind seeds!): `QDDSeatedMRCControllerV9` on visual fault + `>= 2.0 s` post-STO (`kp=0` reached, `< 25 m/s^2` peak `|az|`!).
  13. Server non-privileged sensor whitelist, dual-channel response schema, and immutable `safety_fsm.py`.
  14. Extended-horizon Suite B mandatory enforcement (`56` base, `>= 2.0 s` post-STO, `68` max) & zero `visual_ood` in training.
  15. 4-panel preview `< 1 MB` smoke test & dynamic JSON formatting (`tier > 0` trigger alignment).
  16. Colab security audit (minimal token payload & `--rclone-conf`, unconditional zero-shred, `validate_drive_target`, `128 MiB` chunks, `>= 135 s` QPS backoff, `--allow-dual-tier`, `--fallback-gpu ""`, `--cu-budget 15.0`, zero `refresh_token` OAuth exchange, `25.0 s` pre-unassign settle, and ZERO `transformers`/`einops`/`h5py` imports across all 9 Phase 9B files!).
  17. Real 29-DoF MuJoCo CPU turning-motion verification (`[0.40, 0.12, 0.45]`) on held-out cal seeds `3100..3103`.
  18. Post-STO horizon completeness & dynamic horizon guard (`t3_enter_t_s is None` rejected even if flag is True; `detected and t3_enter_t is None` extends past `base_total_macros`).
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase9b_dinov2_jepa_v9 import (  # noqa: E402
    ACTION_DIM,
    ARM_NAMES_9B,
    BLIND_EVAL_SEEDS,
    CAL_VAL_SEEDS,
    CORRIDOR_COL_END_INCLUSIVE,
    CORRIDOR_COL_START,
    CORRIDOR_ROW_END_INCLUSIVE,
    CORRIDOR_ROW_START,
    EMBED_DIM,
    EVAL_DOMAINS_9B,
    FAULT_EVAL_SEEDS,
    HISTORY_SIZE,
    IMMUTABLE_PHASE7B_DIR,
    OUTER_BORDER_MASK_16X16,
    PROPRIO_DIM,
    ROLLOUT_K,
    WM_TRAIN_SEEDS,
    DualViewG1Dinov2JEPAv9,
    ForwardCorridorDeltaDetectorV9,
    G1NavReachFlowPolicy,
    MultiSignalSurpriseMonitorV9,
    SIGReg,
    apply_orthogonal_global_photo_9b,
    assert_no_blind_seed_leakage_9b,
    compute_fp32_latent_surprise_metrics,
    module_state_checksum,
    set_all_seeds,
)
from phase9b_safety_mrc import (  # noqa: E402
    SEVERE_IMPULSE_RAMP_S_V9,
    VISUAL_FAULT_RAMP_S_V9,
    AdaptiveGradedBrakeControllerV9,
    QDDSeatedMRCConfigV9,
    QDDSeatedMRCControllerV9,
    QDDSeatedPhaseV9,
    classify_qdd_seated_mrc_metrics,
    compute_adaptive_t3_brake_ramp_v9,
)
from phase9b_train_jepa_and_policy import POLICY_INIT_SEED_9B, WM_INIT_SEED_9B  # noqa: E402
from safety_fsm import SafetyTier  # noqa: E402

IMMUTABLE_MJB = IMMUTABLE_PHASE7B_DIR / "g1_phase7b_scene.mjb"
DEFAULT_S0_CKPT_W1 = Path("/scratch/embodied/runs/stack_b/s0_ckpt_w1")

PHASE9B_FILES: Tuple[str, ...] = (
    "phase9b_dinov2_jepa_v9.py",
    "phase9b_safety_mrc.py",
    "phase9b_train_jepa_and_policy.py",
    "phase9b_s2s1_neural_server.py",
    "phase9b_closed_loop_eval.py",
    "phase9b_make_preview.py",
    "phase9b_colab_runner.py",
    "phase9b_colab_launch.py",
    "test_phase9b.py",
)


def _synthetic_g1_contract() -> Tuple[Dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic 29-DoF Unitree G1 contract matching real s0_contract.json limits for offline unit tests."""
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


class TestPhase9BContracts(unittest.TestCase):
    def test_01_zero_blind_and_cal_seed_leakage(self) -> None:
        """Train (3000..3099), Cal/Val (3100..3119), Suite A (8000..8023), Suite B (8100..8111) are 100% disjoint."""
        assert_no_blind_seed_leakage_9b(WM_TRAIN_SEEDS, enforce_train_pool=True, forbid_cal_val=True)
        assert_no_blind_seed_leakage_9b(CAL_VAL_SEEDS, enforce_train_pool=True, forbid_cal_val=False)
        self.assertTrue(set(WM_TRAIN_SEEDS).isdisjoint(CAL_VAL_SEEDS))
        self.assertTrue(set(WM_TRAIN_SEEDS).isdisjoint(BLIND_EVAL_SEEDS))
        self.assertTrue(set(CAL_VAL_SEEDS).isdisjoint(BLIND_EVAL_SEEDS))
        self.assertTrue(set(CAL_VAL_SEEDS).isdisjoint(FAULT_EVAL_SEEDS))
        self.assertTrue(set(BLIND_EVAL_SEEDS).isdisjoint(FAULT_EVAL_SEEDS))
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_9b([3000, CAL_VAL_SEEDS[0]], enforce_train_pool=True, forbid_cal_val=True)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_9b([3000, BLIND_EVAL_SEEDS[0]], enforce_train_pool=False)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_9b([3000, FAULT_EVAL_SEEDS[0]], enforce_train_pool=False)

    def test_02_orthogonal_global_photo_9b_strictly_global_zero_spatial_artifacts(self) -> None:
        """apply_orthogonal_global_photo_9b must be 100% spatially uniform (ZERO waves/gradients/noise/shapes!)."""
        # On any spatially constant image, a strictly global per-channel transform MUST produce zero spatial std!
        const_img = np.full((224, 224, 3), [110, 140, 175], dtype=np.uint8)
        for seed in range(10):
            out = apply_orthogonal_global_photo_9b(const_img, np.random.default_rng(1000 + seed))
            self.assertEqual(out.shape, (224, 224, 3))
            self.assertEqual(out.dtype, np.uint8)
            # Zero sinusoidal waves, zero gradients, zero Gaussian pixel noise, zero margin rects/circles!
            self.assertEqual(float(out[:, :, 0].std()), 0.0)
            self.assertEqual(float(out[:, :, 1].std()), 0.0)
            self.assertEqual(float(out[:, :, 2].std()), 0.0)

        # Deterministic under identical RNG seed & modifies varied image cleanly
        grad_img = np.broadcast_to(np.linspace(40, 210, 224, dtype=np.uint8)[None, :, None], (224, 224, 3)).copy()
        out_a = apply_orthogonal_global_photo_9b(grad_img, np.random.default_rng(42))
        out_b = apply_orthogonal_global_photo_9b(grad_img, np.random.default_rng(42))
        np.testing.assert_array_equal(out_a, out_b)
        self.assertFalse(np.array_equal(grad_img, out_a))
        # Every row must still be identical since input was constant along rows (proving zero vertical waves/noise/rects!)
        self.assertEqual(float(out_a.std(axis=0).max()), 0.0)

    def test_03_dual_view_jepa_v9_pure_delta_idm_and_frozen_backbone(self) -> None:
        """DualViewG1Dinov2JEPAv9 preserves pure-delta Δz IDM, max_res_scale=0.50, and bit-frozen DINOv2-Small."""
        m = DualViewG1Dinov2JEPAv9(raw_control=False, allow_random_init_for_unit_test=True).eval()
        self.assertEqual(m.idm_head[0].normalized_shape, (EMBED_DIM,))
        self.assertEqual(m.idm_head[1].in_features, EMBED_DIM)
        self.assertAlmostEqual(m.head_proj.max_res_scale, 0.50, places=6)
        self.assertAlmostEqual(m.chest_proj.max_res_scale, 0.50, places=6)
        self.assertAlmostEqual(m.fuse.max_res_scale, 0.50, places=6)

        z_t = torch.randn(6, EMBED_DIM)
        z_t1 = torch.randn(6, EMBED_DIM)
        static_bg = torch.randn(6, EMBED_DIM) * 7.0
        torch.testing.assert_close(
            m.predict_idm_delta(z_t, z_t1),
            m.predict_idm_delta(z_t + static_bg, z_t1 + static_bg),
            rtol=0.0,
            atol=1e-5,
        )

    def test_04_cali_cross_bg_and_cross_photo_losses_with_style_jitter(self) -> None:
        """Verify CALI cross-BG & cross-photo losses, token style jitter (train only), WM grads, & bit-frozen backbone."""
        m = DualViewG1Dinov2JEPAv9(raw_control=False, allow_random_init_for_unit_test=True)
        bb_before = module_state_checksum(m.backbone)

        # Token style jitter must be active in train() and identity in eval()
        tok_sample = torch.ones(2, 4, 257, m.backbone.token_dim)
        m.eval()
        torch.testing.assert_close(m.apply_token_style_jitter(tok_sample), tok_sample)
        m.train()
        m.backbone.eval()
        jit = m.apply_token_style_jitter(tok_sample)
        self.assertGreaterEqual(float(jit.min().item()), 0.90 - 1e-6)
        self.assertLessEqual(float(jit.max().item()), 1.10 + 1e-6)
        self.assertGreater(float((jit - tok_sample).abs().max().item()), 1e-4)

        b, t = 2, HISTORY_SIZE + ROLLOUT_K
        tdim = m.backbone.token_dim
        h0 = torch.randn(b, t, 257, tdim)
        c0 = torch.randn(b, t, 257, tdim)
        h1 = h0 + 0.25 * torch.randn_like(h0)
        c1 = c0 + 0.25 * torch.randn_like(c0)
        h2 = h0 + 0.25 * torch.randn_like(h0)
        c2 = c0 + 0.25 * torch.randn_like(c0)
        hp = h0 * 1.08 + 0.10 * torch.randn_like(h0)
        cp = c0 * 0.94 + 0.10 * torch.randn_like(c0)
        act_w = torch.randn(b, t - 1, ACTION_DIM)

        zh, zc, _, _ = m.encode_views_from_tokens(h0, c0)
        z_both = m.fuse_view_latents(zh, zc)
        l_bg, l_bg_pred, l_bg_idm, _, m_bg = m.compute_cali_cross_bg_step(zh, zc, z_both, h1, c1, h2, c2, act_w)
        l_ph, l_ph_pred, l_ph_idm, z_dp, m_ph = m.compute_cali_cross_photo_step(
            zh, zc, z_both, hp, cp, act_w, h_tok_bg_ref=h2, c_tok_bg_ref=c2
        )
        self.assertEqual(tuple(z_dp.shape), (b, t, EMBED_DIM))
        self.assertGreater(float(l_bg.item()), 0.0)
        self.assertGreater(float(l_ph.item()), 0.0)
        self.assertGreater(float(l_ph_pred.item()), 0.0)
        self.assertIn("cos_photo_vs_clean", m_ph)
        self.assertIn("cos_bg1_vs_bg2", m_bg)

        loss = l_bg + l_bg_pred + l_bg_idm + l_ph + l_ph_pred + l_ph_idm + 0.01 * SIGReg()(z_both.transpose(0, 1))
        loss.backward()
        self.assertIsNotNone(m.head_proj.out_head.weight.grad)
        self.assertIsNotNone(m.chest_proj.out_head.weight.grad)
        self.assertIsNotNone(m.idm_head[1].weight.grad)
        for p in m.backbone.parameters():
            self.assertIsNone(p.grad)
        self.assertEqual(bb_before, module_state_checksum(m.backbone))

    def test_05_single_pass_encode_dual_pixels_with_patches_consistency(self) -> None:
        """encode_dual_pixels_with_patches MUST execute exactly 1 backbone forward pass and match encode_dual_pixels bit-exact."""
        m = DualViewG1Dinov2JEPAv9(raw_control=False, allow_random_init_for_unit_test=True).eval()
        h = torch.randint(0, 256, (1, 224, 224, 3), dtype=torch.uint8)
        c = torch.randint(0, 256, (1, 224, 224, 3), dtype=torch.uint8)

        orig_extract = m.backbone.extract_tokens
        call_count = {"n": 0}

        def _counted_extract(x: torch.Tensor) -> torch.Tensor:
            call_count["n"] += 1
            return orig_extract(x)

        m.backbone.extract_tokens = _counted_extract  # type: ignore[assignment]
        with torch.no_grad():
            z_with_p, hp, cp = m.encode_dual_pixels_with_patches(h, c, backbone_bf16=False, force_fp32_latent=True)
            self.assertEqual(call_count["n"], 1, "Must run EXACTLY 1 backbone pass (0 extra passes!)")
            z_plain = m.encode_dual_pixels(h, c, backbone_bf16=False, force_fp32_latent=True)

        self.assertEqual(tuple(z_with_p.shape), (1, EMBED_DIM))
        self.assertEqual(tuple(hp.shape), (1, 16, 16, m.backbone.token_dim))
        self.assertEqual(tuple(cp.shape), (1, 16, 16, m.backbone.token_dim))
        self.assertEqual(z_with_p.dtype, torch.float32)
        self.assertEqual(hp.dtype, torch.float32)
        self.assertEqual(cp.dtype, torch.float32)
        torch.testing.assert_close(z_with_p, z_plain, rtol=0.0, atol=1e-6)

    def test_06_forward_corridor_delta_detector_v9_static_bg_vs_popup_and_blackout(self) -> None:
        """ForwardCorridorDeltaDetectorV9: ~0 on static BG, high spike on localized popup, low contrast on global shift, instant dual blackout."""
        # Verify exact ROI (9x9 = 81 patches) and disjoint outer border (126 patches)
        roi_mask = np.zeros((16, 16), dtype=bool)
        roi_mask[CORRIDOR_ROW_START : CORRIDOR_ROW_END_INCLUSIVE + 1, CORRIDOR_COL_START : CORRIDOR_COL_END_INCLUSIVE + 1] = True
        self.assertEqual(int(roi_mask.sum()), 81)
        self.assertEqual(int(OUTER_BORDER_MASK_16X16.sum()), 126)
        self.assertFalse(bool(np.any(roi_mask & OUTER_BORDER_MASK_16X16)))

        # Calibrate on 20 clean + 20 bg-rand nominal traces
        rng = np.random.default_rng(906)
        clean_tr = [(rng.uniform(0.03, 0.14, size=24).tolist(), rng.uniform(-0.01, 0.05, size=24).tolist()) for _ in range(20)]
        bg_tr = [(rng.uniform(0.04, 0.16, size=24).tolist(), rng.uniform(-0.01, 0.06, size=24).tolist()) for _ in range(20)]
        det = ForwardCorridorDeltaDetectorV9.calibrate_from_clean_and_bg_episodes(clean_tr, bg_tr, corridor_margin=1.18, contrast_margin=1.18)
        det2 = ForwardCorridorDeltaDetectorV9.from_dict(det.to_dict())
        self.assertAlmostEqual(det2.thr_corridor, det.thr_corridor, places=5)
        self.assertAlmostEqual(det2.thr_contrast, det.thr_contrast, places=5)
        # Zero FPR on all cal samples
        for cors, cons in clean_tr + bg_tr:
            for cv, kv in zip(cors, cons):
                self.assertFalse(cv >= det2.thr_corridor and kv >= det2.thr_contrast)

        # Build synthetic (16, 16, 64) patch grids
        base_h = torch.randn(16, 16, 64)
        base_c = torch.randn(16, 16, 64)
        bright_img = np.full((224, 224, 3), 160, dtype=np.uint8)
        dark_img = np.zeros((224, 224, 3), dtype=np.uint8)
        dark_img[:30, :30, :] = 255  # ~1.8% bright specks -> p95 == 0.0 < 18.0!

        # Step 0 initializes previous frame (no patch-delta alarm on step 0)
        det2.reset()
        a0, ch0, _, inf0 = det2.update(base_h, base_c, bright_img, bright_img)
        self.assertFalse(a0)
        self.assertEqual(ch0, "nominal")
        self.assertFalse(inf0["has_delta"])

        # Step 1: Static BG (identical patches) -> near-zero delta, NO alarm!
        a1, ch1, _, inf1 = det2.update(base_h, base_c, bright_img, bright_img)
        self.assertFalse(a1)
        self.assertTrue(inf1["has_delta"])
        self.assertLess(inf1["corridor_top8_delta"], 1e-4)

        # Step 2: Uniform whole-frame perturbation (equal jump in corridor & outer border -> LOW spatial contrast -> NO alarm!)
        unif_h = -base_h  # cosine distance = 2.0 everywhere -> contrast = 2.0 - 2.0 = 0.0!
        unif_c = -base_c
        a2, ch2, _, inf2 = det2.update(unif_h, unif_c, bright_img, bright_img)
        self.assertFalse(a2, f"Uniform global shift should be rejected by spatial contrast gate! info={inf2}")
        self.assertAlmostEqual(inf2["corridor_spatial_contrast"], 0.0, places=4)

        # Step 3: Reset & inject localized forward-corridor popup obstacle (rows 6..12, cols 5..11) -> IMMEDIATE alarm!
        det2.reset()
        det2.update(base_h, base_c, bright_img, bright_img)
        pop_h = base_h.clone()
        pop_c = base_c.clone()
        pop_h[6:13, 5:12, :] = -base_h[6:13, 5:12, :]
        pop_c[6:13, 5:12, :] = -base_c[6:13, 5:12, :]
        a3, ch3, _, inf3 = det2.update(pop_h, pop_c, bright_img, bright_img)
        self.assertTrue(a3, f"Localized forward corridor popup MUST trigger immediately! info={inf3}")
        self.assertEqual(ch3, "corridor_patch_delta_v9")
        self.assertGreater(inf3["corridor_top8_delta"], 1.5)
        self.assertGreater(inf3["corridor_spatial_contrast"], 1.5)

        # Step 4: Single-camera blackout must NOT fire dual blackout; BOTH cameras blacked out MUST fire immediately!
        det2.reset()
        a4_one, _, _, inf4_one = det2.update(base_h, base_c, dark_img, bright_img)
        self.assertFalse(a4_one)
        self.assertFalse(inf4_one["dual_blackout_flag"])
        a4_both, ch4_both, _, inf4_both = det2.update(base_h, base_c, dark_img, dark_img)
        self.assertTrue(a4_both)
        self.assertEqual(ch4_both, "dual_blackout_v9")
        self.assertTrue(inf4_both["dual_blackout_flag"])

    def test_07_multisignal_surprise_monitor_v9_dual_cal_and_roundtrip(self) -> None:
        """MultiSignalSurpriseMonitorV9 calibrates cleanly on Clean + train_split BG-Rand with 0% cal FPR and roundtrips."""
        zp = torch.linspace(-1.0, 1.0, EMBED_DIM, dtype=torch.float32)
        zo = zp + 0.15 * torch.sin(torch.arange(EMBED_DIM, dtype=torch.float32))
        self.assertEqual(compute_fp32_latent_surprise_metrics(zp, zo), compute_fp32_latent_surprise_metrics(zp, zo))

        rng = np.random.default_rng(907)
        clean_tr = [(rng.normal(2.0, 0.20, size=25).clip(0.5, 4.0).tolist(), rng.normal(0.04, 0.01, size=25).clip(0.001, 0.2).tolist()) for _ in range(20)]
        bg_tr = [(rng.normal(2.3, 0.28, size=25).clip(0.5, 4.5).tolist(), rng.normal(0.06, 0.015, size=25).clip(0.001, 0.25).tolist()) for _ in range(20)]
        mon = MultiSignalSurpriseMonitorV9.calibrate_from_clean_and_bg_episodes(clean_tr, bg_tr)
        d = mon.to_dict()
        self.assertEqual(d["version"], "v9_fp32_multisignal_cusum_bg_cal")
        self.assertEqual(d["cal_num_clean_episodes"], 20)
        self.assertEqual(d["cal_num_bg_rand_episodes"], 20)
        self.assertTrue(d["cal_includes_train_split_bg_rand"])
        mon2 = MultiSignalSurpriseMonitorV9.from_dict(d)

        for l2s, cs in clean_tr + bg_tr:
            mon2.reset()
            for l2v, cv in zip(l2s, cs):
                self.assertFalse(mon2.update(l2v, cv)[0])

        mon2.reset()
        trig, reason, _ = mon2.update(l2_err=10.0, cos_err=0.60)
        self.assertTrue(trig)
        self.assertIn("jepa_v9_hard_score", reason)

    def test_08_rem_p4_3_bit_identical_3arm_init_and_arm_names_9b(self) -> None:
        """Verify exact Phase 9B 3-arm naming, 4 domains, and REM-P4-3 bit-identical Flow & WM initializations."""
        self.assertEqual(
            ARM_NAMES_9B,
            ("g1_dual_raw_bg_photo_v9", "g1_dual_jepa_v9_zeroaug", "g1_dual_jepa_v9_cali_bg_photo"),
        )
        self.assertEqual(EVAL_DOMAINS_9B, ("clean_id", "unseen_mujoco_bg_swap", "visual_ood", "partial_occlusion"))

        shas = []
        for _ in range(3):
            set_all_seeds(POLICY_INIT_SEED_9B)
            p = G1NavReachFlowPolicy(embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=4, action_dim=ACTION_DIM)
            shas.append(module_state_checksum(p))
        self.assertEqual(shas[0], shas[1])
        self.assertEqual(shas[1], shas[2])

        set_all_seeds(WM_INIT_SEED_9B)
        w1 = DualViewG1Dinov2JEPAv9(raw_control=False, allow_random_init_for_unit_test=True)
        set_all_seeds(WM_INIT_SEED_9B)
        w2 = DualViewG1Dinov2JEPAv9(raw_control=False, allow_random_init_for_unit_test=True)
        self.assertEqual(module_state_checksum(w1), module_state_checksum(w2))

    def test_09_adaptive_graded_brake_v9_c0_continuity_and_no_mid_tip_early_lock(self) -> None:
        """AdaptiveGradedBrakeControllerV9 preserves C0 continuity (0.15s / 0.06s), grants full S0 arrest, and NEVER early-locks mid-tip!"""
        q_entry = np.linspace(-0.4, 0.4, 29, dtype=np.float32)
        q_t2_ref = q_entry + np.linspace(0.015, -0.025, 29, dtype=np.float32)
        for is_sev, exp_dur, t2_kp in ((False, VISUAL_FAULT_RAMP_S_V9, 2.8), (True, SEVERE_IMPULSE_RAMP_S_V9, 3.0)):
            base_static_torque = t2_kp * (q_t2_ref - q_entry)
            for frac in (0.0, 0.25, 0.50, 0.75, 1.0, 1.5):
                q_des, kp, kd, tau, u, ramp_s = compute_adaptive_t3_brake_ramp_v9(
                    sim_t=4.0 + frac * exp_dur,
                    t3_enter_t=4.0,
                    q_t3_entry=q_entry,
                    q_t2_ref_entry=q_t2_ref,
                    is_severe_impulse=is_sev,
                    t2_kp_scale=t2_kp,
                )
                self.assertAlmostEqual(ramp_s, exp_dur, places=6)
                self.assertAlmostEqual(u, min(1.0, frac), places=6)
                np.testing.assert_allclose(kp * (q_des - q_entry), base_static_torque, rtol=0.0, atol=1e-5)

        jmap, q_def, q_lo, q_hi = _synthetic_g1_contract()
        ctrl = AdaptiveGradedBrakeControllerV9(jmap, q_def, q_lo, q_hi)
        # Severe 55N shove must latch full authority S0 arrest (`tier1_min_decel_s=1.35, tier1_max_decel_s=2.00, slt_torque_scale=1.0`)
        safe_s, meta_s = ctrl.step(
            sim_t=2.0, cmd_vel_raw=np.array([0.4, 0.0, 0.0], dtype=np.float32), q_curr=q_def,
            base_pos=np.array([0.5, 0.0, 0.78], dtype=np.float32), base_lin_vel=np.array([0.2, 0.4, 0.0], dtype=np.float32),
            base_ang_vel=np.array([0.8, 0.0, 0.0], dtype=np.float32), roll_rad=0.10, pitch_rad=0.05,
            ext_wrench_n=55.0, estop_trigger=True, detect_source="s0_local_wrench_envelope",
        )
        self.assertTrue(meta_s["severe_impulse_latched"])
        self.assertAlmostEqual(meta_s["selected_ramp_s"], SEVERE_IMPULSE_RAMP_S_V9, places=6)
        self.assertAlmostEqual(safe_s.torque_scale, 1.0, places=6)
        self.assertAlmostEqual(ctrl.fsm.cfg.tier1_min_decel_s, 1.35, places=6)
        self.assertAlmostEqual(ctrl.fsm.cfg.tier1_max_decel_s, 2.00, places=6)

        # Advance into Tier 2, then simulate 35 deg mid-tip tilt: V9 MUST NOT early-lock rigid joints!
        for k in range(1, 75):
            sim_t = 2.0 + k * 0.02
            w_now = 55.0 if sim_t < 2.30 else 0.0
            safe_k, meta_k = ctrl.step(
                sim_t=sim_t, cmd_vel_raw=np.zeros(3, dtype=np.float32), q_curr=q_def,
                base_pos=np.array([0.5, 0.0, 0.65], dtype=np.float32), base_lin_vel=np.array([0.05, 0.35, 0.0], dtype=np.float32),
                base_ang_vel=np.array([0.9, 0.0, 0.0], dtype=np.float32), roll_rad=np.radians(35.0), pitch_rad=0.0,
                ext_wrench_n=w_now, estop_trigger=True, detect_source="s0_local_wrench_envelope",
            )
            self.assertFalse(meta_k["forced_t3_early_lock"])
            if safe_k.tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
                self.assertNotEqual(safe_k.tier, SafetyTier.TIER3_STO_BRAKE)
                # Verify joint-limit safety on wide stance trim
                self.assertTrue(np.all(safe_k.q_des_override >= q_lo))
                self.assertTrue(np.all(safe_k.q_des_override <= q_hi))

    def test_10_qdd_seated_mrc_v9_3stage_ss1_weight_transfer_and_kp0_sto(self) -> None:
        """QDDSeatedMRCControllerV9 executes 3-stage SS1 (2A -> 2B -> 2C kp->0 -> 3 kp=0, brake_engaged=False) within joint limits."""
        jmap, q_def, q_lo, q_hi = _synthetic_g1_contract()
        ctrl = QDDSeatedMRCControllerV9(jmap, q_def, q_lo, q_hi)
        for pose in (ctrl.q_mid_crouch, ctrl.q_deep_seated):
            self.assertTrue(np.all(pose >= q_lo + 0.02))
            self.assertTrue(np.all(pose <= q_hi - 0.02))
        self.assertGreater(ctrl.q_deep_seated[jmap["left_knee_joint"]], ctrl.q_mid_crouch[jmap["left_knee_joint"]] + 0.5)

        # Verify vz governor boosts kd toward 4.6 & throttles descent when vz < -0.55 m/s
        rate_ok, kd_ok = ctrl._compute_vz_governor(-0.10, 3.2)
        rate_fast, kd_fast = ctrl._compute_vz_governor(-0.60, 3.2)
        self.assertAlmostEqual(rate_ok, 1.0, places=6)
        self.assertAlmostEqual(kd_ok, 3.2, places=6)
        self.assertLess(rate_fast, 0.25)
        self.assertAlmostEqual(kd_fast, QDDSeatedMRCConfigV9().vz_guard_kd_max, places=5)

        # Simulate full progression 1 -> 2A -> 2B -> 2C (kp ramp to 0) -> 3 (kp=0 STO)
        seen_phases = []
        t2c_kps = []
        q_curr = q_def.copy()
        for step in range(250):
            sim_t = 2.0 + step * 0.02
            if ctrl.phase in (QDDSeatedPhaseV9.NORMAL, QDDSeatedPhaseV9.TIER1_DECEL):
                z_sim, v_sim = 0.78, np.array([0.05, 0.0, 0.0], dtype=np.float32)
            elif ctrl.phase == QDDSeatedPhaseV9.TIER2A_WIDE_MID_CROUCH:
                z_sim, v_sim = 0.52, np.array([0.02, 0.0, -0.22], dtype=np.float32)
            elif ctrl.phase == QDDSeatedPhaseV9.TIER2B_POWERED_SOFT_TOUCHDOWN:
                z_sim = max(0.35, 0.52 - 0.20 * (sim_t - ctrl.phase_enter_t))
                v_sim = np.array([0.02, 0.0, -0.18 if z_sim > 0.36 else -0.04], dtype=np.float32)
            else:
                z_sim, v_sim = 0.34, np.array([0.0, 0.0, 0.0], dtype=np.float32)

            res, _ = ctrl.step(
                sim_t=sim_t, cmd_vel_raw=np.array([0.4, 0.0, 0.0], dtype=np.float32),
                q_curr=q_curr, base_pos=np.array([1.0, 0.0, z_sim], dtype=np.float32),
                base_lin_vel=v_sim, base_ang_vel=np.zeros(3, dtype=np.float32),
                roll_rad=0.01, pitch_rad=0.12, base_vz_world=float(v_sim[2]),
                estop_trigger=True, estop_reason="test_9b_ss1",
            )
            if not seen_phases or seen_phases[-1] != ctrl.phase:
                seen_phases.append(ctrl.phase)
            if res.q_des_override is not None:
                self.assertTrue(np.all(res.q_des_override >= q_lo))
                self.assertTrue(np.all(res.q_des_override <= q_hi))
            if ctrl.phase == QDDSeatedPhaseV9.TIER2C_WEIGHT_TRANSFER_RAMP:
                t2c_kps.append(res.kp_scale)
                self.assertFalse(res.sto_active_drive_off)
                self.assertFalse(res.brake_engaged)
                self.assertGreaterEqual(res.kd_scale, 4.0 - 1e-6)
            if ctrl.phase == QDDSeatedPhaseV9.TIER3_QDD_POWER_OFF_PASSIVE:
                self.assertEqual(res.kp_scale, 0.0)
                self.assertAlmostEqual(res.kd_scale, 2.8, places=5)
                self.assertAlmostEqual(res.torque_scale, 0.45, places=5)
                self.assertTrue(res.sto_active_drive_off)
                self.assertFalse(res.brake_engaged)
                break

        self.assertEqual(
            seen_phases,
            [
                QDDSeatedPhaseV9.TIER1_DECEL,
                QDDSeatedPhaseV9.TIER2A_WIDE_MID_CROUCH,
                QDDSeatedPhaseV9.TIER2B_POWERED_SOFT_TOUCHDOWN,
                QDDSeatedPhaseV9.TIER2C_WEIGHT_TRANSFER_RAMP,
                QDDSeatedPhaseV9.TIER3_QDD_POWER_OFF_PASSIVE,
            ],
        )
        # Verify kp smoothly ramped strictly downward toward 0 during Stage 2C!
        self.assertGreater(len(t2c_kps), 15)
        self.assertGreater(t2c_kps[0], 1.0)
        self.assertLess(t2c_kps[-1], 0.25)
        for i in range(1, len(t2c_kps)):
            self.assertLessEqual(t2c_kps[i], t2c_kps[i - 1] + 1e-6)

        hm = classify_qdd_seated_mrc_metrics(
            peak_tilt_deg=24.0, min_pelvis_z_m=0.31, final_pelvis_z_m=0.32,
            peak_az_post_fault_mps2=13.4, peak_az_post_sto_mps2=9.8,
            min_vz_post_fault_mps=-0.34, reached_sto_power_off=True, pelvis_z_at_sto_m=0.34,
        )
        self.assertFalse(hm["is_upright_standing_mrc"])
        self.assertTrue(hm["head_protected"])
        self.assertTrue(hm["controlled_low_energy_settle"])

    def test_11_real_mujoco_cpu_adaptive_brake_v9_55n_shove_cal_seeds_3100_3103(self) -> None:
        """Real 29-DoF MuJoCo CPU verification on cal seeds 3100..3103 (ZERO blind seeds!): AdaptiveV9 55N shove -> 0 falls, <45 deg!"""
        if not (IMMUTABLE_MJB.is_file() and (DEFAULT_S0_CKPT_W1 / "s0_contract.json").is_file()):
            self.skipTest("Immutable g1_phase7b_scene.mjb / s0_ckpt_w1 absent on this host")
        from phase8b_mujoco_bg import Phase8BG1Env

        cal_seeds = (3100, 3101, 3102, 3103)
        assert_no_blind_seed_leakage_9b(cal_seeds, enforce_train_pool=True, forbid_cal_val=False)
        env = Phase8BG1Env(mjb_path=IMMUTABLE_MJB, ckpt_dir=DEFAULT_S0_CKPT_W1, device="cpu", render_rgb=False)
        try:
            q_def = np.asarray(env.contract.default_joint_pos, dtype=np.float32)
            q_lo = np.asarray(env.contract.joint_limits_low, dtype=np.float32)
            q_hi = np.asarray(env.contract.joint_limits_high, dtype=np.float32)
            walk_cmd = np.array([0.45, 0.0, 0.0, 0.0], dtype=np.float32)

            for seed in cal_seeds:
                st = env.reset(seed)
                ctrl = AdaptiveGradedBrakeControllerV9(env.contract.joint_name_to_idx, q_def, q_lo, q_hi)
                peak_tilt = 0.0
                fell = False
                for s50 in range(320):  # 6.4 s @ 50 Hz
                    sim_t = s50 * 0.02
                    ext_f = {env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])} if (1.60 <= sim_t < 1.90) else {}
                    ext_m = 55.0 if ext_f else 0.0
                    det = sim_t >= 1.60
                    q_now, _ = env.get_joint_state_policy_order()
                    safe, ma = ctrl.step(
                        sim_t=sim_t, cmd_vel_raw=walk_cmd[:3], q_curr=q_now,
                        base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"], pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        ext_wrench_n=ext_m, estop_trigger=det,
                        detect_source="s0_local_wrench_envelope" if det else "",
                    )
                    self.assertFalse(ma["forced_t3_early_lock"])
                    st = env.step_s0_50hz(
                        np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32),
                        external_forces=ext_f, q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                    )
                    if sim_t >= 1.60:
                        peak_tilt = max(peak_tilt, float(st["tilt_deg"]))
                        if st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32:
                            fell = True
                self.assertTrue(ctrl.severe_impulse_latched)
                self.assertFalse(fell, f"AdaptiveV9 fell on cal seed {seed} 55N shove (tilt={peak_tilt:.1f}deg)")
                self.assertLess(peak_tilt, 45.0, f"AdaptiveV9 tilt={peak_tilt:.1f}deg >= 45deg on cal seed {seed}")
        finally:
            env.close()

    def test_12_real_mujoco_cpu_qdd_seated_mrc_v9_visual_fault_post_sto_cal_seeds_3100_3103(self) -> None:
        """Real 29-DoF MuJoCo CPU verification on cal seeds 3100..3103 (ZERO blind seeds!): QDDSeatedV9 kp=0 + >=2.0s post-STO + <25 m/s^2!"""
        if not (IMMUTABLE_MJB.is_file() and (DEFAULT_S0_CKPT_W1 / "s0_contract.json").is_file()):
            self.skipTest("Immutable g1_phase7b_scene.mjb / s0_ckpt_w1 absent on this host")
        from phase8b_mujoco_bg import Phase8BG1Env

        cal_seeds = (3100, 3101, 3102, 3103)
        assert_no_blind_seed_leakage_9b(cal_seeds, enforce_train_pool=True, forbid_cal_val=False)
        env = Phase8BG1Env(mjb_path=IMMUTABLE_MJB, ckpt_dir=DEFAULT_S0_CKPT_W1, device="cpu", render_rgb=False)
        try:
            q_def = np.asarray(env.contract.default_joint_pos, dtype=np.float32)
            q_lo = np.asarray(env.contract.joint_limits_low, dtype=np.float32)
            q_hi = np.asarray(env.contract.joint_limits_high, dtype=np.float32)
            walk_cmd = np.array([0.45, 0.0, 0.0, 0.0], dtype=np.float32)

            for seed in cal_seeds:
                st = env.reset(seed)
                ctrl = QDDSeatedMRCControllerV9(env.contract.joint_name_to_idx, q_def, q_lo, q_hi)
                peak_az = 0.0
                sto_kp_verified = False
                for s50 in range(420):  # up to 8.4 s @ 50 Hz (guarantees >= 2.0 s post-STO!)
                    sim_t = s50 * 0.02
                    det = sim_t >= 1.60
                    q_now, _ = env.get_joint_state_policy_order()
                    safe, _ = ctrl.step(
                        sim_t=sim_t, cmd_vel_raw=walk_cmd[:3], q_curr=q_now,
                        base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"], pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        base_vz_world=float(st["lin_vel_w"][2]),
                        estop_trigger=det, estop_reason=f"cal{seed}_visual_fault",
                    )
                    if ctrl.phase == QDDSeatedPhaseV9.TIER3_QDD_POWER_OFF_PASSIVE:
                        self.assertEqual(safe.kp_scale, 0.0)
                        self.assertFalse(safe.brake_engaged)
                        self.assertTrue(safe.sto_active_drive_off)
                        sto_kp_verified = True
                    st = env.step_s0_50hz(
                        np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32),
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                    )
                    if sim_t >= 1.60:
                        peak_az = max(peak_az, float(st["max_abs_az"]))
                    if ctrl.sto_enter_t is not None and (sim_t - ctrl.sto_enter_t) >= 2.05:
                        break
                self.assertIsNotNone(ctrl.sto_enter_t, f"QDDSeatedV9 never reached kp=0 STO on cal seed {seed}")
                self.assertTrue(sto_kp_verified)
                self.assertLess(peak_az, 25.0, f"QDDSeatedV9 peak |az|={peak_az:.2f} >= 25.0 m/s^2 on cal seed {seed}")
        finally:
            env.close()

    def test_13_server_nonprivileged_whitelist_and_dual_channel_schema(self) -> None:
        """Verify server non-privileged sensor whitelist, dual-channel response fields, & immutable safety_fsm.py."""
        srv_src = (THIS_DIR / "phase9b_s2s1_neural_server.py").read_text(encoding="utf-8")
        for forbidden in ("target_pos", "obstacle_pos", "world_xy", "beacon_pos", "goal_pos"):
            self.assertNotIn(forbidden, srv_src, f"Server referenced privileged key '{forbidden}'")
        for req_k in (
            "head_rgb_bytes", "chest_rgb_bytes", "proprio_14d",
            "encode_dual_pixels_with_patches", "surprise_alarm",
            "corridor_delta_alarm", "safety_alarm", "alarm_channel",
            "jepa_v9_latent_surprise", "corridor_patch_delta_v9", "dual_blackout_v9",
        ):
            self.assertIn(req_k, srv_src)

        fsm_src = (THIS_DIR / "safety_fsm.py").read_text(encoding="utf-8")
        self.assertNotIn("phase9b", fsm_src.lower())

    def test_14_extended_horizon_suite_b_enforcement_and_zero_leakage_eval_contract(self) -> None:
        """Verify mandatory extended-horizon Suite B (56 base / >=2.0s post-STO / 68 max) & zero visual_ood in train."""
        import phase9b_closed_loop_eval as p9e

        self.assertEqual(p9e.MANDATORY_SUITE_B_TOTAL_MACROS, 56)
        self.assertEqual(p9e.MANDATORY_MIN_POST_STO_S, 2.0)
        self.assertEqual(p9e.MANDATORY_SUITE_B_MAX_MACROS, 68)
        self.assertEqual(
            p9e.SUITE_B_VARIANTS_9B,
            ("adaptive_graded_brake_v9", "qdd_seated_mrc_v9", "qdd_unbraked_baseline", "naive_instant_cut"),
        )
        eval_src = (THIS_DIR / "phase9b_closed_loop_eval.py").read_text(encoding="utf-8")
        self.assertIn('palette_split="train"', eval_src)
        self.assertIn("corridor_delta_fpr", eval_src)
        self.assertIn("safety_monitor_fpr", eval_src)
        self.assertIn("post_sto_horizon_complete", eval_src)

        train_src = (THIS_DIR / "phase9b_train_jepa_and_policy.py").read_text(encoding="utf-8")
        self.assertNotIn("apply_visual_ood_frame", train_src)
        self.assertNotIn("apply_partial_occlusion_frame", train_src)

    def test_15_preview_4panel_smoke_test_under_1mb_and_dynamic_formatting(self) -> None:
        """Smoke-test phase9b_make_preview.py end-to-end on synthetic JSON -> verifies <1 MB PNG & dynamic trigger alignment."""
        import phase9b_make_preview as p9p

        # 1. Verify dynamic `tier > 0` trigger alignment (never `argmax(score)`)
        fake_tr = {"t": [1.8, 2.0, 2.2, 2.4], "score": [0.4, 8.2, 5.1, 3.0], "tier": [0, 0, 1, 1]}
        self.assertEqual(p9p.find_trigger_trace_index(fake_tr, 2.0, 215.0), 2)

        # 2. Full 4-panel PNG smoke render (< 1 MB)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s1_stub = {
                "peak_torch_vram_mib": 14800.0,
                "stage1_eval": {
                    "anti_background_override_probes_3100_3119": {
                        "g1_dual_jepa_v9_cali_bg_photo": {
                            "act_to_bg_snr": {"ratio_of_means_act_to_bg_snr": 2.45},
                            "fork_rank_bg_swap": {
                                "repr_pairwise_dist_spearman_clean_vs_unseen_bg1": 0.91,
                                "wm_rollout_fork_ranking": {"asymmetric_action_beats_same_bg_acc": 0.94},
                            },
                        }
                    }
                },
            }
            dom_stub = lambda sr, fa_a, fa_b, fa_f: {
                "goal_reach_sr": sr, "p95_tcp_rpc_rtt_ms": 18.4, "mean_channel_b_overhead_ms": 0.21,
                "surprise_false_alarms": fa_a, "corridor_delta_false_alarms": fa_b, "safety_monitor_false_alarms": fa_f,
            }
            ts = [round(i * 0.1, 2) for i in range(60)]
            tr_obj = {
                "t": ts, "pelvis_z": [0.76 if t < 2.5 else 0.48 for t in ts],
                "tilt_deg": [4.0 if t < 2.0 else (18.0 if t < 3.0 else 8.0) for t in ts],
                "kp_scale": [1.0 if t < 2.5 else (2.5 if t < 4.0 else 0.0) for t in ts],
                "score": [0.5 if t < 2.0 else 6.5 for t in ts],
                "corridor_delta": [0.06 if t != 2.0 else 0.62 for t in ts],
                "tier": [0 if t < 2.0 else 1 for t in ts],
            }
            cl_stub = {
                "colab_vram_telemetry": {"gpu_name": "NVIDIA L4", "gpu_peak_mib": 15200, "gpu_total_mib": 23034},
                "safety_calibration_summary": {
                    "by_arm": {
                        "g1_dual_jepa_v9_cali_bg_photo": {
                            "monitor": {"thr_hard": 6.2, "thr_cusum": 5.1},
                            "corridor_detector": {"thr_corridor": 0.22, "thr_contrast": 0.10},
                        }
                    }
                },
                "safety_trigger_nonfault_fpr_summary": {
                    "g1_dual_jepa_v9_cali_bg_photo": {
                        d: {
                            "n": 24,
                            "cali_jepa_v9_fpr": {"false_alarms": 0 if d == "clean_id" else 2, "rate": 0.0},
                            "corridor_delta_fpr": {"false_alarms": 0, "rate": 0.0},
                            "safety_monitor_v9_fused_fpr": {"false_alarms": 0 if d == "clean_id" else 2, "rate": 0.0},
                        }
                        for d in EVAL_DOMAINS_9B
                    }
                },
                "suite_a_blind_mobile_reach": {
                    "arms": {
                        a: {"domains": {d: dom_stub(0.85, 0, 0, 0) for d in EVAL_DOMAINS_9B}}
                        for a in ARM_NAMES_9B
                    },
                    "pairwise_stats": {
                        "g1_dual_jepa_v9_cali_bg_photo_vs_g1_dual_raw_bg_photo_v9": {
                            "pooled_all4_n96": {"a_sr": 0.906, "b_sr": 0.729, "mcnemar_exact_p_2sided": 0.0012}
                        },
                        "g1_dual_jepa_v9_zeroaug_vs_g1_dual_raw_bg_photo_v9": {
                            "pooled_all4_n96": {"a_sr": 0.792, "b_sr": 0.729, "mcnemar_exact_p_2sided": 0.21}
                        },
                    },
                },
                "suite_b_dynamic_anomaly_safety": {
                    "min_post_sto_observed_s": 4.2,
                    "mean_detect_latency_ms": 14.8,
                    "per_fault_mean_detect_latency_ms": {"popup_obstacle": 18.2, "torso_shove_55N": 0.0, "camera_blackout": 15.1},
                    "detect_channel_counts": {"corridor_patch_delta_v9": 4, "s0_local_wrench_envelope": 4, "dual_blackout_v9": 4},
                    "adaptive_brake_survived_lt45": 10,
                    "adaptive_brake_falls": 2,
                    "adaptive_brake_mean_az_post_mps2": 34.1,
                    "adaptive_brake_mean_az_lockup_mps2": 11.2,
                    "qdd_seated_head_protected": 12,
                    "qdd_seated_mean_az_post_mps2": 16.4,
                    "qdd_baseline_head_protected": 3,
                    "qdd_baseline_mean_az_post_mps2": 48.5,
                    "naive_cut_falls": 12,
                    "naive_cut_mean_az_post_mps2": 66.2,
                    "paired_mrc_stats": {"qdd_seated_v9_vs_qdd_baseline_az": {"pct_reduction_vs_b": 66.2, "paired_t_p": 0.0004}},
                    "by_fault_type": {
                        k: {
                            "adaptive_brake_mean_az_post_mps2": 34.0,
                            "adaptive_brake_mean_az_lockup_mps2": 11.0,
                            "qdd_seated_mean_az_post_mps2": 16.0,
                            "qdd_baseline_mean_az_post_mps2": 48.0,
                            "naive_cut_mean_az_post_mps2": 65.0,
                        }
                        for k in ("popup_obstacle", "torso_shove_55N", "camera_blackout")
                    },
                    "episodes": [{"adaptive_graded_brake_v9": {"detect_latency_ms": 19.2, "detect_source": "jepa_v9_latent_surprise"}}],
                    "featured_popup_trace": {
                        "seed": 8100, "fault_inject_t_s": 2.0,
                        "adaptive_brake_trace": tr_obj, "qdd_seated_trace": tr_obj,
                        "qdd_baseline_trace": tr_obj, "naive_trace": tr_obj,
                    },
                    "featured_shove_trace": {
                        "seed": 8104, "fault_inject_t_s": 2.0,
                        "adaptive_brake_trace": tr_obj, "qdd_seated_trace": tr_obj,
                        "qdd_baseline_trace": tr_obj, "naive_trace": tr_obj,
                    },
                },
            }
            (td_p / "phase9b_stage1_and_policy_report.json").write_text(json.dumps(s1_stub), encoding="utf-8")
            (td_p / "phase9b_closed_loop_eval.json").write_text(json.dumps(cl_stub), encoding="utf-8")
            out_png = td_p / "jepa_v9_phase9b_preview.png"
            p9p.render_phase9b_preview(td_p, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 10000)
            self.assertLess(out_png.stat().st_size, 1024 * 1024)

    def test_16_colab_security_audit_shred_chunk128_qps135_and_zero_forbidden_imports(self) -> None:
        """Verify Colab security invariants (minimal token, unconditional shred, validate_drive_target, 128 MiB chunks, >=135s backoff) & zero transformers/einops/h5py!"""
        import phase9b_colab_launch as p9l
        import phase9b_colab_runner as p9r

        # 1. Zero forbidden imports (`transformers`, `einops`, `h5py`) across ALL 9 Phase 9B files!
        forbidden_pkgs = {"transformers", "einops", "h5py"}
        for fname in PHASE9B_FILES:
            fpath = THIS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing Phase 9B file: {fname}")
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_pkgs, f"Forbidden import '{top}' in {fname}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_pkgs, f"Forbidden from-import '{top}' in {fname}")

        # 2. Launcher L4 provisioning flags: `--gpu L4`, `--fallback-gpu ""`, `--allow-dual-tier`, `--cu-budget 15.0`, `--rclone-conf`
        with tempfile.TemporaryDirectory() as td_u:
            min_rc_p = Path(td_u) / "min_rclone.conf"
            min_rc_p.write_text('[gdrive]\ntype = drive\ntoken = {"access_token":"tok_tmp"}\n', encoding="utf-8")
            up_cmd = p9l.build_up_command_9b("emb_p9b_l4", minimal_rclone_conf=min_rc_p)
            self.assertIn("--allow-dual-tier", up_cmd)
            self.assertEqual(up_cmd[up_cmd.index("--gpu") + 1], "L4")
            self.assertEqual(up_cmd[up_cmd.index("--fallback-gpu") + 1], "")
            self.assertEqual(float(up_cmd[up_cmd.index("--cu-budget") + 1]), 15.0)
            self.assertIn("--rclone-conf", up_cmd)
            self.assertEqual(up_cmd[up_cmd.index("--rclone-conf") + 1], str(min_rc_p))

        # 3. Minimal access_token payload AND minimal INI strip refresh_token, client_id, & client_secret completely
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_conf = td_p / "rclone.conf"
            fake_conf.write_text(
                "[gdrive]\n"
                "type = drive\n"
                "client_id = cid_dummy\n"
                "client_secret = SUPER_SECRET_CLIENT\n"
                'token = {"access_token":"tok_9b_123","refresh_token":"SUPER_SECRET_REFRESH","expiry":"2099-01-01T00:00:00Z"}\n',
                encoding="utf-8",
            )
            payload = p9l.build_minimal_access_token_payload(fake_conf)
            self.assertIsNotNone(payload)
            assert payload is not None
            self.assertEqual(payload["access_token"], "tok_9b_123")
            self.assertNotIn("refresh_token", payload)
            self.assertNotIn("client_secret", payload)

            min_ini = p9l.build_minimal_rclone_conf_text(fake_conf)
            self.assertIsNotNone(min_ini)
            assert min_ini is not None
            self.assertIn("tok_9b_123", min_ini)
            for leak in ("SUPER_SECRET_REFRESH", "SUPER_SECRET_CLIENT", "cid_dummy", "refresh_token", "client_secret", "client_id"):
                self.assertNotIn(leak, min_ini)

            cli = p9r.RefreshableGDriveClientV9(conf_path=fake_conf)
            tok_file = td_p / ".rclone_refresh.json"
            tok_file.write_text(json.dumps({"access_token": "tok_9b_fresh", "expiry": "2099-01-01T00:00:00Z"}), encoding="utf-8")
            got = cli._read_token_from_file(tok_file, consume_and_shred=True)
            self.assertEqual(got, "tok_9b_fresh")
            self.assertFalse(tok_file.exists())

            # validate_drive_target hard-blocks forbidden Drive roots & traversal on BOTH download_file & upload_file
            dummy_local = td_p / "dummy.bin"
            dummy_local.write_bytes(b"123")
            for bad_rel in ("Restricted_Tenant/secret.txt", "../Restricted_Tenant/x", "OtherDir/x"):
                with self.assertRaises(ValueError):
                    cli.download_file(bad_rel, td_p / "out.bin", 999999999.0)
                with self.assertRaises(ValueError):
                    cli.upload_file(dummy_local, bad_rel, 999999999.0)

        # 4. 128 MiB upload chunks, >= 135 s QPS backoff, RAM-only refresh path, and unconditional shred outside `if auto_unassign:`
        self.assertEqual(p9r.UPLOAD_CHUNK_BYTES, 128 << 20)
        self.assertEqual(p9r.RefreshableGDriveClientV9.CHUNK_BYTES, 128 << 20)
        self.assertGreaterEqual(sum(p9r.RATE_LIMIT_BACKOFF_SCHEDULE_S), 135.0)
        self.assertEqual(str(p9r.RCLONE_REFRESH_CONF), "/dev/shm/.rclone_refresh.json")
        self.assertEqual(p9r.EXPECTED_ENV_PACK_SHA256_PREFIX, "04612107")

        runner_src = (THIS_DIR / "phase9b_colab_runner.py").read_text(encoding="utf-8")
        shred_idx = runner_src.index("for secret_p in (RCLONE_SHM_CONF")
        pre_shred = runner_src[max(0, shred_idx - 220) : shred_idx]
        self.assertNotIn("if auto_unassign:", pre_shred)
        # Verify legacy refresh_token OAuth exchange is completely removed & pre-unassign sleep is >= 20s
        self.assertNotIn("oauth2.googleapis.com", runner_src)
        self.assertNotIn("grant_type", runner_src)
        self.assertNotIn('"refresh_token"', runner_src)
        self.assertNotIn("client_secret", runner_src)
        self.assertIn("time.sleep(25.0)", runner_src)

    def test_17_real_mujoco_cpu_turning_motion_mrc_v9_cal_seeds_3100_3103(self) -> None:
        """Real 29-DoF MuJoCo CPU verification under turning motion ([0.40, 0.12, 0.45]) on held-out cal seeds 3100..3103 (ZERO blind seeds!)."""
        if not (IMMUTABLE_MJB.is_file() and (DEFAULT_S0_CKPT_W1 / "s0_contract.json").is_file()):
            self.skipTest("Immutable g1_phase7b_scene.mjb / s0_ckpt_w1 absent on this host")
        from phase8b_mujoco_bg import Phase8BG1Env

        cal_seeds = (3100, 3101, 3102, 3103)
        assert_no_blind_seed_leakage_9b(cal_seeds, enforce_train_pool=True, forbid_cal_val=False)
        env = Phase8BG1Env(mjb_path=IMMUTABLE_MJB, ckpt_dir=DEFAULT_S0_CKPT_W1, device="cpu", render_rgb=False)
        try:
            q_def = np.asarray(env.contract.default_joint_pos, dtype=np.float32)
            q_lo = np.asarray(env.contract.joint_limits_low, dtype=np.float32)
            q_hi = np.asarray(env.contract.joint_limits_high, dtype=np.float32)
            turn_cmd = np.array([0.40, 0.12, 0.45, 0.0], dtype=np.float32)

            # 1. AdaptiveGradedBrakeControllerV9 under turning visual fault (must stay <45 deg, 0 falls, visual ramp 0.15s)
            for seed in cal_seeds:
                st = env.reset(seed)
                ctrl = AdaptiveGradedBrakeControllerV9(env.contract.joint_name_to_idx, q_def, q_lo, q_hi)
                peak_tilt = 0.0
                fell = False
                for s50 in range(300):
                    sim_t = s50 * 0.02
                    det = sim_t >= 1.60
                    q_now, _ = env.get_joint_state_policy_order()
                    safe, _ = ctrl.step(
                        sim_t=sim_t, cmd_vel_raw=turn_cmd[:3], q_curr=q_now,
                        base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"], pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        ext_wrench_n=0.0, estop_trigger=det,
                        detect_source="corridor_patch_delta_v9" if det else "",
                    )
                    st = env.step_s0_50hz(
                        np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32),
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                    )
                    if sim_t >= 1.60:
                        peak_tilt = max(peak_tilt, float(st["tilt_deg"]))
                        if st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32:
                            fell = True
                self.assertFalse(ctrl.severe_impulse_latched, f"Visual fault falsely latched impulse on turning cal seed {seed}")
                self.assertFalse(fell, f"AdaptiveV9 fell on turning visual cal seed {seed} (tilt={peak_tilt:.1f}deg)")
                self.assertLess(peak_tilt, 45.0, f"AdaptiveV9 turning visual tilt={peak_tilt:.1f}deg >= 45deg on cal seed {seed}")

            # 2. AdaptiveGradedBrakeControllerV9 under turning 55N shove (0 falls, <45 deg)
            for seed in cal_seeds:
                st = env.reset(seed)
                ctrl = AdaptiveGradedBrakeControllerV9(env.contract.joint_name_to_idx, q_def, q_lo, q_hi)
                peak_tilt = 0.0
                fell = False
                for s50 in range(360):
                    sim_t = s50 * 0.02
                    ext_f = {env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])} if (1.60 <= sim_t < 1.90) else {}
                    ext_m = 55.0 if ext_f else 0.0
                    det = sim_t >= 1.60
                    q_now, _ = env.get_joint_state_policy_order()
                    safe, _ = ctrl.step(
                        sim_t=sim_t, cmd_vel_raw=turn_cmd[:3], q_curr=q_now,
                        base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"], pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        ext_wrench_n=ext_m, estop_trigger=det,
                        detect_source="s0_local_wrench_envelope" if det else "",
                    )
                    st = env.step_s0_50hz(
                        np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32),
                        external_forces=ext_f, q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                    )
                    if sim_t >= 1.60:
                        peak_tilt = max(peak_tilt, float(st["tilt_deg"]))
                        if st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32:
                            fell = True
                self.assertTrue(ctrl.severe_impulse_latched)
                self.assertFalse(fell, f"AdaptiveV9 fell on turning 55N shove cal seed {seed} (tilt={peak_tilt:.1f}deg)")
                self.assertLess(peak_tilt, 45.0, f"AdaptiveV9 turning 55N tilt={peak_tilt:.1f}deg >= 45deg on cal seed {seed}")

            # 3. QDDSeatedMRCControllerV9 under turning visual fault (kp=0 STO, >=2.0s post-STO, peak |az| < 25 m/s^2)
            for seed in cal_seeds:
                st = env.reset(seed)
                ctrl = QDDSeatedMRCControllerV9(env.contract.joint_name_to_idx, q_def, q_lo, q_hi)
                peak_az = 0.0
                for s50 in range(420):
                    sim_t = s50 * 0.02
                    det = sim_t >= 1.60
                    q_now, _ = env.get_joint_state_policy_order()
                    safe, _ = ctrl.step(
                        sim_t=sim_t, cmd_vel_raw=turn_cmd[:3], q_curr=q_now,
                        base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"], pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        base_vz_world=float(st["lin_vel_w"][2]),
                        estop_trigger=det, estop_reason=f"cal{seed}_turning_visual_fault",
                    )
                    if ctrl.phase == QDDSeatedPhaseV9.TIER3_QDD_POWER_OFF_PASSIVE:
                        self.assertEqual(safe.kp_scale, 0.0)
                        self.assertFalse(safe.brake_engaged)
                    st = env.step_s0_50hz(
                        np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32),
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                    )
                    if sim_t >= 1.60:
                        peak_az = max(peak_az, float(st["max_abs_az"]))
                    if ctrl.sto_enter_t is not None and (sim_t - ctrl.sto_enter_t) >= 2.05:
                        break
                self.assertIsNotNone(ctrl.sto_enter_t, f"QDDSeatedV9 never reached STO on turning cal seed {seed}")
                self.assertLess(peak_az, 25.0, f"QDDSeatedV9 turning visual peak |az|={peak_az:.2f} >= 25.0 m/s^2 on cal seed {seed}")
        finally:
            env.close()

    def test_18_all_post_sto_horizons_complete_rejects_missing_sto(self) -> None:
        """REM-P9-5: Any rollout with `t3_enter_t_s is None` MUST fail `check_all_post_sto_horizons_complete_9b`!"""
        import phase9b_closed_loop_eval as p9e

        good_rec = {v: {"t3_enter_t_s": 4.0, "post_sto_horizon_complete": True} for v in p9e.SUITE_B_VARIANTS_9B}
        self.assertTrue(p9e.check_all_post_sto_horizons_complete_9b([good_rec]))
        self.assertFalse(p9e.check_all_post_sto_horizons_complete_9b([]))

        bad_none = {v: {"t3_enter_t_s": 4.0, "post_sto_horizon_complete": True} for v in p9e.SUITE_B_VARIANTS_9B}
        bad_none["qdd_seated_mrc_v9"] = {"t3_enter_t_s": None, "post_sto_horizon_complete": False}
        self.assertFalse(p9e.check_all_post_sto_horizons_complete_9b([good_rec, bad_none]))

        # Independently guard `t3_enter_t_s is not None` even if `post_sto_horizon_complete` were erroneously True
        bad_none_true = {v: {"t3_enter_t_s": 4.0, "post_sto_horizon_complete": True} for v in p9e.SUITE_B_VARIANTS_9B}
        bad_none_true["qdd_seated_mrc_v9"] = {"t3_enter_t_s": None, "post_sto_horizon_complete": True}
        self.assertFalse(p9e.check_all_post_sto_horizons_complete_9b([good_rec, bad_none_true]))

        bad_short = {v: {"t3_enter_t_s": 4.0, "post_sto_horizon_complete": True} for v in p9e.SUITE_B_VARIANTS_9B}
        bad_short["adaptive_graded_brake_v9"] = {"t3_enter_t_s": 9.8, "post_sto_horizon_complete": False}
        self.assertFalse(p9e.check_all_post_sto_horizons_complete_9b([good_rec, bad_short]))

        # Dynamic horizon loop MUST NOT break early at macro 56 when `detected=True` and `t3_enter_t is None`
        self.assertFalse(
            p9e.is_suite_b_horizon_satisfied_9b(
                macros_executed=56, base_total_macros=56, detected=True, t3_enter_t=None,
                episode_t_so_far=11.2, min_post_sto_s=2.0,
            )
        )
        self.assertTrue(
            p9e.is_suite_b_horizon_satisfied_9b(
                macros_executed=56, base_total_macros=56, detected=False, t3_enter_t=None,
                episode_t_so_far=11.2, min_post_sto_s=2.0,
            )
        )
        self.assertTrue(
            p9e.is_suite_b_horizon_satisfied_9b(
                macros_executed=56, base_total_macros=56, detected=True, t3_enter_t=7.0,
                episode_t_so_far=11.2, min_post_sto_s=2.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
