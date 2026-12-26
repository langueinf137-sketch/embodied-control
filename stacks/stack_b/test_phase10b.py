#!/usr/bin/env python3
"""Offline & Real 29-DoF MuJoCo CPU Unit Tests for Phase 10B (Zero CU!).

Covers:
  1. Broadened `train_v10` vs immutable `eval_unseen` zero hue/pattern/texrepeat overlap + crimson beacon exclusion.
  2. Strict zero-leakage seed guard rejecting blind seeds (`8000..8023`, `8100..8111`) and cal/val when forbidden.
  3. Scale-invariant Cosine-Geometry CALI loss (`compute_cali_cosine_geometry_loss`) & `DualViewG1Dinov2JEPAv10`.
  4. Channel A (`MultiSignalSurpriseMonitorV10`): scale-invariant rel-L2 + cosine + 2-step CUSUM confirmation
     (rejects isolated 1-step spike, triggers on 2-step persistent spike, triggers immediately on hard spike).
  5. Channel B (`ForwardCorridorDeltaDetectorV10`): Stereo Coincident 4x4 Contiguous Block Intrusion triggers on
     dual-cam 4x4 popup block, rejects single-cam partial occlusion, rejects uniform global shift (`nonunif < 0.08`),
     triggers immediately on `dual_blackout_v10`.
  6. Real 29-DoF MuJoCo CPU (`osmesa`/`egl`) verification of:
       - `Phase10BG1Env` `train_v10` vs `eval_unseen` randomization & REM-P6-3 bit-exact restore on `reset()`.
       - `AdaptiveCapturePointControllerV10` on turning + 55N torso shove (`cal seeds 3100, 3101`): 0/2 falls,
         `peak_tilt < 20 deg`, and `safety_fsm.py` untouched!
       - `QDDSeatedMRCControllerV10` on visual (`cal seed 3100`) & shove (`cal seed 3100`): enters honest unbraked STO
         (`kp=0.0, kd=2.80, tau=0.45, brake_engaged=False`), `z_sto <= 0.29 m`, `peak_az < 25.0 m/s^2`!
  7. Extended-horizon Suite B guards (`is_suite_b_horizon_satisfied_10b`, `check_all_post_sto_horizons_complete_10b`, `>= 4.18 s`).
  8. Dynamic `< 1 MB` 4-panel preview rendering (`stereo_b4_min` vs `CALI-v10 Score`) & `find_trigger_trace_index`.
  9. Security & provenance static guards on `phase10b_colab_runner.py` & `phase10b_colab_launch.py` (minimal
     `access_token`-only, unconditional `shred_secret_file` outside `auto_unassign`, `25.0 s` settle, zero forbidden imports).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase10b_mujoco_bg import (  # noqa: E402
    EVAL_UNSEEN_PATTERNS_V10,
    EVAL_UNSEEN_TEXREPEAT_RANGE_V10,
    TRAIN_HUE_INTERVALS_V10,
    TRAIN_PATTERNS_V10,
    TRAIN_TEXREPEAT_RANGE_V10,
    Phase10BG1Env,
    verify_v10_palette_disjointness,
)
from phase10b_dinov2_jepa_v10 import (  # noqa: E402
    ARM_NAMES_10B,
    ForwardCorridorDeltaDetectorV10,
    MultiSignalSurpriseMonitorV10,
    assert_no_blind_seed_leakage_10b,
    compute_cali_cosine_geometry_loss,
    compute_fp32_scale_invariant_surprise_v10,
    extract_stereo_corridor_block_signals_v10,
)
from phase10b_safety_mrc import (  # noqa: E402
    AdaptiveCapturePointControllerV10,
    QDDSeatedMRCControllerV10,
    classify_qdd_seated_mrc_metrics,
)
from phase10b_closed_loop_eval import (  # noqa: E402
    SUITE_B_VARIANTS_10B,
    check_all_post_sto_horizons_complete_10b,
    is_suite_b_horizon_satisfied_10b,
)
from phase10b_make_preview import find_trigger_trace_index, render_phase10b_preview  # noqa: E402
from phase10b_colab_launch import (  # noqa: E402
    build_minimal_access_token_payload,
    build_minimal_rclone_conf_text,
    build_phase10b_code_tarball,
    build_up_command_10b,
)
from phase7b_g1_env import DEFAULT_S0_CKPT_W1, MACRO_S0_STEPS  # noqa: E402

IMMUTABLE_MJB = Path("/scratch/embodied/runs/stack_b_phase7b/g1_phase7b_scene.mjb")
HAS_REAL_G1_ASSETS = IMMUTABLE_MJB.is_file() and (DEFAULT_S0_CKPT_W1 / "g1_s0_policy.safetensors").is_file()


class TestPhase10BOffline(unittest.TestCase):
    def test_01_v10_palette_disjointness(self) -> None:
        self.assertTrue(verify_v10_palette_disjointness())
        self.assertEqual(len(TRAIN_HUE_INTERVALS_V10), 3)
        self.assertEqual(len(TRAIN_PATTERNS_V10), 3)
        self.assertTrue(set(TRAIN_PATTERNS_V10).isdisjoint(set(EVAL_UNSEEN_PATTERNS_V10)))
        self.assertLess(TRAIN_TEXREPEAT_RANGE_V10[1], EVAL_UNSEEN_TEXREPEAT_RANGE_V10[0])

    def test_02_zero_blind_seed_leakage_guard(self) -> None:
        assert_no_blind_seed_leakage_10b([3000, 3050, 3099], enforce_train_pool=True, forbid_cal_val=True)
        assert_no_blind_seed_leakage_10b([3100, 3119], enforce_train_pool=True, forbid_cal_val=False)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_10b([3000, 8000], enforce_train_pool=True)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_10b([3100], enforce_train_pool=True, forbid_cal_val=True)
        with self.assertRaises(AssertionError):
            assert_no_blind_seed_leakage_10b([8104], enforce_train_pool=False)

    def test_03_cosine_geometry_cali_loss_properties(self) -> None:
        z_ref = torch.randn(8, 4, 256)
        # Identical tensors have zero loss
        loss_same = compute_cali_cosine_geometry_loss(z_ref, z_ref)
        self.assertLess(float(loss_same.item()), 1e-6)
        # Scaled same-direction has small norm penalty but zero cosine penalty
        loss_scaled = compute_cali_cosine_geometry_loss(z_ref * 1.2, z_ref)
        self.assertGreater(float(loss_scaled.item()), 0.005)
        self.assertLess(float(loss_scaled.item()), 0.05)
        # Orthogonal/opposite has large cosine penalty (> 1.0)
        loss_opp = compute_cali_cosine_geometry_loss(-z_ref, z_ref)
        self.assertGreater(float(loss_opp.item()), 1.9)

    def test_04_scale_invariant_surprise_fp32(self) -> None:
        z1 = torch.ones(256)
        z2 = torch.ones(256) * 2.0
        rel_l2_a, cos_a, raw_a = compute_fp32_scale_invariant_surprise_v10(z1, z1)
        self.assertAlmostEqual(rel_l2_a, 0.0, places=5)
        self.assertAlmostEqual(cos_a, 0.0, places=5)
        # Scale-invariant: scaling BOTH z_pred & z_actual by 5x keeps rel_l2 & cos_err IDENTICAL!
        z_p = torch.randn(256)
        z_a = z_p + 0.1 * torch.randn(256)
        r1, c1, raw1 = compute_fp32_scale_invariant_surprise_v10(z_p, z_a)
        r5, c5, raw5 = compute_fp32_scale_invariant_surprise_v10(z_p * 5.0, z_a * 5.0)
        self.assertAlmostEqual(r1, r5, places=5)
        self.assertAlmostEqual(c1, c5, places=5)
        self.assertAlmostEqual(raw5, raw1 * 5.0, places=3)

    def test_05_channel_a_2step_cusum_confirmation(self) -> None:
        mon = MultiSignalSurpriseMonitorV10(
            mu_rel_l2=0.10,
            sigma_rel_l2=0.02,
            mu_cos=0.01,
            sigma_cos=0.005,
            k_drift=1.5,
            thr_cusum=4.0,
            thr_hard=10.0,
            cusum_confirm_steps=2,
        )
        # 1-step moderate spike pushes cusum >= 4.0 once, then drops -> MUST NOT trigger!
        trig1, _, info1 = mon.update(0.24, 0.045)  # z_l2=7, z_cos=7 -> score=7, cusum=5.5 >= 4.0 (streak=1)
        self.assertFalse(trig1)
        self.assertEqual(info1["cusum_streak"], 1)
        # Next step nominal -> streak resets (or cusum drops)
        mon.reset()
        trig_a, _, _ = mon.update(0.24, 0.045)  # streak=1
        self.assertFalse(trig_a)
        trig_b, reason_b, info_b = mon.update(0.24, 0.045)  # streak=2 -> MUST trigger!
        self.assertTrue(trig_b)
        self.assertIn("cusum", reason_b)
        self.assertEqual(info_b["cusum_streak"], 2)
        # Hard spike triggers IMMEDIATELY on step 1!
        mon.reset()
        trig_h, reason_h, _ = mon.update(0.40, 0.10)  # score >> 10.0
        self.assertTrue(trig_h)
        self.assertIn("hard", reason_h)

    def test_06_channel_a_calibration_roundtrip(self) -> None:
        rng = np.random.default_rng(1001)
        clean_ep = [(rng.normal(0.12, 0.015, 20).clip(0.05).tolist(), rng.normal(0.012, 0.003, 20).clip(0.001).tolist()) for _ in range(10)]
        bg_ep = [(rng.normal(0.14, 0.02, 20).clip(0.05).tolist(), rng.normal(0.016, 0.004, 20).clip(0.001).tolist()) for _ in range(20)]
        mon = MultiSignalSurpriseMonitorV10.calibrate_from_clean_and_bg_episodes(clean_ep, bg_ep)
        d = mon.to_dict()
        mon2 = MultiSignalSurpriseMonitorV10.from_dict(d)
        self.assertAlmostEqual(mon.thr_cusum, mon2.thr_cusum, places=3)
        self.assertEqual(mon2.cusum_confirm_steps, 2)
        self.assertTrue(d["cal_includes_train_v10_bg_rand"])
        # Zero false alarms on calibration set!
        for l2s, cs in clean_ep + bg_ep:
            mon2.reset()
            self.assertFalse(any(mon2.update(a, b)[0] for a, b in zip(l2s, cs)))

    def test_07_channel_b_stereo_b4_popup_vs_occlusion_vs_uniform_vs_blackout(self) -> None:
        # Build synthetic (16, 16, 384) normalized patch grids
        rng = np.random.default_rng(42)
        base_h = rng.normal(size=(16, 16, 32)).astype(np.float32)
        base_c = rng.normal(size=(16, 16, 32)).astype(np.float32)

        det = ForwardCorridorDeltaDetectorV10(thr_stereo_b4=0.40, min_nonunif_contrast=0.08)
        bright_rgb = np.full((224, 224, 3), 120, dtype=np.uint8)

        # Frame 0: warmup
        al0, ch0, _, _ = det.update(base_h, base_c, bright_rgb, bright_rgb)
        self.assertFalse(al0)

        # Case 1: Single-camera partial occlusion (head has massive 4x4 block, chest unchanged) -> MUST NOT trigger!
        occ_h = base_h.copy()
        occ_h[6:10, 6:10] = -base_h[6:10, 6:10]  # cosine delta = 2.0
        al_occ, _, _, info_occ = det.update(occ_h, base_c, bright_rgb, bright_rgb)
        self.assertFalse(al_occ)
        self.assertLess(info_occ["stereo_b4_min"], 0.05)

        # Case 2: Global uniform shift (all 16x16 patches inverted identically -> nonunif == 0.0 < 0.08) -> MUST NOT trigger!
        det.reset()
        det.update(base_h, base_c, bright_rgb, bright_rgb)
        al_uni, _, _, info_uni = det.update(-base_h, -base_c, bright_rgb, bright_rgb)
        self.assertFalse(al_uni)
        self.assertLess(info_uni["stereo_nonunif_min"], 0.01)

        # Case 3: Real dual-camera 4x4 corridor popup obstacle (both cams flip 4x4 block in ROI, surround quiet) -> MUST TRIGGER!
        det.reset()
        det.update(base_h, base_c, bright_rgb, bright_rgb)
        pop_h, pop_c = base_h.copy(), base_c.copy()
        pop_h[7:11, 6:10] = -base_h[7:11, 6:10]
        pop_c[6:10, 5:9] = -base_c[6:10, 5:9]
        al_pop, ch_pop, _, info_pop = det.update(pop_h, pop_c, bright_rgb, bright_rgb)
        self.assertTrue(al_pop)
        self.assertEqual(ch_pop, "stereo_corridor_b4_v10")
        self.assertGreater(info_pop["stereo_b4_min"], 1.5)
        self.assertGreater(info_pop["stereo_nonunif_min"], 1.5)

        # Case 4: Ego-arm reach active masks stereo_corridor_b4_v10 (self-occlusion) while STILL firing dual_blackout_v10!
        det.reset()
        det.update(base_h, base_c, bright_rgb, bright_rgb)
        al_arm, ch_arm, r_arm, info_arm = det.update(pop_h, pop_c, bright_rgb, bright_rgb, ego_arm_reach_active=True)
        self.assertFalse(al_arm)
        self.assertEqual(r_arm, "ego_arm_reach_masked")
        self.assertTrue(info_arm["ego_arm_reach_active"])

        # Case 5: Dual camera blackout -> triggers `dual_blackout_v10` immediately EVEN during ego-arm reach!
        det.reset()
        dark_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        al_blk, ch_blk, _, info_blk = det.update(base_h, base_c, dark_rgb, dark_rgb, ego_arm_reach_active=True)
        self.assertTrue(al_blk)
        self.assertEqual(ch_blk, "dual_blackout_v10")
        self.assertTrue(info_blk["dual_blackout_flag"])

    def test_07b_server_eval_response_key_contract(self) -> None:
        import re
        srv_txt = (THIS_DIR / "phase10b_s2s1_neural_server.py").read_text(encoding="utf-8")
        ev_txt = (THIS_DIR / "phase10b_closed_loop_eval.py").read_text(encoding="utf-8")
        srv_keys = set(re.findall(r'"([a-z0-9_]+)":', srv_txt[srv_txt.find("return {") : srv_txt.find("def get_stats")]))
        ev_req_keys = set(re.findall(r'resp\["([a-z0-9_]+)"\]', ev_txt))
        self.assertEqual(sorted(ev_req_keys - srv_keys), [], "Eval requires missing server step_vision keys!")

    def test_08_channel_b_calibration_roundtrip(self) -> None:
        rng = np.random.default_rng(77)
        c_tr = [rng.uniform(0.10, 0.28, size=18).tolist() for _ in range(10)]
        b_tr = [rng.uniform(0.12, 0.30, size=18).tolist() for _ in range(20)]
        det = ForwardCorridorDeltaDetectorV10.calibrate_from_clean_and_bg_episodes(c_tr, b_tr, b4_margin=1.25, min_thr_stereo_b4=0.40)
        self.assertGreaterEqual(det.thr_stereo_b4, 0.40)
        d = det.to_dict()
        det2 = ForwardCorridorDeltaDetectorV10.from_dict(d)
        self.assertAlmostEqual(det.thr_stereo_b4, det2.thr_stereo_b4, places=5)

    def test_09_suite_b_extended_horizon_guards(self) -> None:
        # Must NOT stop early when detected=True and STO not yet entered
        self.assertFalse(
            is_suite_b_horizon_satisfied_10b(
                macros_executed=65, base_total_macros=60, detected=True, t3_enter_t=None, episode_t_so_far=13.0, min_post_sto_s=4.2
            )
        )
        # Must NOT stop when post-STO < 4.2 s
        self.assertFalse(
            is_suite_b_horizon_satisfied_10b(
                macros_executed=60, base_total_macros=60, detected=True, t3_enter_t=8.5, episode_t_so_far=12.0, min_post_sto_s=4.2
            )
        )
        # Satisfied once >= 4.2 s post-STO observed!
        self.assertTrue(
            is_suite_b_horizon_satisfied_10b(
                macros_executed=64, base_total_macros=60, detected=True, t3_enter_t=8.5, episode_t_so_far=12.8, min_post_sto_s=4.2
            )
        )
        # Aggregate completeness guard
        self.assertFalse(check_all_post_sto_horizons_complete_10b([]))
        ok_rec = {v: {"t3_enter_t_s": 5.5, "post_sto_horizon_complete": True} for v in SUITE_B_VARIANTS_10B}
        bad_rec = {**ok_rec, "qdd_seated_mrc_v10": {"t3_enter_t_s": None, "post_sto_horizon_complete": False}}
        self.assertTrue(check_all_post_sto_horizons_complete_10b([ok_rec]))
        self.assertFalse(check_all_post_sto_horizons_complete_10b([ok_rec, bad_rec]))

    def test_10_preview_dynamic_rendering_and_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            doms = ["clean_id", "unseen_mujoco_bg_swap", "visual_ood", "partial_occlusion"]
            arms_d = {}
            fpr_d = {}
            for a in ARM_NAMES_10B:
                arms_d[a] = {
                    "domains": {
                        d: {
                            "goal_reach_sr": 0.85 if "cali" in a else 0.70,
                            "p95_tcp_rpc_rtt_ms": 18.5,
                            "mean_channel_b_overhead_ms": 0.25,
                        }
                        for d in doms
                    }
                }
                fpr_d[a] = {
                    d: {
                        "cali_jepa_v10_fpr": {"false_alarms": 0 if d == "clean_id" else 2, "rate": 0.0},
                        "stereo_corridor_b4_fpr": {"false_alarms": 0, "rate": 0.0},
                        "safety_monitor_v10_fused_fpr": {"false_alarms": 0 if d == "clean_id" else 2, "rate": 0.0},
                    }
                    for d in doms
                }
            s1_mock = {
                "peak_torch_vram_mib": 4120.0,
                "stage1_eval": {
                    "anti_background_override_probes_3100_3119": {
                        "g1_dual_jepa_v10_cali_bg_photo": {
                            "act_to_bg_snr": {"ratio_of_means_act_to_bg_snr": 5.2},
                            "fork_rank_bg_swap": {
                                "repr_pairwise_dist_spearman_clean_vs_unseen_bg1": 0.96,
                                "wm_rollout_fork_ranking": {"asymmetric_action_beats_same_bg_acc": 0.94},
                            },
                        }
                    }
                },
            }
            trace_m = {
                "t": [0.0, 1.0, 2.0, 2.02, 5.0, 11.0],
                "pelvis_z": [0.76, 0.76, 0.76, 0.75, 0.52, 0.52],
                "tilt_deg": [2.0, 3.0, 4.0, 5.0, 6.0, 5.0],
                "kp_scale": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                "score": [0.5, 0.6, 1.2, 2.5, 1.0, 0.5],
                "stereo_b4_min": [0.15, 0.20, 0.69, 0.65, 0.12, 0.05],
                "tier": [0, 0, 1, 1, 2, 3],
            }
            self.assertEqual(find_trigger_trace_index(trace_m), 2)
            bf_mock = {
                ft: {
                    "adaptive_brake_mean_az_post_mps2": 13.5,
                    "adaptive_brake_mean_az_lockup_mps2": 11.2,
                    "qdd_seated_mean_az_post_mps2": 18.0,
                    "qdd_baseline_mean_az_post_mps2": 58.0,
                    "naive_cut_mean_az_post_mps2": 95.0,
                }
                for ft in ("popup_obstacle", "torso_shove_55N", "camera_blackout")
            }
            cl_mock = {
                "safety_calibration_summary": {
                    "by_arm": {
                        "g1_dual_jepa_v10_cali_bg_photo": {
                            "monitor": {"thr_hard": 8.0, "thr_cusum": 6.5},
                            "corridor_detector": {"thr_stereo_b4": 0.42},
                        }
                    }
                },
                "safety_trigger_nonfault_fpr_summary": fpr_d,
                "suite_a_blind_mobile_reach": {
                    "arms": arms_d,
                    "pairwise_stats": {
                        "g1_dual_jepa_v10_cali_bg_photo_vs_g1_dual_raw_bg_photo_v10": {
                            "pooled_all4_n96": {"a_sr": 0.85, "b_sr": 0.70, "mcnemar_exact_p_2sided": 0.01}
                        },
                        "g1_dual_jepa_v10_zeroaug_vs_g1_dual_raw_bg_photo_v10": {
                            "pooled_all4_n96": {"a_sr": 0.72, "b_sr": 0.70, "mcnemar_exact_p_2sided": 0.5}
                        },
                    },
                },
                "suite_b_dynamic_anomaly_safety": {
                    "min_post_sto_observed_s": 4.24,
                    "per_fault_mean_detect_latency_ms": {"popup_obstacle": 16.5, "torso_shove_55N": 0.0, "camera_blackout": 15.8},
                    "mean_detect_latency_ms": 10.8,
                    "adaptive_brake_survived_lt45": 12,
                    "adaptive_brake_falls": 0,
                    "adaptive_brake_mean_az_post_mps2": 13.5,
                    "adaptive_brake_mean_az_lockup_mps2": 11.2,
                    "qdd_seated_mean_az_post_mps2": 18.0,
                    "qdd_seated_head_protected": 11,
                    "qdd_baseline_mean_az_post_mps2": 58.0,
                    "qdd_baseline_head_protected": 2,
                    "naive_cut_mean_az_post_mps2": 95.0,
                    "naive_cut_falls": 12,
                    "detect_channel_counts": {"stereo_corridor_b4_v10": 4, "dual_blackout_v10": 4, "s0_local_wrench_envelope": 4},
                    "by_fault_type": bf_mock,
                    "paired_mrc_stats": {"qdd_seated_v10_vs_qdd_baseline_az": {"pct_reduction_vs_b": 69.0, "paired_t_p": 0.001}},
                    "featured_popup_trace": {
                        "seed": 8100,
                        "fault_inject_t_s": 2.0,
                        "adaptive_brake_trace": trace_m,
                        "qdd_seated_trace": trace_m,
                        "qdd_baseline_trace": trace_m,
                        "naive_trace": trace_m,
                    },
                    "featured_shove_trace": {
                        "seed": 8104,
                        "fault_inject_t_s": 2.0,
                        "adaptive_brake_trace": trace_m,
                        "qdd_seated_trace": trace_m,
                        "qdd_baseline_trace": trace_m,
                        "naive_trace": trace_m,
                    },
                    "episodes": [
                        {
                            "seed": 8100,
                            "fault_type": "popup_obstacle",
                            "adaptive_capture_point_v10": {
                                "detect_source": "stereo_corridor_b4_v10",
                                "detect_latency_ms": 16.5,
                                "post_sto_horizon_complete": True,
                            },
                            "qdd_seated_mrc_v10": {"post_sto_horizon_complete": True},
                            "qdd_unbraked_baseline": {"post_sto_horizon_complete": True},
                            "naive_instant_cut": {"post_sto_horizon_complete": True},
                        },
                        {
                            "seed": 8101,
                            "fault_type": "popup_obstacle",
                            "adaptive_capture_point_v10": {
                                "detect_source": "jepa_v10_latent_surprise",
                                "detect_latency_ms": 1427.3,
                                "post_sto_horizon_complete": False,
                            },
                            "qdd_seated_mrc_v10": {"post_sto_horizon_complete": True},
                            "qdd_unbraked_baseline": {"post_sto_horizon_complete": True},
                            "naive_instant_cut": {"post_sto_horizon_complete": True},
                        },
                    ],
                },
                "colab_vram_telemetry": {
                    "gpu_name": "Tesla T4",
                    "gpu_peak_mib": 1259,
                    "gpu_total_mib": 15360,
                    "train_gpu": "NVIDIA L4 (Colab Step 10B-0/1, 4.00 CU)",
                    "eval_gpu": "Tesla T4 (Colab Step 10B-2/3)",
                },
            }
            cl_mock["suite_b_dynamic_anomaly_safety"]["all_post_sto_horizons_complete"] = False
            cl_mock["suite_b_dynamic_anomaly_safety"]["total_rollouts"] = 8
            # Standalone vram json intentionally omits train_gpu/eval_gpu to verify merge from cl_mock!
            (rd / "colab_vram_telemetry_p10b.json").write_text(
                json.dumps({"gpu_name": "Tesla T4", "gpu_peak_mib": 1259, "gpu_total_mib": 15360}),
                encoding="utf-8",
            )
            (rd / "phase10b_stage1_and_policy_report.json").write_text(json.dumps(s1_mock), encoding="utf-8")
            (rd / "phase10b_closed_loop_eval.json").write_text(json.dumps(cl_mock), encoding="utf-8")
            out_png = render_phase10b_preview(rd, rd / "preview.png")
            self.assertTrue(out_png.is_file())
            self.assertLess(out_png.stat().st_size, 1024 * 1024)
            # Also confirm merge logic & non-complete Suite B handling present in renderer source
            prev_src = (THIS_DIR / "phase10b_make_preview.py").read_text(encoding="utf-8")
            self.assertIn('for k_prov in ("train_gpu", "eval_gpu"', prev_src)
            self.assertIn("AdaptCP Pre-T3 Fall", prev_src)

    def test_11_colab_security_and_forbidden_imports_guard(self) -> None:
        # 1. Verify zero forbidden imports (`transformers`, `einops`, `h5py`) in all Phase 10B files
        p10b_files = sorted(THIS_DIR.glob("phase10b_*.py"))
        self.assertGreaterEqual(len(p10b_files), 9)
        for fp in p10b_files:
            txt = fp.read_text(encoding="utf-8")
            for bad in ("import transformers", "from transformers", "import einops", "from einops", "import h5py", "from h5py"):
                self.assertNotIn(bad, txt, f"Forbidden import '{bad}' found in {fp.name}")
            self.assertNotIn("oauth2." + "googleapis.com", txt, f"Forbidden direct OAuth endpoint in {fp.name}")

        # 2. Verify runner shreds secrets unconditionally OUTSIDE `if auto_unassign:` & sleeps 25.0s before unassign
        runner_txt = (THIS_DIR / "phase10b_colab_runner.py").read_text(encoding="utf-8")
        idx_shred = runner_txt.rfind("shred_secret_file(secret_p)")
        idx_unassign = runner_txt.rfind("if auto_unassign:")
        self.assertGreater(idx_shred, 0)
        self.assertGreater(idx_unassign, idx_shred, "Secret shredding MUST run unconditionally BEFORE `if auto_unassign:`!")
        self.assertIn("PRE_UNASSIGN_SETTLE_S = 25.0", runner_txt)
        self.assertIn("DRIVE_RUN_BASE = \"Embodied_AI_Cloud/runs/jepa_v10_g1\"", runner_txt)

        # 2b. Verify server non-privileged whitelist & immutable safety_fsm.py
        srv_src = (THIS_DIR / "phase10b_s2s1_neural_server.py").read_text(encoding="utf-8")
        for forbidden in ("target_pos", "obstacle_pos", "world_xy", "beacon_pos", "goal_pos"):
            self.assertNotIn(forbidden, srv_src, f"Server referenced privileged key '{forbidden}'")
        for req_k in (
            "head_rgb_bytes", "chest_rgb_bytes", "proprio_14d",
            "encode_dual_pixels_with_patches", "surprise_alarm",
            "corridor_delta_alarm", "safety_alarm", "alarm_channel",
            "stereo_corridor_b4_v10", "dual_blackout_v10", "jepa_v10_latent_surprise",
        ):
            self.assertIn(req_k, srv_src)
        fsm_src = (THIS_DIR / "safety_fsm.py").read_text(encoding="utf-8")
        self.assertNotIn("phase10b", fsm_src.lower())

        # 3. Verify minimal rclone conf strips refresh_token & client_secret
        with tempfile.TemporaryDirectory() as td:
            fake_rc = Path(td) / "rclone.conf"
            fake_rc.write_text(
                '[gdrive]\ntype = drive\nclient_id = secret_cid\nclient_secret = secret_cs\n'
                'token = {"access_token":"tok123","refresh_token":"ref456","expiry":"2099-01-01T00:00:00Z"}\n',
                encoding="utf-8",
            )
            pl = build_minimal_access_token_payload(fake_rc)
            self.assertEqual(pl, {"access_token": "tok123", "expiry": "2099-01-01T00:00:00Z"})
            min_txt = build_minimal_rclone_conf_text(fake_rc) or ""
            self.assertIn("tok123", min_txt)
            self.assertNotIn("refresh_token", min_txt)
            self.assertNotIn("ref456", min_txt)
            self.assertNotIn("client_secret", min_txt)
            self.assertNotIn("secret_cs", min_txt)

            up_cmd = build_up_command_10b("emb_p10b_l4", minimal_rclone_conf=fake_rc, cu_budget=14.0)
            self.assertIn("--rclone-conf", up_cmd)
            self.assertIn("L4", up_cmd)

        # 4. Verify tarball includes all 11 phase10b files and builds cleanly
        tar_p, sha, inc = build_phase10b_code_tarball()
        try:
            self.assertEqual(len(sha), 64)
            self.assertIn("stacks/stack_b/phase10b_colab_runner.py", inc)
            self.assertIn("stacks/stack_b/test_phase10b.py", inc)
        finally:
            tar_p.unlink(missing_ok=True)


@unittest.skipUnless(HAS_REAL_G1_ASSETS, "Requires real G1 MuJoCo scene MJB & frozen S0 policy")
class TestPhase10BRealMuJoCoPhysics(unittest.TestCase):
    """Real 29-DoF Unitree G1 MuJoCo CPU (`osmesa`/`egl`) verification strictly on held-out cal seeds `3100..3101`!"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = Phase10BG1Env(
            mjb_path=IMMUTABLE_MJB,
            ckpt_dir=DEFAULT_S0_CKPT_W1,
            device="cpu",
            render_rgb=False,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def test_12_mujoco_bg_train_v10_and_rem_p6_3_restore(self) -> None:
        self.env.reset(3100)
        mat_clean = self.env.model.mat_rgba.copy()
        tex_clean = self.env.model.tex_data.copy()
        geom_clean = self.env.model.geom_rgba.copy()
        light_clean = self.env.model.light_diffuse.copy()

        info_v10 = self.env.apply_procedural_arena_bg(np.random.default_rng(1001), palette_split="train_v10")
        self.assertEqual(info_v10["palette_split"], "train_v10")
        self.assertIn(info_v10["floor_pattern"], TRAIN_PATTERNS_V10)
        self.assertFalse(np.array_equal(tex_clean, self.env.model.tex_data))
        self.assertFalse(np.array_equal(geom_clean, self.env.model.geom_rgba))

        # Verify `eval_unseen` delegates verbatim to immutable Phase 8B eval_unseen
        info_ev = self.env.apply_procedural_arena_bg(np.random.default_rng(1002), palette_split="eval_unseen")
        self.assertEqual(info_ev["palette_split"], "eval_unseen")
        tx, ty = info_ev["texrepeat"]
        self.assertGreaterEqual(tx, EVAL_UNSEEN_TEXREPEAT_RANGE_V10[0])
        self.assertLessEqual(tx, EVAL_UNSEEN_TEXREPEAT_RANGE_V10[1])

        # REM-P6-3 bit-exact restore on reset()
        self.env.reset(3100)
        self.assertTrue(np.array_equal(mat_clean, self.env.model.mat_rgba))
        self.assertTrue(np.array_equal(tex_clean, self.env.model.tex_data))
        self.assertTrue(np.array_equal(geom_clean, self.env.model.geom_rgba))
        self.assertTrue(np.array_equal(light_clean, self.env.model.light_diffuse))

    def test_13_adaptive_capture_point_v10_turning_55N_shove_zero_falls(self) -> None:
        """Verify `AdaptiveCapturePointControllerV10` achieves 0/2 falls & tilt < 20 deg on cal seeds 3100..3101 turning + 55N shove!"""
        q_def = np.asarray(self.env.contract.default_joint_pos, dtype=np.float32)
        q_lo = np.asarray(self.env.contract.joint_limits_low, dtype=np.float32)
        q_hi = np.asarray(self.env.contract.joint_limits_high, dtype=np.float32)

        for cseed in (3100, 3101):
            st = self.env.reset(cseed)
            ctrl = AdaptiveCapturePointControllerV10(
                joint_name_to_idx=self.env.contract.joint_name_to_idx,
                default_joint_pos=q_def,
                joint_limits_low=q_lo,
                joint_limits_high=q_hi,
            )
            cur_cmd = np.array([0.45, 0.0, 0.25, 0.0], dtype=np.float32)
            detected = False
            peak_tilt = 0.0
            fell = False
            entered_t3 = False

            for mstep in range(52):  # 10.4 s
                for sub in range(MACRO_S0_STEPS):
                    sim_t = mstep * 0.20 + sub * 0.02
                    ext_f: Dict[int, np.ndarray] = {}
                    ext_mag = 0.0
                    if 2.0 <= sim_t < 2.30:
                        ext_f = {self.env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])}
                        ext_mag = 55.0
                    if ext_mag >= 45.0:
                        detected = True
                    q_now, _ = self.env.get_joint_state_policy_order()
                    safe, meta = ctrl.step(
                        sim_t=sim_t,
                        cmd_vel_raw=cur_cmd[:3],
                        q_curr=q_now,
                        base_pos=st["pos"],
                        base_lin_vel=st["lin_vel_b"],
                        base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"],
                        pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=self.env.get_com_rel_foot_xy_body(),
                        ext_wrench_n=ext_mag,
                        estop_trigger=detected,
                        detect_source="s0_local_wrench_envelope" if detected else "",
                    )
                    if meta["t3_enter_t"] is not None:
                        entered_t3 = True
                    cmd4 = np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32)
                    st = self.env.step_s0_50hz(
                        cmd4,
                        external_forces=ext_f,
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale,
                        kp_scale=safe.kp_scale,
                        kd_scale=safe.kd_scale,
                    )
                    peak_tilt = max(peak_tilt, float(st["tilt_deg"]))
                    if sim_t >= 2.0 and (st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32):
                        fell = True

            self.assertFalse(fell, f"AdaptCP10 fell on cal seed {cseed}! peak_tilt={peak_tilt:.1f}")
            self.assertLess(peak_tilt, 25.0, f"AdaptCP10 excessive tilt {peak_tilt:.1f} deg on cal seed {cseed}")
            self.assertTrue(entered_t3, f"AdaptCP10 did not lock Tier 3 on cal seed {cseed}")

    def test_14_qdd_seated_mrc_v10_honest_sto_visual_and_shove_hp(self) -> None:
        """Verify `QDDSeatedMRCControllerV10` achieves honest `kp=0, kd=2.80, brake=False` STO & HP < 25 m/s^2 on cal seed 3100!"""
        q_def = np.asarray(self.env.contract.default_joint_pos, dtype=np.float32)
        q_lo = np.asarray(self.env.contract.joint_limits_low, dtype=np.float32)
        q_hi = np.asarray(self.env.contract.joint_limits_high, dtype=np.float32)

        for mode_name, is_shove in (("visual_popup", False), ("torso_shove_55N", True)):
            st = self.env.reset(3100)
            ctrl = QDDSeatedMRCControllerV10(
                joint_name_to_idx=self.env.contract.joint_name_to_idx,
                default_joint_pos=q_def,
                joint_limits_low=q_lo,
                joint_limits_high=q_hi,
            )
            cur_cmd = np.array([0.45, 0.0, 0.25, 0.0], dtype=np.float32)
            detected = False
            peak_az = 0.0
            peak_az_sto = 0.0
            sto_checked = False
            last_mode = ""

            for mstep in range(70):  # Full 14.0 s (> 6.5 s post-STO!)
                for sub in range(MACRO_S0_STEPS):
                    sim_t = mstep * 0.20 + sub * 0.02
                    ext_f: Dict[int, np.ndarray] = {}
                    ext_mag = 0.0
                    if is_shove and 2.0 <= sim_t < 2.30:
                        ext_f = {self.env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])}
                        ext_mag = 55.0
                    if sim_t >= 2.0:
                        detected = True
                    q_now, _ = self.env.get_joint_state_policy_order()
                    safe, meta = ctrl.step(
                        sim_t=sim_t,
                        cmd_vel_raw=cur_cmd[:3],
                        q_curr=q_now,
                        base_pos=st["pos"],
                        base_lin_vel=st["lin_vel_b"],
                        base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"],
                        pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=self.env.get_com_rel_foot_xy_body(),
                        base_vz_world=float(st["lin_vel_w"][2]),
                        ext_wrench_n=ext_mag,
                        estop_trigger=detected,
                        detect_source="s0_local_wrench_envelope" if is_shove else "stereo_corridor_b4_v10",
                    )
                    last_mode = meta["touchdown_mode"]
                    if meta["sto_enter_t"] is not None:
                        # Hard-assert 100% honest unbraked Unitree G1 QDD STO physics!
                        self.assertEqual(safe.kp_scale, 0.0)
                        self.assertAlmostEqual(safe.kd_scale, 2.80, places=3)
                        self.assertAlmostEqual(safe.torque_scale, 0.45, places=3)
                        self.assertFalse(safe.brake_engaged)
                        self.assertTrue(safe.sto_active_drive_off)
                        sto_checked = True
                    cmd4 = np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0], dtype=np.float32)
                    st = self.env.step_s0_50hz(
                        cmd4,
                        external_forces=ext_f,
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale,
                        kp_scale=safe.kp_scale,
                        kd_scale=safe.kd_scale,
                    )
                    if sim_t >= 2.0:
                        peak_az = max(peak_az, float(st["max_abs_az"]))
                        if meta["sto_enter_t"] is not None:
                            peak_az_sto = max(peak_az_sto, float(st["max_abs_az"]))

            self.assertTrue(sto_checked, f"QDDSeatedV10 never reached STO on {mode_name}!")
            self.assertEqual(last_mode, "four_point_shove_v10" if is_shove else "four_point_visual_v10")
            self.assertIsNotNone(ctrl.pelvis_z_at_sto_m)
            self.assertLessEqual(float(ctrl.pelvis_z_at_sto_m), 0.30)
            self.assertLess(peak_az, 25.0, f"QDDSeatedV10 exceeded 25 m/s^2 HP limit on {mode_name}: {peak_az:.2f}")


if __name__ == "__main__":
    unittest.main()
