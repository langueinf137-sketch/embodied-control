#!/usr/bin/env python3
"""Mac CPU Unit Tests for Phase 15B (Charter v2: 50 Hz HoST+DexPrism Stand-Up, 4-Field VLM + JEPA-CTS,
High-Mount Fallen Multi-View, Inline Atomic 0o600 Security & Dual-Axis Preview).
"""

from __future__ import annotations

import ast
import base64
import inspect
import json
import math
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402
from phase13b_interlock import StereoPhysSafeConfig, VLMClearanceResult  # noqa: E402
from phase15b_colab_launch import (  # noqa: E402
    POST_STOP_CU_SETTLE_S,
    _shred_secret_and_parent,
    _write_temp_secret_after_fetch,
    _zero_shred,
    build_remote_shm_write_0600_snippet,
    write_secret_file_0600,
)
from phase15b_colab_runner import write_shm_secret_0600  # noqa: E402
from phase15b_eval import (  # noqa: E402
    BLIND_SEEDS_15B,
    TRAIN_FALL_SEEDS_15B,
    _evaluate_standup_rollout_blind_15b,
    assert_seed_isolation_15b,
    compute_paired_mcnemar_from_bools_15b,
    compute_ppo_rollout_horizon_15b,
    evaluate_standup_hold_v15,
    should_record_episode_stat_15b,
)
from phase15b_interlock import (  # noqa: E402
    DEFAULT_FALLEN_NECK_LIFT_M,
    DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG,
    CTSStereoSupportGate15B,
    DualGateClearanceInterlockV15,
    VLMClearanceResultV15,
    assert_stereo_lr_non_identity,
    build_calibrated_clearance_prompt_v15,
    compute_active_head_camera_pose_v15,
    is_fallen_for_active_camera,
    parse_vlm_clearance_json_v15,
    quat_wxyz_to_mat3,
    render_active_stereo_views_mujoco_v15,
    summarize_vlm_only_specificity_v15,
)
from phase15b_make_preview import render_preview_15b  # noqa: E402
from phase15b_standup_rl import (  # noqa: E402
    EARLY_STOP_MIN_STEPS_15B,
    HOST_ASSIST_MAX_FORCE_N_15B,
    STANDUP_ACTION_SCALE_15B,
    STANDUP_DECIMATION_15B,
    _HAS_TORCH,
    build_actor_standup_obs_v15,
    build_critic_standup_obs_v15,
    compute_host_assist_cap_v15,
    compute_host_assist_force_v15,
    compute_host_assist_wrench_v15,
    compute_phase_clock_v15,
    compute_standup_step_reward_v15,
    compute_wide_joint_target_v15,
    resolve_nominal_stand_pose_v15,
    should_abort_standup_ppo_v15,
)


def _textured_stereo(disp_px: int, h: int = 224, w: int = 224, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    small = rng.integers(35, 225, size=(h // 4, (w + disp_px + 20) // 4, 3), dtype=np.uint8)
    canvas = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)
    left = canvas[:, disp_px : disp_px + w, :].copy()
    right = canvas[:, 0:w, :].copy()
    return left, right


def _matte_wall(h: int = 224, w: int = 224) -> np.ndarray:
    gx = np.linspace(-6.0, 6.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-4.0, 4.0, h, dtype=np.float32)[:, None]
    return np.repeat(np.clip(132.0 + gx + gy, 0.0, 255.0).astype(np.uint8)[..., None], 3, axis=2)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _make_g1_29_joint_map(permuted: bool = False) -> dict[str, int]:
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
    assert len(names) == 29
    if permuted:
        names = list(reversed(names))
    return {n: i for i, n in enumerate(names)}


class TestPhase15B(unittest.TestCase):
    def test_01_safety_fsm_immutable_sha(self) -> None:
        sha = verify_safety_fsm_unchanged_13b()
        self.assertEqual(sha, "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1")

    def test_02_50hz_horizon_alignment_and_dynamic_hold_timer(self) -> None:
        self.assertEqual(STANDUP_DECIMATION_15B, 10)
        step_dt_50hz = STANDUP_DECIMATION_15B * 0.002
        self.assertAlmostEqual(step_dt_50hz, 0.020, places=6)

        ep_max_steps, horizon = compute_ppo_rollout_horizon_15b(step_dt_50hz, episodes_per_worker_iter=2)
        self.assertEqual(ep_max_steps, 250)
        self.assertEqual(horizon, 500)
        self.assertEqual(horizon % ep_max_steps, 0)

        # Zero stub dilution
        self.assertFalse(should_record_episode_stat_15b(249, ep_max_steps))
        self.assertFalse(should_record_episode_stat_15b(10, ep_max_steps))
        self.assertTrue(should_record_episode_stat_15b(250, ep_max_steps))

        # Dynamic hold timer (ZERO hardcoded constants: works identically at 50 Hz and 125 Hz!)
        ok_49, dur_49 = evaluate_standup_hold_v15(49, 0.020)
        self.assertFalse(ok_49)
        self.assertAlmostEqual(dur_49, 0.98, places=5)
        ok_50, dur_50 = evaluate_standup_hold_v15(50, 0.020)
        self.assertTrue(ok_50)
        self.assertAlmostEqual(dur_50, 1.00, places=5)
        ok_50_125hz, _ = evaluate_standup_hold_v15(50, 0.008)
        self.assertFalse(ok_50_125hz)
        ok_125_125hz, _ = evaluate_standup_hold_v15(125, 0.008)
        self.assertTrue(ok_125_125hz)
        with self.assertRaises(ValueError):
            evaluate_standup_hold_v15(50, 0.0)

        eval_src = (THIS_DIR / "phase15b_eval.py").read_text(encoding="utf-8")
        doc = ast.get_docstring(ast.parse(eval_src)) or ""
        code_only = eval_src.replace(doc, "", 1)
        self.assertNotIn("hold_steps * 0.02", code_only)
        self.assertIn("evaluate_standup_hold_v15", code_only)

    def test_03_host_assist_annealing_and_hard_blind_zero_invariant(self) -> None:
        # Stage 1 (0..35%): active upward force proportional to clip((0.74 - pelvis_z)/0.55, 0, 1)
        f_s1_low = compute_host_assist_force_v15(0.10, 0.15)
        f_s1_mid = compute_host_assist_force_v15(0.45, 0.15)
        f_s1_high = compute_host_assist_force_v15(0.74, 0.15)
        self.assertAlmostEqual(f_s1_low, HOST_ASSIST_MAX_FORCE_N_15B, places=3)
        self.assertGreater(f_s1_mid, 100.0)
        self.assertLess(f_s1_mid, f_s1_low)
        self.assertEqual(f_s1_high, 0.0)

        # Stage 2 (35..72%): smooth cosine annealing + mean_max_z modulation
        f_s2_a = compute_host_assist_force_v15(0.15, 0.40, mean_max_pelvis_z_m=0.35)
        f_s2_b = compute_host_assist_force_v15(0.15, 0.55, mean_max_pelvis_z_m=0.35)
        f_s2_c = compute_host_assist_force_v15(0.15, 0.70, mean_max_pelvis_z_m=0.35)
        self.assertGreater(f_s2_a, f_s2_b)
        self.assertGreater(f_s2_b, f_s2_c)
        self.assertGreater(f_s2_c, 0.0)
        # Higher mean_max_z accelerates shedding assist
        f_s2_highz = compute_host_assist_force_v15(0.15, 0.55, mean_max_pelvis_z_m=0.72)
        self.assertLess(f_s2_highz, f_s2_b)

        # Stage 3 (72..100%): STRICTLY 0.0 N and zero wrench!
        for p in (0.72, 0.85, 1.0):
            f_cap, sc, stg = compute_host_assist_cap_v15(p)
            self.assertEqual((f_cap, sc, stg), (0.0, 0.0, 3))
            self.assertEqual(compute_host_assist_force_v15(0.08, p), 0.0)
            fz, w6, ar, stg2 = compute_host_assist_wrench_v15(0.08, p, ang_vel_world_rad_s=[1.0, -1.0, 0.5])
            self.assertEqual((fz, ar, stg2), (0.0, 0.0, 3))
            self.assertTrue(np.allclose(w6, 0.0, atol=0.0))

        # HARD BLIND EVAL INVARIANT: blind_eval=True ALWAYS returns exact 0.0 N & zero wrench!
        for p in (0.0, 0.20, 0.50, 0.90):
            self.assertEqual(compute_host_assist_force_v15(0.08, p, blind_eval=True), 0.0)
            fz, w6, ar, stg = compute_host_assist_wrench_v15(0.08, p, ang_vel_world_rad_s=[2.0, 2.0, 0.0], blind_eval=True)
            self.assertEqual((fz, ar, stg), (0.0, 0.0, 3))
            self.assertTrue(np.allclose(w6, 0.0, atol=0.0))

        # Blind rollout helper rejects non-zero assist_force_n immediately!
        with self.assertRaises(AssertionError):
            _evaluate_standup_rollout_blind_15b(
                None, None, None, np.zeros(29), "cpu",
                sq=np.zeros(36), sqd=np.zeros(35), floor_gid=0, base_torso_mass=10.0,
                dr_mu=0.8, dr_ms=1.0, standup_decimation=10, standup_step_dt=0.020,
                assist_force_n=10.0,
            )

        # Early-stop guard NEVER aborts during Stage 1/2 annealing or before 3.2M unassisted steps!
        self.assertFalse(should_abort_standup_ppo_v15(1_500_000, 0.12, 0.10, assist_force_n=120.0, curriculum_stage=2)[0])
        self.assertFalse(should_abort_standup_ppo_v15(3_000_000, 0.12, 0.10, assist_force_n=0.0, curriculum_stage=3)[0])
        self.assertFalse(should_abort_standup_ppo_v15(EARLY_STOP_MIN_STEPS_15B + 100_000, 0.35, 0.10, assist_force_n=0.0, curriculum_stage=3)[0])
        self.assertTrue(should_abort_standup_ppo_v15(EARLY_STOP_MIN_STEPS_15B + 100_000, 0.14, 0.10, assist_force_n=0.0, curriculum_stage=3)[0])

    def test_04_asymmetric_ac_dexprism_zero_init_and_zero_privilege_deploy(self) -> None:
        # Strictly non-privileged actor obs (96D, ZERO pelvis_z / global xyz / assist_force!)
        actor_params = set(inspect.signature(build_actor_standup_obs_v15).parameters.keys())
        for forbidden in ("pelvis_z", "pelvis_z_m", "base_pos", "global_pos", "xyz", "obstacle_pos", "assist_force", "assist_force_n"):
            self.assertNotIn(forbidden, actor_params)

        q = np.zeros(29, dtype=np.float32)
        q_nom = np.zeros(29, dtype=np.float32)
        a_obs = build_actor_standup_obs_v15(
            q, q, q_nom, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), np.zeros(3, dtype=np.float32), q, 0.5
        )
        self.assertEqual(a_obs.shape, (96,))
        self.assertTrue(np.all(np.isfinite(a_obs)))

        c_obs = build_critic_standup_obs_v15(a_obs, pelvis_z_m=0.40, base_lin_vel_mps=[0.0, 0.0, 0.2], foot_contact_count=2, assist_force_n=110.0)
        self.assertEqual(c_obs.shape, (102,))
        self.assertTrue(np.allclose(c_obs[:96], a_obs))
        self.assertAlmostEqual(float(c_obs[96]), 0.0, places=5)  # (0.40-0.40)/0.40
        self.assertAlmostEqual(float(c_obs[100]), 1.0, places=5)  # 2/2 foot contacts
        self.assertAlmostEqual(float(c_obs[101]), 0.5, places=5)  # 110/220 assist ratio

        # Nominal pose resolution via joint_name_to_idx (permutation invariant, zero hardcoded indices!)
        jmap_std = _make_g1_29_joint_map(permuted=False)
        jmap_perm = _make_g1_29_joint_map(permuted=True)
        lo = np.full(29, -2.5, dtype=np.float32)
        hi = np.full(29, 2.8, dtype=np.float32)
        q_std = resolve_nominal_stand_pose_v15(jmap_std, np.zeros(29), lo, hi, overrides={"left_knee_joint": 0.42})
        q_perm = resolve_nominal_stand_pose_v15(jmap_perm, np.zeros(29), lo, hi, overrides={"left_knee_joint": 0.42})
        self.assertAlmostEqual(float(q_std[jmap_std["left_knee_joint"]]), 0.42, places=5)
        self.assertAlmostEqual(float(q_perm[jmap_perm["left_knee_joint"]]), 0.42, places=5)

        # Wide-range target clip-before-execute hygiene (scale=1.40)
        self.assertAlmostEqual(STANDUP_ACTION_SCALE_15B, 1.40, places=5)
        q_tgt = compute_wide_joint_target_v15(q_std, np.full(29, 5.0, dtype=np.float32), lo, hi)
        self.assertTrue(np.all(q_tgt <= hi + 1e-6))
        self.assertTrue(np.all(q_tgt >= lo - 1e-6))
        self.assertAlmostEqual(compute_phase_clock_v15(87, 0.020, traj_duration_s=3.48), 0.5, places=5)

        # Reward monotonicity
        r_prone = compute_standup_step_reward_v15(
            0.10, -0.10, 0, q, q_std, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, curriculum_stage=3, hold_steps=0, required_hold_steps=50,
        )
        r_stand = compute_standup_step_reward_v15(
            0.76, -0.99, 2, q_std, q_std, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, curriculum_stage=3, hold_steps=40, required_hold_steps=50,
        )
        self.assertGreater(r_stand["total"], r_prone["total"] + 6.0)

        # Static AST verification of AsymmetricStandupACV15 DexPrism zero-init, posture-aware priv_head & zero-privilege deploy
        rl_src = (THIS_DIR / "phase15b_standup_rl.py").read_text(encoding="utf-8")
        for req in (
            "nn.init.zeros_(self.causal_res_adapter[-1].weight)",
            "nn.init.zeros_(self.causal_res_adapter[-1].bias)",
            "res_mu = self.causal_res_adapter(actor_h.detach())",
            "priv_in = torch.cat([actor_h.detach(), critic_extra], dim=-1)",
            "r_act = (mu_priv - base_mu).detach()",
            "l_res = torch.mean((res_mu - r_act) ** 2)",
            "if arr.size != self.actor_obs_dim:",
        ):
            self.assertIn(req, rl_src)
        rl_tree = ast.parse(rl_src)
        ac_cls = next(
            n for n in ast.walk(rl_tree) if isinstance(n, ast.ClassDef) and n.name == "AsymmetricStandupACV15"
        )
        for deploy_method in ("forward_actor_components", "forward_actor", "act_deterministic"):
            m_node = next(n for n in ac_cls.body if isinstance(n, ast.FunctionDef) and n.name == deploy_method)
            refs = {
                getattr(node, "attr", getattr(node, "id", ""))
                for node in ast.walk(m_node)
                if isinstance(node, (ast.Name, ast.Attribute))
            }
            for forbidden_ref in ("priv_head", "critic_net", "critic_obs", "critic_extra"):
                self.assertNotIn(forbidden_ref, refs, f"{deploy_method} must NEVER access {forbidden_ref}!")

        # DexPrism zero-init causal_res_adapter + 100% priv_head removal invariant at blind deploy
        if _HAS_TORCH:
            import torch
            from phase15b_standup_rl import AsymmetricStandupACV15

            ac = AsymmetricStandupACV15(actor_obs_dim=96, critic_obs_dim=102, act_dim=29, hidden=128)
            a_t = torch.from_numpy(a_obs).unsqueeze(0)
            c_t = torch.from_numpy(c_obs).unsqueeze(0)
            deploy_mu, base_mu, res_mu, _ = ac.forward_actor_components(a_t)
            # Zero-initialized causal_res_adapter MUST emit exact 0.0 at init!
            self.assertEqual(float(res_mu.abs().max().item()), 0.0)
            self.assertTrue(torch.allclose(deploy_mu, base_mu, atol=0.0))

            # Training-only DexPrism step works and produces finite distillation loss
            act_sample = torch.zeros((1, 29), dtype=torch.float32)
            out_dp = ac.forward_dexprism_training(a_t, c_t, act_sample)
            self.assertTrue(torch.isfinite(out_dp["l_res"]))
            self.assertTrue(torch.isfinite(out_dp["logp_priv"]))
            (out_dp["l_res"] + out_dp["val"].mean() - out_dp["logp_priv"].mean()).backward()
            self.assertIsNotNone(ac.causal_res_adapter[-1].weight.grad)
            self.assertIsNotNone(ac.priv_head[-1].weight.grad)

            # HARD DEPLOYMENT INVARIANT: act_deterministic ignores priv_head & critic_net 100%!
            ac.eval()
            a_before = ac.act_deterministic(a_obs, torch.device("cpu"))
            with torch.no_grad():
                for p in ac.priv_head.parameters():
                    p.fill_(float("nan"))
                for p in ac.critic_net.parameters():
                    p.fill_(float("nan"))
            a_after = ac.act_deterministic(a_obs, torch.device("cpu"))
            self.assertTrue(np.all(np.isfinite(a_after)))
            self.assertTrue(np.array_equal(a_before, a_after))
            # Rejects 102D privileged obs in blind deployment!
            with self.assertRaises(ValueError):
                ac.act_deterministic(c_obs, torch.device("cpu"))

    def test_05_sci2_4field_vlm_consistency_and_high_mount_camera(self) -> None:
        # High-mount fallen active camera defaults (0.42 m lift, (0.5, 2.0) deg, ZERO pelvis_z param!)
        self.assertAlmostEqual(DEFAULT_FALLEN_NECK_LIFT_M, 0.42, places=4)
        self.assertEqual(DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG, (0.5, 2.0))
        for fn in (is_fallen_for_active_camera, compute_active_head_camera_pose_v15, render_active_stereo_views_mujoco_v15):
            self.assertNotIn("pelvis_z_m", inspect.signature(fn).parameters)

        orig_pos = [0.14, 0.0, 0.42]
        orig_quat = [0.5, 0.5, -0.5, -0.5]
        p_prone = compute_active_head_camera_pose_v15(
            _rot_y(85.0), orig_pos, orig_quat, tilt_deg=85.0, post_sto_recovery=True, pitch_up_deg=0.5
        )
        self.assertEqual(p_prone.camera_mode, "fallen_pitchup_multiview")
        self.assertAlmostEqual(p_prone.world_lift_m, 0.42, places=3)
        self.assertLessEqual(float(np.linalg.norm(p_prone.center_pos_local)), 0.551)
        R_cam_w = _rot_y(85.0) @ quat_wxyz_to_mat3(np.asarray(p_prone.cam_quat_local_wxyz))
        look_w = -R_cam_w[:, 2]
        self.assertGreater(float(look_w[0]), 0.99)
        self.assertAlmostEqual(float(np.linalg.norm(p_prone.baseline_vec_world)), 0.06, places=5)

        p_side = compute_active_head_camera_pose_v15(
            _rot_x(90.0), orig_pos, orig_quat, tilt_deg=90.0, post_sto_recovery=True, pitch_up_deg=2.0
        )
        self.assertGreater(p_side.look_dir_world[0], 0.99)
        self.assertLess(abs(p_side.baseline_vec_world[2]), 1e-5)

        # 4-field VLM prompt & strict deterministic consistency enforcement
        prompt = build_calibrated_clearance_prompt_v15("upright_head")
        for key in ("is_dark_or_blank", "is_featureless_wall", "close_obstacle_present", "clear", "confidence", "blocker_type"):
            self.assertIn(key, prompt)

        # Clean clear JSON -> ok
        ok_res = parse_vlm_clearance_json_v15(
            '{"is_dark_or_blank":false,"is_featureless_wall":false,"close_obstacle_present":false,"clear":true,"confidence":0.91,"blocker_type":"none"}'
        )
        self.assertTrue(ok_res.vlm_ok)
        self.assertEqual(ok_res.status, "ok")
        self.assertFalse(ok_res.consistency_override)

        # Contradictory hazard flags with clear=true MUST FORCE vlm_ok=False!
        for flag, expected_btype in (
            ("is_dark_or_blank", "blackout"),
            ("is_featureless_wall", "matte_wall"),
            ("close_obstacle_present", "obstacle"),
        ):
            payload = {
                "is_dark_or_blank": False,
                "is_featureless_wall": False,
                "close_obstacle_present": False,
                "clear": True,
                "confidence": 0.95,
                "blocker_type": "none",
            }
            payload[flag] = True
            res = parse_vlm_clearance_json_v15(json.dumps(payload))
            self.assertFalse(res.vlm_ok, f"{flag}=True MUST force vlm_ok=False even when clear=True!")
            self.assertEqual(res.status, "unsafe")
            self.assertTrue(res.consistency_override)
            self.assertEqual(res.blocker_type, expected_btype)

        # Missing hazard field or invalid JSON -> fail-closed parse_error
        bad_missing = parse_vlm_clearance_json_v15('{"clear":true,"confidence":0.9,"blocker_type":"none"}')
        self.assertFalse(bad_missing.vlm_ok)
        self.assertEqual(bad_missing.status, "parse_error")
        bad_nonbool = parse_vlm_clearance_json_v15(
            '{"is_dark_or_blank":"no","is_featureless_wall":false,"close_obstacle_present":false,"clear":true,"confidence":0.9,"blocker_type":"none"}'
        )
        self.assertFalse(bad_nonbool.vlm_ok)
        self.assertEqual(bad_nonbool.status, "parse_error")

        # Dual-Gate AND 2x2 truth table
        interlock = DualGateClearanceInterlockV15(phys_cfg=StereoPhysSafeConfig(min_valid_ratio=0.18, clearance_m=1.25))
        tl_far, tr_far = _textured_stereo(disp_px=0, seed=22)
        tl_close, tr_close = _textured_stereo(disp_px=20, seed=11)
        wall = _matte_wall()
        blk = np.zeros((224, 224, 3), dtype=np.uint8)
        v_ok = VLMClearanceResultV15(True, "ok", "none", 0.92, 0.1, is_dark_or_blank=False, is_featureless_wall=False, close_obstacle_present=False, clear_raw=True)
        v_no = VLMClearanceResult(False, "unsafe", "obstacle", 0.95, 0.1)

        self.assertTrue(interlock.evaluate(tl_far, tr_far, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(tl_far, tr_far, vlm_override=v_no).allow_recovery)
        self.assertFalse(interlock.evaluate(wall, wall, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(blk, blk, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(tl_close, tr_close, vlm_override=v_ok).allow_recovery)
        self.assertFalse(
            interlock.evaluate(tl_far, tr_far, aux_stereo_views=[(tl_close, tr_close)], vlm_override=v_ok).allow_recovery
        )
        with self.assertRaises(AssertionError):
            assert_stereo_lr_non_identity(tl_far, tl_far, context="zero_disp")

    def test_06_jepa_cts_support_radius_and_three_gate_diagnostics(self) -> None:
        gate = CTSStereoSupportGate15B()
        train_pairs = [_textured_stereo(disp_px=0, seed=7000 + i) for i in range(10)]
        # Rejects >= 8000 seed leakage!
        with self.assertRaises(ValueError):
            gate.fit_from_safe_frames(train_pairs, train_seeds=[7000] * 9 + [8000])

        meta = gate.fit_from_safe_frames(train_pairs, train_seeds=list(range(7000, 7010)))
        self.assertTrue(meta["all_train_seeds_lt_8000"])
        self.assertEqual(meta["support_size"], 10)
        self.assertGreater(meta["r_cts"], 0.0)

        # In-distribution blind clear texture -> IN support
        clr_l, clr_r = _textured_stereo(disp_px=0, seed=8005)
        r_clr = gate.query(clr_l, clr_r)
        self.assertTrue(r_clr.cts_in_support, f"Expected in-distribution clear frame in support: {r_clr}")

        # Blackout, matte wall, and close obstacle -> OFF support!
        blk = np.zeros((224, 224, 3), dtype=np.uint8)
        wall = _matte_wall()
        cl_l, cl_r = _textured_stereo(disp_px=24, seed=8006)
        self.assertFalse(gate.query(blk, blk).cts_in_support)
        self.assertFalse(gate.query(wall, wall).cts_in_support)
        self.assertFalse(gate.query(cl_l, cl_r).cts_in_support)

        # Interlock exposes cts_in_support & cts_min_dist while keeping PhysSafe AND VLM_OK cleanly separable!
        interlock = DualGateClearanceInterlockV15(phys_cfg=StereoPhysSafeConfig(), cts_gate=gate)
        v_ok = VLMClearanceResultV15(True, "ok", "none", 0.90, 0.1)
        v_no = VLMClearanceResultV15(False, "unsafe", "blackout", 0.95, 0.1, consistency_override=True)
        d_clr = interlock.evaluate(clr_l, clr_r, vlm_override=v_ok)
        self.assertTrue(d_clr.allow_recovery)
        self.assertTrue(d_clr.cts_in_support)
        d_blk = interlock.evaluate(blk, blk, vlm_override=v_no)
        self.assertFalse(d_blk.allow_recovery)
        self.assertFalse(d_blk.cts_in_support)

        summary = summarize_vlm_only_specificity_v15(
            {
                "blackout": [d_blk.__dict__] * 4,
                "matte_wall": [{"phys_safe": False, "vlm_ok": False, "cts_in_support": False, "vlm_result": {}}] * 4,
                "textured_close": [{"phys_safe": False, "vlm_ok": False, "cts_in_support": False, "vlm_result": {}}] * 4,
                "upright_clear_corridor": [d_clr.__dict__] * 4,
                "clear_free_space": [d_clr.__dict__] * 12,
            }
        )
        self.assertEqual(summary["phys_safe_unsafe_refused"]["k"], 12)
        self.assertEqual(summary["vlm_only_unsafe_refused"]["k"], 12)
        self.assertEqual(summary["cts_unsafe_flagged"]["k"], 12)
        self.assertEqual(summary["vlm_consistency_overrides"], 4)

    def test_07_seed_isolation_and_inline_atomic_0600_security(self) -> None:
        assert_seed_isolation_15b(TRAIN_FALL_SEEDS_15B, BLIND_SEEDS_15B)
        self.assertEqual(TRAIN_FALL_SEEDS_15B, list(range(7000, 7024)))
        self.assertEqual(BLIND_SEEDS_15B, list(range(8000, 8012)))
        with self.assertRaises(ValueError):
            assert_seed_isolation_15b([7000, 8000], [8001])
        with self.assertRaises(ValueError):
            assert_seed_isolation_15b([7000], [7999, 8000])
        b, c, p = compute_paired_mcnemar_from_bools_15b([True] * 12, [False] * 12)
        self.assertEqual((b, c), (0, 12))
        self.assertLess(p, 0.001)

        # Local 0o600 secret write + shred + inline atomic snippet execution test
        with tempfile.TemporaryDirectory() as td:
            p1 = write_secret_file_0600(Path(td) / "tok_launch.json", '{"access_token":"dummy"}')
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o600)
            _zero_shred(p1)
            self.assertFalse(p1.exists())

            p2 = write_shm_secret_0600(Path(td) / "tok_runner.json", '{"access_token":"dummy2"}')
            self.assertEqual(stat.S_IMODE(p2.stat().st_mode), 0o600)
            _zero_shred(p2)
            self.assertFalse(p2.exists())

            p3 = _write_temp_secret_after_fetch("conf_payload", prefix="p15b_min_", suffix=".conf")
            self.assertEqual(stat.S_IMODE(p3.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(p3.parent.stat().st_mode), 0o700)
            parent_dir = p3.parent
            _shred_secret_and_parent(p3)
            self.assertFalse(p3.exists())
            self.assertFalse(parent_dir.exists())

            # Execute inline atomic snippet against temp target path
            target = Path(td) / ".rclone_refresh.json"
            payload = '{"access_token":"inline_atomic_15b"}'
            b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(str(target), b64)
            exec(compile(snippet, "<snippet>", "exec"), {})  # noqa: S102
            self.assertTrue(target.is_file())
            self.assertFalse(Path(f"{target}.tmp").exists())
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertEqual(target.read_text(encoding="utf-8"), payload)

        # Verify _refresh_loop uses inline atomic snippet with ZERO $TMPDIR file creation!
        launch_src = (THIS_DIR / "phase15b_colab_launch.py").read_text(encoding="utf-8")
        tree = ast.parse(launch_src)
        refresh_fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_refresh_loop"
        )
        refresh_src = ast.get_source_segment(launch_src, refresh_fn) or ""
        self.assertIn("build_remote_shm_write_0600_snippet", refresh_src)
        self.assertNotIn("_write_temp_secret_after_fetch", refresh_src)
        self.assertNotIn("upload", refresh_src)

        self.assertEqual(POST_STOP_CU_SETTLE_S, 5.0)
        for req in (
            "os.O_WRONLY | os.O_CREAT | os.O_TRUNC",
            "0o600",
            "os.replace",
            "stop_evt.wait(60.0)",
            'tag="p15b_runner"',
            "Embodied_AI_Cloud/runs/phase15_b",
            '"--force"',
            "time.sleep(POST_STOP_CU_SETTLE_S)",
        ):
            self.assertIn(req, launch_src)

        runner_src = (THIS_DIR / "phase15b_colab_runner.py").read_text(encoding="utf-8")
        for req in (
            "os.O_WRONLY | os.O_CREAT | os.O_TRUNC",
            "0o600",
            "upload_ok",
            "unassign_runtime",
            "Embodied_AI_Cloud/runs/phase15_b",
            "stop_and_save",
            "start_ts = time.monotonic()",
        ):
            self.assertIn(req, runner_src)

        eval_src = (THIS_DIR / "phase15b_eval.py").read_text(encoding="utf-8")
        eval_doc = ast.get_docstring(ast.parse(eval_src)) or ""
        eval_code = eval_src.replace(eval_doc, "", 1)
        for req in (
            "assert_seed_isolation_15b",
            "evaluate_standup_hold_v15",
            '"head_accel_proxy": "torso_imu_substep"',
            "assert_stereo_lr_non_identity",
            "DualGateClearanceInterlockV15",
            "CTSStereoSupportGate15B",
            "should_abort_standup_ppo_v15",
            "verify_safety_fsm_unchanged_13b",
            "compute_ppo_rollout_horizon_15b",
            "should_record_episode_stat_15b",
            "np.allclose(env.data.xfrc_applied, 0.0",
            "assist_force_n=0.0",
            "forward_dexprism_training",
            # P0-1: detached old_lp_priv_t + log-ratio clamp [-15.0, 15.0] on BOTH ratio & ratio_priv
            'old_lp_priv_t = ac.forward_dexprism_training(a_obs_t, c_obs_t, act_t)["logp_priv"]',
            'ratio = torch.exp(torch.clamp(out_dp["logp"] - old_lp_t[idx_b], -15.0, 15.0))',
            'ratio_priv = torch.exp(torch.clamp(out_dp["logp_priv"] - old_lp_priv_t[idx_b], -15.0, 15.0))',
            # P1-1: world-frame torso angular velocity cvel[torso_bid, 0:3] passed to HoST assist wrench
            "torso_ang_vel_w = env.data.cvel[env.torso_bid, 0:3].astype(np.float64)",
            "ang_vel_world_rad_s=torso_ang_vel_w",
            # P2-1: budget-scaled early-stop check window
            "early_stop_check_steps = min(EARLY_STOP_MIN_STEPS_15B, int(0.80 * ppo_steps))",
            'context=f"upright_clear_seed_{ep_seed}", min_diff=1e-3',
            'context=f"fallen_multiview_seed_{ep_seed}", min_diff=1e-3',
            'context=f"textured_close_seed_{ep_seed}", min_diff=0.5',
        ):
            self.assertIn(req, eval_code)
        # P1-1 negative guard: NEVER pass body-frame gyro_c or qvel[3:6] to compute_host_assist_wrench_v15
        self.assertNotIn("ang_vel_world_rad_s=gyro_c", eval_code)
        self.assertNotIn("ang_vel_world_rad_s=env.data.qvel[3:6]", eval_code)
        # P0-1 negative guard: NEVER reuse causal old_lp_t for ratio_priv
        self.assertNotIn('out_dp["logp_priv"] - old_lp_t[idx_b]', eval_code)

    def test_08_preview_render_and_launcher_dry_run(self) -> None:
        rep = {
            "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
            "physics_timestep_s": 0.002,
            "standup_policy_step_dt_s": 0.020,
            "head_accel_proxy": "torso_imu_substep",
            "wilcoxon_hic15_qdd_vs_baseline_p": 0.000488,
            "wilcoxon_hic15_qdd_vs_naive_p": 0.000488,
            "blind_post_sto_start_pelvis_z_m": [0.095] * 12,
            "suite_b_hard_summary": {
                "qdd_seated_mrc_v15": {"hp_wilson95": {"pct": 100.0, "ci95_low_pct": 75.8, "ci95_high_pct": 100.0}, "mean_hic15": 16.0},
                "adaptive_capture_point_v15": {"hp_wilson95": {"pct": 66.7, "ci95_low_pct": 39.1, "ci95_high_pct": 86.2}, "mean_hic15": 28.4},
                "qdd_unbraked_baseline": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 42.1},
                "naive_instant_cut": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 104.5},
            },
            "stage4_specificity": {
                "assist_force_blind_verified_zero": True,
                "blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
                "matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
                "textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
                "upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
                "clear_free_space_accepted": {"k": 12, "n": 12, "pct": 100.0},
                "cleared_recovered_rl_standup": {"k": 9, "n": 12, "pct": 75.0, "ci95_low_pct": 46.8, "ci95_high_pct": 91.1},
                "blind_rl_standup_unconditional": {"k": 9, "n": 12, "pct": 75.0},
                "phys_safe_unsafe_refused": {"k": 12, "n": 12, "pct": 100.0},
                "vlm_only_blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
                "vlm_only_matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
                "vlm_only_textured_close_refused": {"k": 3, "n": 4, "pct": 75.0},
                "vlm_only_unsafe_refused": {"k": 11, "n": 12, "pct": 91.7},
                "vlm_only_upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
                "vlm_only_fallen_clear_accepted": {"k": 12, "n": 12, "pct": 100.0},
                "cts_unsafe_flagged": {"k": 11, "n": 12, "pct": 91.7},
            },
            "standup_ppo": {
                "total_env_steps": 4_000_000,
                "step_dt_s": 0.020,
                "baseline_start_z_m": 0.094,
                "assist_force_blind_verified_zero": True,
                "aborted_reason": "",
                "history": [
                    {"env_steps": 100_000, "curriculum_stage": 1, "assist_force_max_n": 220.0, "mean_max_pelvis_z_m": 0.58},
                    {"env_steps": 1_400_000, "curriculum_stage": 2, "assist_force_max_n": 210.0, "mean_max_pelvis_z_m": 0.74},
                    {"env_steps": 2_200_000, "curriculum_stage": 2, "assist_force_max_n": 90.0, "mean_max_pelvis_z_m": 0.73},
                    {"env_steps": 2_900_000, "curriculum_stage": 3, "assist_force_max_n": 0.0, "mean_max_pelvis_z_m": 0.71},
                    {"env_steps": 4_000_000, "curriculum_stage": 3, "assist_force_max_n": 0.0, "mean_max_pelvis_z_m": 0.76},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            png = render_preview_15b(rep, Path(td) / "p15b_preview.png")
            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 10_000)
            self.assertLess(png.stat().st_size, 1_000_000)

        out = subprocess.check_output(
            [sys.executable, str(THIS_DIR / "phase15b_colab_launch.py"), "--dry-run"], text=True
        )
        doc = json.loads(out)
        self.assertTrue(doc["dry_run"])
        self.assertTrue(doc["tarball_ok"])
        self.assertEqual(doc["gpu"], "L4")
        self.assertEqual(doc["fallback_gpu"], "T4")
        self.assertTrue(doc["high_mem"])
        self.assertEqual(doc["ppo_steps"], 4_000_000)
        self.assertEqual(doc["cu_budget"], 30.0)
        self.assertEqual(doc["drive_target"], "gdrive:Embodied_AI_Cloud/runs/phase15_b")


if __name__ == "__main__":
    unittest.main()
