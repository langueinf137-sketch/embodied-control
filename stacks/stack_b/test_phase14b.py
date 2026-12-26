#!/usr/bin/env python3
"""Mac CPU Unit Tests for Phase 14B (P1-5 step_dt & Seed Isolation, P1-6 Multi-View AND Interlock,
P1-7 Dynamic-Baseline HoST Curriculum PPO, P2 0o600 Security & Preview).
"""

from __future__ import annotations

import ast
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
from phase14b_colab_launch import _zero_shred, write_secret_file_0600  # noqa: E402
from phase14b_colab_runner import write_shm_secret_0600  # noqa: E402
from phase14b_eval import (  # noqa: E402
    BLIND_SEEDS_14B,
    TRAIN_FALL_SEEDS_14B,
    assert_seed_isolation_14b,
    compute_paired_mcnemar_from_bools,
    compute_ppo_rollout_horizon_14b,
    evaluate_standup_hold_v14,
    should_record_episode_stat_14b,
)
from phase14b_interlock import (  # noqa: E402
    DEFAULT_FALLEN_NECK_LIFT_M,
    DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG,
    DualGateClearanceInterlockV14,
    assert_stereo_lr_non_identity,
    build_calibrated_clearance_prompt_v14,
    compute_active_head_camera_pose,
    is_fallen_for_active_camera,
    parse_vlm_clearance_json_v14,
    quat_wxyz_to_mat3,
    render_active_stereo_views_mujoco,
)
from phase14b_make_preview import render_preview_14b  # noqa: E402
from phase14b_standup_rl import (  # noqa: E402
    StandupKeyframePriorV14,
    build_nonprivileged_standup_obs_v14,
    compute_phase_clock_v14,
    compute_residual_joint_target_v14,
    compute_standup_step_reward_v14,
    select_curriculum_stage_v14,
    should_abort_standup_ppo_v14,
)


def _textured_stereo(disp_px: int, h: int = 224, w: int = 224, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    small = rng.integers(30, 230, size=(h // 4, (w + disp_px + 20) // 4, 3), dtype=np.uint8)
    canvas = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)
    left = canvas[:, disp_px : disp_px + w, :].copy()
    right = canvas[:, 0:w, :].copy()
    return left, right


def _matte_wall(h: int = 224, w: int = 224) -> np.ndarray:
    gx = np.linspace(-8.0, 8.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-5.0, 5.0, h, dtype=np.float32)[:, None]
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


class TestPhase14B(unittest.TestCase):
    def test_01_safety_fsm_immutable_sha(self) -> None:
        sha = verify_safety_fsm_unchanged_13b()
        self.assertEqual(sha, "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1")

    def test_02_p1_5a_exact_step_dt_hold_timer(self) -> None:
        # 50 steps @ 0.008 s = 0.40 s -> MUST be False (kills 13B's 50 * 0.02 bug!)
        ok_50, dur_50 = evaluate_standup_hold_v14(50, 0.008)
        self.assertFalse(ok_50)
        self.assertAlmostEqual(dur_50, 0.40, places=5)

        # 124 steps @ 0.008 s = 0.992 s -> still False
        ok_124, dur_124 = evaluate_standup_hold_v14(124, 0.008)
        self.assertFalse(ok_124)
        self.assertAlmostEqual(dur_124, 0.992, places=5)

        # 125 steps @ 0.008 s = 1.000 s -> True!
        ok_125, dur_125 = evaluate_standup_hold_v14(125, 0.008)
        self.assertTrue(ok_125)
        self.assertAlmostEqual(dur_125, 1.000, places=5)

        with self.assertRaises(ValueError):
            evaluate_standup_hold_v14(125, 0.0)

        # Static AST check: phase14b_eval.py code must NOT contain hardcoded `hold_steps * 0.02`
        eval_src = (THIS_DIR / "phase14b_eval.py").read_text(encoding="utf-8")
        doc = ast.get_docstring(ast.parse(eval_src)) or ""
        code_only = eval_src.replace(doc, "", 1)
        self.assertNotIn("hold_steps * 0.02", code_only)
        self.assertIn("evaluate_standup_hold_v14", code_only)

    def test_03_p1_5b_strict_seed_isolation(self) -> None:
        assert_seed_isolation_14b(TRAIN_FALL_SEEDS_14B, BLIND_SEEDS_14B)
        self.assertEqual(TRAIN_FALL_SEEDS_14B, list(range(7000, 7024)))
        self.assertEqual(BLIND_SEEDS_14B, list(range(8000, 8012)))
        self.assertLess(max(TRAIN_FALL_SEEDS_14B), 8000)
        self.assertGreaterEqual(min(BLIND_SEEDS_14B), 8000)
        self.assertTrue(set(TRAIN_FALL_SEEDS_14B).isdisjoint(set(BLIND_SEEDS_14B)))

        # Leakage rejections
        with self.assertRaises(ValueError):
            assert_seed_isolation_14b([7000, 8000], [8001, 8002])
        with self.assertRaises(ValueError):
            assert_seed_isolation_14b([7000, 7001], [7999, 8000])
        with self.assertRaises(ValueError):
            assert_seed_isolation_14b([7000, 7001], [7001, 8000])

        # Exact paired McNemar sanity
        b, c, p = compute_paired_mcnemar_from_bools([True] * 12, [False] * 12)
        self.assertEqual((b, c), (0, 12))
        self.assertLess(p, 0.001)

    def test_04_p1_6_dual_gate_and_truth_table_and_calibrated_vlm(self) -> None:
        cfg = StereoPhysSafeConfig(min_valid_ratio=0.18, clearance_m=1.25)
        interlock = DualGateClearanceInterlockV14(phys_cfg=cfg)

        blk = np.zeros((224, 224, 3), dtype=np.uint8)
        wall = _matte_wall()
        tl_close, tr_close = _textured_stereo(disp_px=20, seed=11)
        tl_far, tr_far = _textured_stereo(disp_px=0, seed=22)

        v_ok = VLMClearanceResult(True, "ok", "none", 0.92, 0.1)
        v_no = VLMClearanceResult(False, "unsafe", "obstacle", 0.95, 0.1)
        v_to = VLMClearanceResult(False, "timeout", "vlm_timeout", 0.0, 15.0)
        v_pe = VLMClearanceResult(False, "parse_error", "invalid_json", 0.0, 0.2)

        # Full 2x2 PhysSafe x VLM_OK AND truth table
        d_tt = interlock.evaluate(tl_far, tr_far, camera_mode="upright_head", vlm_override=v_ok)
        self.assertTrue(d_tt.allow_recovery)
        self.assertEqual(d_tt.decision, "ALLOW")
        self.assertEqual(d_tt.camera_mode, "upright_head")

        self.assertFalse(interlock.evaluate(tl_far, tr_far, vlm_override=v_no).allow_recovery)
        self.assertFalse(interlock.evaluate(wall, wall, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(wall, wall, vlm_override=v_no).allow_recovery)

        # Blackout, close obstacle, timeout, parse_error, and unattached VLM all fail closed
        self.assertFalse(interlock.evaluate(blk, blk, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(tl_close, tr_close, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(tl_far, tr_far, vlm_override=v_to).allow_recovery)
        self.assertFalse(interlock.evaluate(tl_far, tr_far, vlm_override=v_pe).allow_recovery)
        self.assertFalse(interlock.evaluate(tl_far, tr_far).allow_recovery)

        # Multi-view fail-closed: clear primary + blocked secondary MUST refuse!
        d_mv_bad = interlock.evaluate(
            tl_far,
            tr_far,
            camera_mode="fallen_pitchup_multiview",
            aux_stereo_views=[(tl_close, tr_close)],
            vlm_override=v_ok,
        )
        self.assertFalse(d_mv_bad.allow_recovery)
        self.assertFalse(d_mv_bad.phys_safe)
        self.assertEqual(d_mv_bad.camera_telemetry["n_views_evaluated"], 2)

        # Multi-view both clear + VLM ok -> ALLOW
        d_mv_ok = interlock.evaluate(
            tl_far,
            tr_far,
            camera_mode="fallen_pitchup_multiview",
            aux_stereo_views=[(tl_far, tr_far)],
            vlm_override=v_ok,
        )
        self.assertTrue(d_mv_ok.allow_recovery)
        self.assertEqual(d_mv_ok.camera_mode, "fallen_pitchup_multiview")

        # Calibrated prompt & strict JSON parser
        p_up = build_calibrated_clearance_prompt_v14("upright_head")
        p_fl = build_calibrated_clearance_prompt_v14("fallen_pitchup_multiview")
        self.assertIn("synthetic/simulation", p_up)
        self.assertIn("1.25 m", p_up)
        self.assertIn("horizon-levelled", p_fl)
        ok1, st1, c1, b1 = parse_vlm_clearance_json_v14('<think>open floor</think>{"clear":true,"confidence":0.91,"blocker_type":"none"}')
        self.assertTrue(ok1)
        self.assertEqual((st1, b1), ("ok", "none"))
        self.assertAlmostEqual(c1, 0.91, places=2)
        ok_low, _, _, _ = parse_vlm_clearance_json_v14('{"clear":true,"confidence":0.40,"blocker_type":"none"}')
        self.assertFalse(ok_low)
        ok_bad, st_bad, _, _ = parse_vlm_clearance_json_v14("no json here")
        self.assertFalse(ok_bad)
        self.assertEqual(st_bad, "parse_error")

        # Non-identity stereo L/R check
        with self.assertRaises(AssertionError):
            assert_stereo_lr_non_identity(tl_far, tl_far, context="identical_bug")
        self.assertGreater(assert_stereo_lr_non_identity(tl_close, tr_close, context="valid_stereo"), 0.5)

    def test_05_p1_6_fallen_active_pitchup_camera_transform(self) -> None:
        orig_pos = [0.14, 0.0, 0.42]
        orig_quat = [0.5, 0.5, -0.5, -0.5]  # nominal upright camera quat

        # P1-1: Verify lowered pitch-up angles (0.5, 2.0) deg & 0.38 m neck lift for higher floor ROI texture
        self.assertEqual(DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG, (0.5, 2.0))
        self.assertAlmostEqual(DEFAULT_FALLEN_NECK_LIFT_M, 0.38, places=4)

        # P1-2: Strictly non-privileged camera mode switch (ZERO pelvis_z_m parameter!)
        for fn in (is_fallen_for_active_camera, compute_active_head_camera_pose, render_active_stereo_views_mujoco):
            self.assertNotIn("pelvis_z_m", inspect.signature(fn).parameters)

        self.assertFalse(is_fallen_for_active_camera(tilt_deg=12.0, post_sto_recovery=False))
        self.assertTrue(is_fallen_for_active_camera(tilt_deg=78.0, post_sto_recovery=False))
        self.assertTrue(is_fallen_for_active_camera(tilt_deg=15.0, post_sto_recovery=True))

        # Upright mode preserves nominal head camera
        p_up = compute_active_head_camera_pose(np.eye(3), orig_pos, orig_quat, tilt_deg=5.0, post_sto_recovery=False)
        self.assertEqual(p_up.camera_mode, "upright_head")
        self.assertEqual(p_up.world_lift_m, 0.0)

        # Prone torso pitched forward 85 deg: active pitch-up looks ahead along +x, slightly upward (+0.5 deg)!
        R_prone = _rot_y(85.0)
        p_prone = compute_active_head_camera_pose(
            R_prone, orig_pos, orig_quat, tilt_deg=85.0, post_sto_recovery=True, pitch_up_deg=0.5
        )
        self.assertEqual(p_prone.camera_mode, "fallen_pitchup_multiview")
        # Verify world optical axis via full forward transform R_torso @ R_cam_local
        R_cam_w = R_prone @ quat_wxyz_to_mat3(np.asarray(p_prone.cam_quat_local_wxyz))
        look_w = -R_cam_w[:, 2]
        self.assertGreater(float(look_w[0]), 0.99, f"Expected forward +x look_w, got {look_w}")
        self.assertAlmostEqual(float(look_w[2]), math.sin(math.radians(0.5)), places=4)
        self.assertGreaterEqual(p_prone.world_lift_m, 0.35)
        self.assertLessEqual(float(np.linalg.norm(p_prone.center_pos_local)), 0.551)
        # Verify horizontal 6 cm stereo baseline
        b_vec = np.asarray(p_prone.baseline_vec_world)
        self.assertAlmostEqual(float(np.linalg.norm(b_vec)), 0.06, places=5)
        self.assertLess(abs(float(b_vec[2])), 1e-5)

        # Side-lying 90 deg roll: singularity-free horizontal heading & horizontal baseline!
        R_side = _rot_x(90.0)
        p_side = compute_active_head_camera_pose(
            R_side, orig_pos, orig_quat, tilt_deg=90.0, post_sto_recovery=True, pitch_up_deg=2.0
        )
        self.assertEqual(p_side.camera_mode, "fallen_pitchup_multiview")
        self.assertGreater(p_side.look_dir_world[0], 0.99)
        self.assertLess(abs(p_side.baseline_vec_world[2]), 1e-5)
        self.assertAlmostEqual(float(np.linalg.norm(p_side.baseline_vec_world)), 0.06, places=5)

    def test_06_p1_7_dynamic_baseline_obs_keyframe_prior_and_curriculum(self) -> None:
        # (a) Dynamic baseline_start_z early-stop guard (fixes 13B 0.30 m false abort!)
        ab_early, _ = should_abort_standup_ppo_v14(802_816, 0.256, 0.093)
        self.assertFalse(ab_early, "Must NOT abort before 1.2M check window")
        ab_climb, msg_climb = should_abort_standup_ppo_v14(1_300_000, 0.256, 0.093)
        self.assertFalse(ab_climb, f"Climbing 0.093 -> 0.256 m (+0.163 m) must NOT abort! msg={msg_climb}")
        ab_flat, _ = should_abort_standup_ppo_v14(1_300_000, 0.140, 0.093)
        self.assertTrue(ab_flat, "Truly flat climb (+0.047 m < 0.08 m) after 1.2M steps MUST abort")

        # (b) Strictly non-privileged obs signature & shape check (ZERO pelvis_z / global xyz!)
        obs_params = set(inspect.signature(build_nonprivileged_standup_obs_v14).parameters.keys())
        for forbidden in ("pelvis_z", "pelvis_z_m", "base_pos", "global_pos", "xyz", "obstacle_pos"):
            self.assertNotIn(forbidden, obs_params)
        q = np.zeros(29, dtype=np.float32)
        obs = build_nonprivileged_standup_obs_v14(
            q, q, q, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), np.zeros(3, dtype=np.float32), q, 0.5
        )
        self.assertEqual(obs.shape, (3 * 29 + 9,))
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertAlmostEqual(float(obs[-3]), 0.5, places=5)
        self.assertAlmostEqual(float(obs[-2]), 1.0, places=5)  # sin(pi * 0.5)

        # (c) Keyframe action-prior permutation invariance & residual clipping bounds
        jmap_std = _make_g1_29_joint_map(permuted=False)
        jmap_perm = _make_g1_29_joint_map(permuted=True)
        q_stand = np.zeros(29, dtype=np.float32)
        lo = np.full(29, -2.5, dtype=np.float32)
        hi = np.full(29, 2.8, dtype=np.float32)
        pr_std = StandupKeyframePriorV14(jmap_std, q_stand, lo, hi)
        pr_perm = StandupKeyframePriorV14(jmap_perm, q_stand, lo, hi)

        p0_std = pr_std.evaluate(0.0)
        p0_perm = pr_perm.evaluate(0.0)
        self.assertAlmostEqual(float(p0_std[jmap_std["left_knee_joint"]]), 2.25, places=4)
        self.assertAlmostEqual(float(p0_perm[jmap_perm["left_knee_joint"]]), 2.25, places=4)
        self.assertAlmostEqual(float(p0_perm[jmap_perm["left_hip_pitch_joint"]]), -1.75, places=4)
        p1_std = pr_std.evaluate(1.0)
        self.assertTrue(np.allclose(p1_std, q_stand, atol=1e-5))

        q_tgt = compute_residual_joint_target_v14(p0_std, np.full(29, 10.0, dtype=np.float32), lo, hi, delta_scale=0.75)
        self.assertTrue(np.all(q_tgt <= hi + 1e-6))
        self.assertTrue(np.all(q_tgt >= lo - 1e-6))
        self.assertAlmostEqual(compute_phase_clock_v14(200, 0.008, traj_duration_s=3.2), 0.5, places=5)

        # (d) 3-stage curriculum transitions & reward monotonicity
        self.assertEqual(select_curriculum_stage_v14(50_000, 0.22, 0.10).stage, 1)
        self.assertEqual(select_curriculum_stage_v14(150_000, 0.45, 0.10).stage, 2)
        self.assertEqual(select_curriculum_stage_v14(500_000, 0.65, 0.10).stage, 3)
        self.assertEqual(select_curriculum_stage_v14(1_100_000, 0.35, 0.10).stage, 3)

        r_prone = compute_standup_step_reward_v14(
            0.10, -0.10, 0, q, p0_std, q, q, q, np.zeros(3, dtype=np.float32), baseline_start_z_m=0.10, curriculum_stage=3
        )
        r_stand = compute_standup_step_reward_v14(
            0.76, -0.99, 2, q_stand, p1_std, q, q, q, np.zeros(3, dtype=np.float32), baseline_start_z_m=0.10, curriculum_stage=3, hold_steps=100
        )
        self.assertGreater(r_stand["total"], r_prone["total"] + 5.0)
        self.assertGreater(r_stand["r_stand_bonus"], 0.0)
        self.assertGreater(r_stand["r_hold"], 0.0)

    def test_07_p2_secret_0600_and_static_security_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = write_secret_file_0600(Path(td) / "tok_launch.json", '{"access_token":"dummy"}')
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o600)
            _zero_shred(p1)
            self.assertFalse(p1.exists())

            p2 = write_shm_secret_0600(Path(td) / "tok_runner.json", '{"access_token":"dummy2"}')
            self.assertEqual(stat.S_IMODE(p2.stat().st_mode), 0o600)
            _zero_shred(p2)
            self.assertFalse(p2.exists())

        launch_src = (THIS_DIR / "phase14b_colab_launch.py").read_text(encoding="utf-8")
        for req in (
            "os.O_WRONLY | os.O_CREAT | os.O_TRUNC",
            "0o600",
            "stop_evt.wait(60.0)",
            'tag="p14b_runner"',
            "Embodied_AI_Cloud/runs/phase14_b",
            '"--force"',
            "os.path.exists(p) and os.chmod(p, 0o600)",
        ):
            self.assertIn(req, launch_src)

        runner_src = (THIS_DIR / "phase14b_colab_runner.py").read_text(encoding="utf-8")
        for req in (
            "os.O_WRONLY | os.O_CREAT | os.O_TRUNC",
            "0o600",
            "upload_ok",
            "unassign_runtime",
            "Embodied_AI_Cloud/runs/phase14_b",
            "stop_and_save",
            "start_ts = time.monotonic()",
        ):
            self.assertIn(req, runner_src)

        eval_src = (THIS_DIR / "phase14b_eval.py").read_text(encoding="utf-8")
        eval_doc = ast.get_docstring(ast.parse(eval_src)) or ""
        eval_code = eval_src.replace(eval_doc, "", 1)
        for req in (
            "assert_seed_isolation_14b",
            "evaluate_standup_hold_v14",
            '"head_accel_proxy": "torso_imu_substep"',
            "assert_stereo_lr_non_identity",
            "DualGateClearanceInterlockV14",
            "should_abort_standup_ppo_v14",
            "verify_safety_fsm_unchanged_13b",
            "compute_ppo_rollout_horizon_14b",
            "should_record_episode_stat_14b",
            "quat_rotate_inverse_wxyz(env.data.qpos[3:7], GRAVITY_VEC)",
            'context=f"upright_clear_seed_{ep_seed}", min_diff=1e-3',
            'context=f"fallen_multiview_seed_{ep_seed}", min_diff=1e-3',
            'context=f"textured_close_seed_{ep_seed}", min_diff=0.5',
        ):
            self.assertIn(req, eval_code)
        for bad in ("horizon = 640", "pelvis_z_m="):
            self.assertNotIn(bad, eval_code)

    def test_09_p0_1_horizon_alignment_and_zero_stub_dilution(self) -> None:
        # P0-1 regression: horizon must be an exact multiple of ep_max_steps (625 @ 0.008 s -> 0 stub steps!)
        ep_max_steps, horizon = compute_ppo_rollout_horizon_14b(0.008)
        self.assertEqual(ep_max_steps, 625)
        self.assertEqual(horizon, 625)
        self.assertEqual(horizon % ep_max_steps, 0)
        ep2, h2 = compute_ppo_rollout_horizon_14b(0.008, episodes_per_worker_iter=2)
        self.assertEqual((ep2, h2), (625, 1250))
        self.assertEqual(h2 % ep2, 0)

        # Simulate a rollout with 1 full episode (625 steps, max_z=0.75) + hypothetical 15-step stub (max_z=0.10)
        # Verify stub episodes are NEVER appended to max_zs or ep_recs!
        sim_segments = [(625, 0.75, True), (15, 0.10, False)]
        recorded_mz = [mz for steps, mz, _ in sim_segments if should_record_episode_stat_14b(steps, ep_max_steps)]
        recorded_rec = [rec for steps, _, rec in sim_segments if should_record_episode_stat_14b(steps, ep_max_steps)]
        self.assertEqual(recorded_mz, [0.75])
        self.assertEqual(recorded_rec, [True])
        self.assertFalse(should_record_episode_stat_14b(15, 625))
        self.assertFalse(should_record_episode_stat_14b(624, 625))
        self.assertTrue(should_record_episode_stat_14b(625, 625))

    def test_08_preview_smoke_and_launcher_dry_run(self) -> None:
        rep = {
            "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
            "physics_timestep_s": 0.002,
            "policy_step_dt_s": 0.008,
            "head_accel_proxy": "torso_imu_substep",
            "wilcoxon_hic15_qdd_vs_baseline_p": 0.0049,
            "wilcoxon_hic15_qdd_vs_naive_p": 0.000488,
            "blind_post_sto_start_pelvis_z_m": [0.095] * 12,
            "suite_b_hard_summary": {
                "qdd_seated_mrc_v14": {"hp_wilson95": {"pct": 100.0, "ci95_low_pct": 75.8, "ci95_high_pct": 100.0}, "mean_hic15": 16.2},
                "adaptive_capture_point_v14": {"hp_wilson95": {"pct": 66.7, "ci95_low_pct": 39.1, "ci95_high_pct": 86.2}, "mean_hic15": 28.4},
                "qdd_unbraked_baseline": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 42.1},
                "naive_instant_cut": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 104.5},
            },
            "stage4_specificity": {
                "blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
                "matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
                "textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
                "upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
                "clear_free_space_accepted": {"k": 11, "n": 12, "pct": 91.7},
                "cleared_recovered_rl_standup": {"k": 9, "n": 12, "pct": 75.0, "ci95_low_pct": 46.8, "ci95_high_pct": 91.1},
            },
            "standup_ppo": {
                "total_env_steps": 2_000_000,
                "step_dt_s": 0.008,
                "baseline_start_z_m": 0.094,
                "aborted_reason": "",
                "history": [
                    {"env_steps": 50_000, "curriculum_stage": 1, "mean_max_pelvis_z_m": 0.24},
                    {"env_steps": 500_000, "curriculum_stage": 2, "mean_max_pelvis_z_m": 0.48},
                    {"env_steps": 1_100_000, "curriculum_stage": 3, "mean_max_pelvis_z_m": 0.68},
                    {"env_steps": 2_000_000, "curriculum_stage": 3, "mean_max_pelvis_z_m": 0.76},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            png = render_preview_14b(rep, Path(td) / "p14b_preview.png")
            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 10_000)
            self.assertLess(png.stat().st_size, 1_000_000)

        out = subprocess.check_output(
            [sys.executable, str(THIS_DIR / "phase14b_colab_launch.py"), "--dry-run"], text=True
        )
        doc = json.loads(out)
        self.assertTrue(doc["dry_run"])
        self.assertTrue(doc["tarball_ok"])
        self.assertEqual(doc["gpu"], "L4")
        self.assertEqual(doc["fallback_gpu"], "T4")
        self.assertEqual(doc["ppo_steps"], 2_000_000)
        self.assertEqual(doc["cu_budget"], 30.0)
        self.assertEqual(doc["drive_target"], "gdrive:Embodied_AI_Cloud/runs/phase14_b")


if __name__ == "__main__":
    unittest.main()
