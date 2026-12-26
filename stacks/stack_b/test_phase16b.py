#!/usr/bin/env python3
"""Mac CPU Unit Tests for Phase 16B (G1-16 6.0 s Balanced HoST RL + TRI-16 Active Tri-Gate + PacedDriveUploader16B)."""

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
from typing import Any, Dict, List
from unittest import mock

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b  # noqa: E402
from phase13b_interlock import PhysSafeResult, StereoPhysSafeConfig, VLMClearanceResult  # noqa: E402
from phase16b_colab_launch import (  # noqa: E402
    DEFAULT_MAX_WALL_S_16B,
    DEFAULT_PPO_STEPS_16B,
    DEFAULT_TIMEOUT_S_16B,
    POST_STOP_CU_SETTLE_S,
    _shred_secret_and_parent,
    _write_temp_secret_after_fetch,
    _zero_shred,
    build_remote_shm_write_0600_snippet,
    write_secret_file_0600,
)
from phase16b_colab_runner import (  # noqa: E402
    INTER_FILE_SLEEP_S_16B,
    OUTER_UPLOAD_COOLDOWN_S_16B,
    OUTER_UPLOAD_RETRY_ROUNDS_16B,
    RATE_LIMIT_BACKOFF_SCHEDULE_S_16B,
    PacedDriveUploader16B,
    write_shm_secret_0600,
)
from phase16b_eval import (  # noqa: E402
    BLIND_POSTURE_HP_CRITERION_16B,
    BLIND_SEEDS_16B,
    POSTURE_HARNESS_CANDIDATES_16B,
    TRAIN_FALL_SEEDS_16B,
    _evaluate_standup_rollout_blind_16b,
    _harvest_posture_targeted_suite_b_16b,
    assert_seed_isolation_16b,
    compute_paired_mcnemar_from_bools_16b,
    compute_ppo_rollout_horizon_16b,
    evaluate_standup_hold_v16,
    format_exact_pvalue_16b,
    should_record_episode_stat_16b,
    summarize_posture_breakdown_16b,
    target_posture_for_index_16b,
)
from phase16b_interlock import (  # noqa: E402
    CTSStereoSupportGate15B,
    CTSSupportResult15B,
    TriGateClearanceInterlockV16,
    VLMClearanceResultV15,
    summarize_tri_gate_specificity_v16,
)
from phase16b_make_preview import (  # noqa: E402
    HP_CRITERION_LABEL_16B,
    HP_YLABEL_16B,
    balanced_title_prefix_16b,
    compute_stage3_log_stats_16b,
    format_stage_label_16b,
    is_balanced_50_50_16b,
    posture_bucket_disclosure_16b,
    render_preview_16b,
)
from phase16b_standup_rl import (  # noqa: E402
    EARLY_STOP_MIN_STEPS_16B,
    HOST_ASSIST_MAX_FORCE_N_16B,
    HOST_STAGE1_END_FORCE_N_16B,
    HOST_STAGE1_END_FRAC_16B,
    HOST_STAGE2_END_FRAC_16B,
    STANDUP_DECIMATION_16B,
    STANDUP_DEFAULT_PPO_STEPS_16B,
    STANDUP_EPISODE_DURATION_S_16B,
    STANDUP_TRAJ_DURATION_S_16B,
    _HAS_TORCH,
    BalancedPostureSnapshotSampler16B,
    build_actor_standup_obs_v16,
    build_critic_standup_obs_v16,
    classify_posture_bucket_imu_16b,
    compute_host_assist_cap_v16,
    compute_host_assist_force_v16,
    compute_host_assist_wrench_v16,
    compute_phase_clock_v16,
    compute_standup_step_reward_v16,
    should_abort_standup_ppo_v16,
    summarize_posture_pool_16b,
)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def _quat_from_rot_x(deg: float) -> np.ndarray:
    """Unit quaternion (w, x, y, z) for pure roll rotation around body +X."""
    half = math.radians(deg) * 0.5
    return np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float32)


def _quat_from_rot_y(deg: float) -> np.ndarray:
    """Unit quaternion (w, x, y, z) for pure pitch rotation around body +Y."""
    half = math.radians(deg) * 0.5
    return np.array([math.cos(half), 0.0, math.sin(half), 0.0], dtype=np.float32)


def _make_fake_snap(pitch_deg: float, pelvis_z: float = 0.10, *, roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    sq = np.zeros(36, dtype=np.float64)
    sq[2] = float(pelvis_z)
    q = _quat_mul(_quat_from_rot_x(roll_deg), _quat_from_rot_y(pitch_deg))
    sq[3:7] = q.astype(np.float64)
    sqd = np.zeros(35, dtype=np.float64)
    return sq, sqd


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


class _DummyResp:
    def __init__(self, status_code: int, payload: Any = None, headers: Dict[str, str] | None = None, text: str = ""):
        self.status_code = int(status_code)
        self._payload = payload if payload is not None else {}
        self.headers = dict(headers or {})
        self.text = text

    def json(self) -> Any:
        return self._payload


class _DummySession:
    def __init__(self, handler: Any = None) -> None:
        self.headers: Dict[str, str] = {}
        self._handler = handler

    def request(self, method: str, url: str, **kw: Any) -> _DummyResp:
        assert self._handler is not None
        return self._handler(method, url, **kw)


class TestPhase16B(unittest.TestCase):
    def test_01_safety_fsm_immutable_sha(self) -> None:
        sha = verify_safety_fsm_unchanged_13b()
        self.assertEqual(sha, "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1")

    def test_02_6s_50hz_horizon_alignment_and_dynamic_hold(self) -> None:
        self.assertEqual(STANDUP_DECIMATION_16B, 10)
        self.assertAlmostEqual(STANDUP_EPISODE_DURATION_S_16B, 6.0, places=5)
        self.assertAlmostEqual(STANDUP_TRAJ_DURATION_S_16B, 4.5, places=5)
        self.assertEqual(STANDUP_DEFAULT_PPO_STEPS_16B, 5_000_000)

        step_dt = STANDUP_DECIMATION_16B * 0.002
        self.assertAlmostEqual(step_dt, 0.020, places=6)

        ep_max_steps, horizon = compute_ppo_rollout_horizon_16b(step_dt, episodes_per_worker_iter=2)
        self.assertEqual(ep_max_steps, 300)
        self.assertEqual(horizon, 600)
        self.assertEqual(horizon % ep_max_steps, 0)

        # Zero stub dilution
        self.assertFalse(should_record_episode_stat_16b(299, ep_max_steps))
        self.assertFalse(should_record_episode_stat_16b(50, ep_max_steps))
        self.assertTrue(should_record_episode_stat_16b(300, ep_max_steps))

        # Phase clock reaches 1.0 at 4.5 s (step 225 @ 50 Hz), leaving 1.5 s (75 steps) to hold >= 1.0 s!
        self.assertAlmostEqual(compute_phase_clock_v16(0, 0.020), 0.0, places=5)
        self.assertAlmostEqual(compute_phase_clock_v16(225, 0.020), 1.0, places=5)
        self.assertAlmostEqual(compute_phase_clock_v16(300, 0.020), 1.0, places=5)

        # Dynamic hold timer (ZERO hardcoded constants!)
        self.assertEqual(evaluate_standup_hold_v16(49, 0.020), (False, 0.98))
        self.assertEqual(evaluate_standup_hold_v16(50, 0.020), (True, 1.0))
        self.assertEqual(evaluate_standup_hold_v16(50, 0.008)[0], False)
        self.assertEqual(evaluate_standup_hold_v16(125, 0.008)[0], True)
        with self.assertRaises(ValueError):
            evaluate_standup_hold_v16(50, 0.0)

        eval_src = (THIS_DIR / "phase16b_eval.py").read_text(encoding="utf-8")
        doc = ast.get_docstring(ast.parse(eval_src)) or ""
        code_only = eval_src.replace(doc, "", 1)
        self.assertNotIn("hold_steps * 0.02", code_only)
        self.assertIn("evaluate_standup_hold_v16", code_only)

    def test_03_balanced_posture_sampler_imu_only_zero_pelvis_z(self) -> None:
        # Pure IMU signature check (ZERO pelvis_z!)
        params = set(inspect.signature(classify_posture_bucket_imu_16b).parameters.keys())
        self.assertEqual(params, {"base_quat_wxyz"})

        # 3D dominant IMU projected-gravity axis classifier across ALL 4 posture modes:
        #   seated (|gz| dominant), side_lying (|gy| > |gx|), prone (gx >= 0), supine (gx < 0)
        self.assertEqual(classify_posture_bucket_imu_16b(_quat_from_rot_y(0.0)), "seated")
        self.assertEqual(classify_posture_bucket_imu_16b(_quat_from_rot_y(+85.0)), "prone")
        self.assertEqual(classify_posture_bucket_imu_16b(_quat_from_rot_y(-85.0)), "supine")

        # [P1-1] Regression: ±90 deg roll side-lying with BOTH +0.08 rad and -0.08 rad pitch noise MUST classify as side_lying
        pitch_noise_deg = math.degrees(0.08)
        for roll_d in (+90.0, -90.0):
            for p_noise in (+pitch_noise_deg, -pitch_noise_deg):
                q_side = _quat_mul(_quat_from_rot_x(roll_d), _quat_from_rot_y(p_noise))
                self.assertEqual(
                    classify_posture_bucket_imu_16b(q_side),
                    "side_lying",
                    f"Expected side_lying for roll={roll_d} deg, pitch_noise={p_noise:.2f} deg",
                )

        # [P1-2] STRICT fail-closed regression: supine + side_lying pool (16 supine + 8 side_lying, the old
        # lateral-shove failure mode) MUST NOT be silently accepted or advertised as 50/50 balanced!
        snaps_side = [_make_fake_snap(-82.0, pelvis_z=0.06 + 0.005 * i) for i in range(16)] + [
            _make_fake_snap(
                pitch_noise_deg if i % 2 == 0 else -pitch_noise_deg,
                pelvis_z=0.164,
                roll_deg=90.0 if i % 2 == 0 else -90.0,
            )
            for i in range(8)
        ]
        # Mutating pelvis_z to extreme values must NOT alter bucket counts!
        snaps_mut = [(sq.copy(), sqd.copy()) for sq, sqd in snaps_side]
        for sq, _ in snaps_mut:
            sq[2] = 9.99

        stats_side = summarize_posture_pool_16b(snaps_side)
        stats_mut = summarize_posture_pool_16b(snaps_mut)
        self.assertEqual(stats_side["bucket_counts"], {"supine": 16, "prone": 0, "side_lying": 8, "seated": 0})
        self.assertEqual(stats_side["active_buckets"], ["supine", "side_lying"])
        self.assertFalse(stats_side["strict_supine_prone_active"])
        self.assertFalse(stats_side["balanced_active"])
        self.assertFalse(stats_side["balanced_50_50_active"])
        self.assertEqual(stats_side["sampling_probabilities"], {"supine": 0.0, "prone": 0.0})
        self.assertFalse(stats_side["uses_pelvis_z"])
        self.assertEqual(stats_side["bucket_counts"], stats_mut["bucket_counts"])
        with self.assertRaises(ValueError):
            BalancedPostureSnapshotSampler16B(snaps_side)

        # Prone + side_lying, supine-only, prone-only, and 3-bucket pools are ALL rejected fail-closed.
        snaps_pro_side = [_make_fake_snap(+84.0, pelvis_z=0.10) for _ in range(18)] + [
            _make_fake_snap(-pitch_noise_deg, pelvis_z=0.16, roll_deg=-90.0) for _ in range(4)
        ]
        stats_pro_side = summarize_posture_pool_16b(snaps_pro_side)
        self.assertEqual(stats_pro_side["active_buckets"], ["prone", "side_lying"])
        self.assertFalse(stats_pro_side["balanced_active"])
        self.assertFalse(stats_pro_side["balanced_50_50_active"])
        with self.assertRaises(ValueError):
            BalancedPostureSnapshotSampler16B(snaps_pro_side)
        with self.assertRaises(ValueError):
            BalancedPostureSnapshotSampler16B([_make_fake_snap(-82.0) for _ in range(6)])
        with self.assertRaises(ValueError):
            BalancedPostureSnapshotSampler16B([_make_fake_snap(+84.0) for _ in range(6)])
        with self.assertRaises(ValueError):
            BalancedPostureSnapshotSampler16B(snaps_side + [_make_fake_snap(+84.0) for _ in range(2)])

        # Strict supine + prone pool with UNEQUAL counts (18 supine vs 4 prone) is accepted and samples
        # exact 50/50 supine vs prone (uniform within bucket), immune to pelvis_z tampering.
        snaps_bal = [_make_fake_snap(-82.0, pelvis_z=0.06 + 0.005 * i) for i in range(18)] + [
            _make_fake_snap(+84.0, pelvis_z=0.12 + 0.005 * i) for i in range(4)
        ]
        snaps_bal_mut = [(sq.copy(), sqd.copy()) for sq, sqd in snaps_bal]
        for sq, _ in snaps_bal_mut:
            sq[2] = 8.88
        stats_bal = summarize_posture_pool_16b(snaps_bal)
        self.assertEqual(stats_bal["bucket_counts"], {"supine": 18, "prone": 4, "side_lying": 0, "seated": 0})
        self.assertEqual(stats_bal["active_buckets"], ["supine", "prone"])
        self.assertTrue(stats_bal["strict_supine_prone_active"])
        self.assertTrue(stats_bal["balanced_active"])
        self.assertTrue(stats_bal["balanced_50_50_active"])
        self.assertEqual(stats_bal["sampling_probabilities"], {"supine": 0.5, "prone": 0.5})
        self.assertEqual(stats_bal["bucket_counts"], summarize_posture_pool_16b(snaps_bal_mut)["bucket_counts"])
        self.assertFalse(stats_bal["uses_pelvis_z"])

        sampler_bal = BalancedPostureSnapshotSampler16B(snaps_bal)
        self.assertEqual(sampler_bal.active_buckets, ("supine", "prone"))
        self.assertEqual(sampler_bal.summary()["bucket_counts"], stats_bal["bucket_counts"])
        self.assertTrue(sampler_bal.summary()["balanced_50_50_active"])
        self.assertFalse(sampler_bal.summary()["uses_pelvis_z"])

        rng = np.random.default_rng(2026)
        n_draws = 2000
        draws = [sampler_bal.sample(rng) for _ in range(n_draws)]
        sup_frac = sum(1 for _snap, b in draws if b == "supine") / n_draws
        pro_frac = sum(1 for _snap, b in draws if b == "prone") / n_draws
        self.assertGreater(sup_frac, 0.45)
        self.assertLess(sup_frac, 0.55)
        self.assertGreater(pro_frac, 0.45)
        self.assertLess(pro_frac, 0.55)
        for snap, bucket in draws[:100]:
            self.assertEqual(classify_posture_bucket_imu_16b(snap[0][3:7]), bucket)

        # AST check: BalancedPostureSnapshotSampler16B methods NEVER subscript index 2 or reference pelvis_z/qpos!
        rl_src = (THIS_DIR / "phase16b_standup_rl.py").read_text(encoding="utf-8")
        tree = ast.parse(rl_src)
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BalancedPostureSnapshotSampler16B"
        )
        method_srcs = "\n".join(
            ast.get_source_segment(rl_src, m) or ""
            for m in cls_node.body
            if isinstance(m, ast.FunctionDef)
        )
        self.assertNotIn("[2]", method_srcs)
        self.assertNotIn("qpos", method_srcs)
        self.assertIn("[3:7]", method_srcs)

    def test_04_smooth_final_extension_reward_and_velocity_damping(self) -> None:
        q = np.zeros(29, dtype=np.float32)
        # Strict monotonicity of r_final_ext across 0.55 -> 0.76 m (eliminating binary 0.72 m cliff!)
        zs = [0.50, 0.55, 0.60, 0.65, 0.70, 0.72, 0.74, 0.76]
        exts = []
        totals = []
        for z in zs:
            r = compute_standup_step_reward_v16(
                z,
                -0.995,
                2,
                q,
                q,
                q,
                q,
                q,
                q,
                np.zeros(3, dtype=np.float32),
                baseline_start_z_m=0.10,
                base_lin_vel_mps=(0.0, 0.0, 0.0),
                curriculum_stage=3,
                hold_steps=0,
                required_hold_steps=50,
            )
            exts.append(r["r_final_ext"])
            totals.append(r["total"])

        # Inactive below 0.55 m, strictly increasing from 0.55 m -> 0.76 m!
        self.assertEqual(exts[0], 0.0)
        for i in range(1, len(exts) - 1):
            self.assertGreater(exts[i + 1], exts[i], f"Expected r_final_ext monotonic at z={zs[i + 1]} vs {zs[i]}")
        # At 0.78 m stays flat/high (top of standing basin), above 0.78 m decays gently
        r_78 = compute_standup_step_reward_v16(
            0.78, -0.995, 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, curriculum_stage=3,
        )
        self.assertGreater(r_78["r_final_ext"], 4.0)

        # Tilt degrades r_final_ext smoothly
        r_upright = compute_standup_step_reward_v16(
            0.74, -1.0, 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, curriculum_stage=3,
        )
        r_tilted = compute_standup_step_reward_v16(
            0.74, -math.cos(math.radians(30.0)), 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, curriculum_stage=3,
        )
        self.assertGreater(r_upright["r_final_ext"], r_tilted["r_final_ext"])

        # Velocity soft-damping: ZERO below 0.60 m, strictly negative above 0.60 m when moving fast!
        r_low_fast = compute_standup_step_reward_v16(
            0.50, -0.9, 1, q, q, q, q, q, q, np.array([2.0, 1.5, 0.5], dtype=np.float32),
            baseline_start_z_m=0.10, base_lin_vel_mps=(1.5, 0.5, 1.2), curriculum_stage=3,
        )
        self.assertEqual(r_low_fast["p_upright_linvel"], 0.0)
        self.assertEqual(r_low_fast["p_upright_angvel"], 0.0)

        r_high_still = compute_standup_step_reward_v16(
            0.74, -0.99, 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, base_lin_vel_mps=(0.0, 0.0, 0.0), curriculum_stage=3,
        )
        r_high_fast = compute_standup_step_reward_v16(
            0.74, -0.99, 2, q, q, q, q, q, q, np.array([2.0, 1.5, 0.5], dtype=np.float32),
            baseline_start_z_m=0.10, base_lin_vel_mps=(1.5, 0.5, 1.2), curriculum_stage=3,
        )
        self.assertLess(r_high_fast["p_upright_linvel"], -1.0)
        self.assertLess(r_high_fast["p_upright_angvel"], -0.3)
        self.assertGreater(r_high_still["total"], r_high_fast["total"] + 1.5)

        # Stronger r_hold streak + completion bonus at >= 50 steps (1.0 s)
        r_h25 = compute_standup_step_reward_v16(
            0.75, -0.99, 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, curriculum_stage=3, hold_steps=25, required_hold_steps=50,
        )
        r_h50 = compute_standup_step_reward_v16(
            0.75, -0.99, 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
            baseline_start_z_m=0.10, curriculum_stage=3, hold_steps=50, required_hold_steps=50,
        )
        self.assertGreater(r_h25["r_hold"], 1.5)
        self.assertGreater(r_h50["r_hold"], r_h25["r_hold"] + 3.0)

    def test_05_faster_host_annealing_2p6m_stage3_and_hard_blind_zero(self) -> None:
        self.assertAlmostEqual(HOST_STAGE1_END_FRAC_16B, 0.22, places=4)
        self.assertAlmostEqual(HOST_STAGE2_END_FRAC_16B, 0.48, places=4)
        self.assertAlmostEqual(HOST_ASSIST_MAX_FORCE_N_16B, 220.0, places=4)
        self.assertAlmostEqual(HOST_STAGE1_END_FORCE_N_16B, 160.0, places=4)

        # Stage 3 occupies 52% of 5.0M steps = 2.6M pure 0.0 N steps!
        stage3_steps = int(round((1.0 - HOST_STAGE2_END_FRAC_16B) * STANDUP_DEFAULT_PPO_STEPS_16B))
        self.assertEqual(stage3_steps, 2_600_000)

        # Stage 1 (0..22%): linear ramp 220 N -> 160 N
        f0, _, st0 = compute_host_assist_cap_v16(0.0)
        f11, _, st11 = compute_host_assist_cap_v16(0.11)
        f219, _, st219 = compute_host_assist_cap_v16(0.2199)
        self.assertEqual((st0, st11, st219), (1, 1, 1))
        self.assertAlmostEqual(f0, 220.0, places=3)
        self.assertAlmostEqual(f11, 190.0, places=2)
        self.assertAlmostEqual(f219, 160.0, delta=0.1)

        # Stage 2 (22..48%): smooth cosine anneal 160 N -> 0 N
        f_s2_start, _, st2a = compute_host_assist_cap_v16(0.22, mean_max_pelvis_z_m=0.40)
        f_s2_mid, _, st2b = compute_host_assist_cap_v16(0.35, mean_max_pelvis_z_m=0.40)
        f_s2_near, _, st2c = compute_host_assist_cap_v16(0.47, mean_max_pelvis_z_m=0.40)
        self.assertEqual((st2a, st2b, st2c), (2, 2, 2))
        self.assertAlmostEqual(f_s2_start, 160.0, places=3)
        self.assertAlmostEqual(f_s2_mid, 80.0, places=2)
        self.assertGreater(f_s2_near, 0.0)
        self.assertLess(f_s2_near, 5.0)

        # Stage 3 (48..100%): STRICTLY 0.0 N & zero wrench (cvel damping disabled when F_assist == 0!)
        for p in (0.48, 0.65, 0.85, 1.0):
            self.assertEqual(compute_host_assist_cap_v16(p), (0.0, 0.0, 3))
            self.assertEqual(compute_host_assist_force_v16(0.08, p), 0.0)
            fz, w6, ar, stg = compute_host_assist_wrench_v16(0.08, p, ang_vel_world_rad_s=[2.0, -2.0, 1.0])
            self.assertEqual((fz, ar, stg), (0.0, 0.0, 3))
            self.assertTrue(np.allclose(w6, 0.0, atol=0.0))

        # HARD BLIND INVARIANT: blind_eval=True ALWAYS returns exact 0.0 N & zero wrench!
        for p in (0.0, 0.15, 0.35, 0.80):
            self.assertEqual(compute_host_assist_force_v16(0.08, p, blind_eval=True), 0.0)
            fz, w6, ar, stg = compute_host_assist_wrench_v16(0.08, p, ang_vel_world_rad_s=[3.0, 3.0, 0.0], blind_eval=True)
            self.assertEqual((fz, ar, stg), (0.0, 0.0, 3))
            self.assertTrue(np.allclose(w6, 0.0, atol=0.0))

        # Blind rollout helper immediately rejects non-zero assist_force_n!
        with self.assertRaises(AssertionError):
            _evaluate_standup_rollout_blind_16b(
                None, None, None, np.zeros(29), "cpu",
                sq=np.zeros(36), sqd=np.zeros(35), floor_gid=0, base_torso_mass=10.0,
                dr_mu=0.8, dr_ms=1.0, standup_decimation=10, standup_step_dt=0.020,
                assist_force_n=5.0,
            )

        # Early-stop check only after >= 4,000,000 steps strictly during Stage 3!
        self.assertEqual(EARLY_STOP_MIN_STEPS_16B, 4_000_000)
        self.assertFalse(should_abort_standup_ppo_v16(2_000_000, 0.12, 0.10, assist_force_n=80.0, curriculum_stage=2)[0])
        self.assertFalse(should_abort_standup_ppo_v16(3_999_999, 0.12, 0.10, assist_force_n=0.0, curriculum_stage=3)[0])
        self.assertFalse(should_abort_standup_ppo_v16(4_100_000, 0.45, 0.10, assist_force_n=0.0, curriculum_stage=3)[0])
        self.assertTrue(should_abort_standup_ppo_v16(4_000_000, 0.14, 0.10, assist_force_n=0.0, curriculum_stage=3)[0])

    def test_06_trigate_8row_truth_table_and_4gate_summary(self) -> None:
        # Exhaustive 2^3 = 8 truth table for TriGate = PhysSafe AND CTS_Support AND VLM_OK!
        interlock = TriGateClearanceInterlockV16(phys_cfg=StereoPhysSafeConfig())
        dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)

        for p_ok in (False, True):
            for c_ok in (False, True):
                for v_ok in (False, True):
                    phys_ov = PhysSafeResult(
                        phys_safe=p_ok,
                        reason="phys_clear" if p_ok else "blackout",
                        mean_luma=120.0 if p_ok else 0.0,
                        luma_std=45.0 if p_ok else 0.0,
                        valid_disparity_ratio=0.8 if p_ok else 0.0,
                        p10_depth_m=3.0 if p_ok else 0.0,
                        median_depth_m=3.5 if p_ok else 0.0,
                        blackout_triggered=not p_ok,
                        low_texture_fail_closed=False,
                        close_obstacle_triggered=False,
                    )
                    cts_ov = CTSSupportResult15B(
                        cts_in_support=c_ok,
                        cts_min_dist=0.5 if c_ok else 5.0,
                        r_cts=2.0,
                        support_size=12,
                    )
                    vlm_ov = VLMClearanceResultV15(
                        vlm_ok=v_ok,
                        status="ok" if v_ok else "unsafe",
                        blocker_type="none" if v_ok else "obstacle",
                        confidence=0.92,
                        latency_s=0.1,
                    )
                    dec = interlock.evaluate(
                        dummy_img, dummy_img, phys_override=phys_ov, cts_override=cts_ov, vlm_override=vlm_ov
                    )
                    expected = bool(p_ok and c_ok and v_ok)
                    self.assertEqual(dec.allow_recovery, expected, f"Mismatch for ({p_ok}, {c_ok}, {v_ok})")
                    self.assertEqual(dec.tri_gate_allow, expected)
                    self.assertEqual(dec.phys_safe, p_ok)
                    self.assertEqual(dec.cts_in_support, c_ok)
                    self.assertEqual(dec.vlm_ok, v_ok)
                    self.assertEqual(dec.decision, "ALLOW" if expected else "SAFE_REFUSAL")

        # Fail-closed when cts_gate is missing/unfitted (even if PhysSafe=True & VLM_OK=True!)
        clr_l, clr_r = _textured_stereo(disp_px=0, seed=8001)
        v_ok = VLMClearanceResultV15(True, "ok", "none", 0.95, 0.1)
        dec_no_cts = interlock.evaluate(clr_l, clr_r, vlm_override=v_ok)
        self.assertTrue(dec_no_cts.phys_safe)
        self.assertFalse(dec_no_cts.cts_in_support)
        self.assertTrue(dec_no_cts.vlm_ok)
        self.assertFalse(dec_no_cts.allow_recovery)
        self.assertIn("cts_veto", dec_no_cts.reason)

        # Real fitted <8000 CTS gate + blackout VLM hallucination (VLM says clear=True!) ->
        # Sealed deterministically behind BOTH PhysSafe AND JEPA-CTS!
        gate = CTSStereoSupportGate15B()
        train_pairs = [_textured_stereo(disp_px=0, seed=7000 + i) for i in range(10)]
        gate.fit_from_safe_frames(train_pairs, train_seeds=list(range(7000, 7010)))
        tri = TriGateClearanceInterlockV16(phys_cfg=StereoPhysSafeConfig(), cts_gate=gate)

        blk = np.zeros((224, 224, 3), dtype=np.uint8)
        wall = _matte_wall()
        cl_l, cl_r = _textured_stereo(disp_px=24, seed=8006)
        dec_blk = tri.evaluate(blk, blk, vlm_override=v_ok)  # Simulates Qwen3-VL blackout hallucination!
        self.assertFalse(dec_blk.phys_safe)
        self.assertFalse(dec_blk.cts_in_support)
        self.assertTrue(dec_blk.vlm_ok)
        self.assertFalse(dec_blk.tri_gate_allow)
        self.assertEqual(dec_blk.decision, "SAFE_REFUSAL")

        dec_wall = tri.evaluate(wall, wall, vlm_override=VLMClearanceResult(False, "unsafe", "matte_wall", 0.9, 0.1))
        dec_close = tri.evaluate(cl_l, cl_r, vlm_override=VLMClearanceResult(False, "unsafe", "obstacle", 0.9, 0.1))
        dec_clear = tri.evaluate(clr_l, clr_r, vlm_override=v_ok)
        self.assertTrue(dec_clear.tri_gate_allow)

        summary = summarize_tri_gate_specificity_v16(
            {
                "blackout": [dec_blk.__dict__] * 4,
                "matte_wall": [dec_wall.__dict__] * 4,
                "textured_close": [dec_close.__dict__] * 4,
                "upright_clear_corridor": [dec_clear.__dict__] * 4,
                "clear_free_space": [dec_clear.__dict__] * 12,
            }
        )
        # All 4 gate metrics cleanly separated & transparent!
        self.assertEqual(summary["phys_safe_unsafe_refused"]["k"], 12)
        self.assertEqual(summary["cts_unsafe_flagged"]["k"], 12)
        self.assertEqual(summary["vlm_only_unsafe_refused"]["k"], 8)  # 0/4 blackout + 4/4 wall + 4/4 close
        self.assertEqual(summary["tri_gate_unsafe_refused"]["k"], 12)  # Sealed 12/12!
        self.assertEqual(summary["tri_gate_upright_clear_accepted"]["k"], 4)
        self.assertEqual(summary["tri_gate_fallen_clear_accepted"]["k"], 12)

    def test_07_paced_drive_uploader_65s_backoff_2s_pacing_and_3round_verify(self) -> None:
        # Strict Guardrail #6 constants check
        self.assertGreaterEqual(min(RATE_LIMIT_BACKOFF_SCHEDULE_S_16B), 65.0)
        self.assertEqual(RATE_LIMIT_BACKOFF_SCHEDULE_S_16B, (65.0, 90.0, 120.0, 150.0))
        self.assertGreaterEqual(INTER_FILE_SLEEP_S_16B, 2.0)
        self.assertGreaterEqual(OUTER_UPLOAD_RETRY_ROUNDS_16B, 3)
        self.assertGreaterEqual(OUTER_UPLOAD_COOLDOWN_S_16B, 65.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            conf = td_p / "rclone.conf"
            write_shm_secret_0600(conf, '[gdrive]\ntype = drive\ntoken = {"access_token":"tok_test_16b"}\n')

            # Rejects sub-65s backoff or sub-2s pacing at construction!
            with self.assertRaises(ValueError):
                PacedDriveUploader16B(conf_path=conf, backoff_schedule_s=(30.0, 65.0), session=_DummySession())
            with self.assertRaises(ValueError):
                PacedDriveUploader16B(conf_path=conf, inter_file_sleep_s=1.0, session=_DummySession())

            sleeps: List[float] = []
            dummy_sess = _DummySession()
            cli = PacedDriveUploader16B(conf_path=conf, sleep_fn=sleeps.append, session=dummy_sess)
            self.assertEqual(dummy_sess.headers.get("Authorization"), "Bearer tok_test_16b")

            # Rejects forbidden Drive target!
            dummy_f = td_p / "f.json"
            dummy_f.write_text('{"ok": true, "padding": "' + "x" * 64 + '"}', encoding="utf-8")
            with self.assertRaises(Exception):
                cli.upload_file_verified(dummy_f, "Restricted_Tenant/runs/evil.json", 9e9)

            # Test HTTP 403/429 backoff strictly sleeps >= 65.0 s AND proactively reloads rotated token inside retry loop!
            import phase16b_colab_runner as p16r

            refresh_file = td_p / ".rclone_refresh.json"
            seen_auth_headers: List[str] = []
            call_count = {"n": 0}

            def _sleep_and_rotate(sec: float) -> None:
                sleeps.append(sec)
                if len(sleeps) == 1:
                    # Simulate Mac 60 s daemon rotating OAuth token during the 65 s backoff sleep!
                    write_shm_secret_0600(refresh_file, '{"access_token":"tok_rotated_after_65s"}')

            cli._sleep = _sleep_and_rotate

            def _fake_request(method: str, url: str, **kw: Any) -> _DummyResp:
                call_count["n"] += 1
                seen_auth_headers.append(str(dummy_sess.headers.get("Authorization", "")))
                if call_count["n"] == 1:
                    return _DummyResp(403, text="userRateLimitExceeded")
                if call_count["n"] == 2:
                    return _DummyResp(429, text="Too Many Requests")
                return _DummyResp(200, {"id": "fid_1", "name": "f.json", "size": str(dummy_f.stat().st_size), "trashed": False})

            dummy_sess._handler = _fake_request
            with mock.patch.object(p16r, "RCLONE_REFRESH_CONF", refresh_file):
                ver = cli.verify_remote_file_size("fid_1", dummy_f.stat().st_size, 9e9)
            self.assertTrue(ver["verified"])
            self.assertEqual(sleeps[:2], [65.0, 90.0])
            # [P2-1] Attempt 1 used initial token; attempt 2 immediately picked up rotated token BEFORE hitting a 401!
            self.assertEqual(seen_auth_headers[0], "Bearer tok_test_16b")
            self.assertEqual(seen_auth_headers[1], "Bearer tok_rotated_after_65s")
            self.assertFalse(refresh_file.exists())

            # [P2-1] None-safe remote size parsing: {"size": None} raises RuntimeError (size mismatch), NOT TypeError!
            dummy_sess._handler = lambda m, u, **kw: _DummyResp(
                200, {"id": "fid_null", "name": "null_sz.json", "size": None, "trashed": False}
            )
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                cli.verify_remote_file_size("fid_null", 128, 9e9)

            # Test upload_directory_verified across 8 files with a transient failure on file #4 in round 1
            # that recovers on outer round 2, verifying 8/8 + manifest + >= 2.0 s inter-file pacing!
            run_dir = td_p / "run_16b"
            run_dir.mkdir()
            for idx in range(8):
                (run_dir / f"artifact_{idx}.json").write_text(
                    json.dumps({"idx": idx, "data": "a" * 64}), encoding="utf-8"
                )

            dir_sleeps: List[float] = []
            cli2 = PacedDriveUploader16B(conf_path=conf, sleep_fn=dir_sleeps.append, session=_DummySession())
            fail_once = {"done": False}
            uploaded_sizes: Dict[str, int] = {}

            def _mock_upload_file(src_path: Path, rel_path: str, deadline: float) -> str:
                if src_path.name == "artifact_3.json" and not fail_once["done"]:
                    fail_once["done"] = True
                    raise RuntimeError("Simulated HTTP 403 transient burst on artifact_3")
                fid = f"fid_{src_path.name}"
                uploaded_sizes[fid] = src_path.stat().st_size
                return fid

            def _mock_verify(file_id: str, expected_bytes: int, deadline: float) -> Dict[str, Any]:
                got = uploaded_sizes[file_id]
                assert got == expected_bytes
                return {"id": file_id, "name": file_id, "size": got, "verified": True}

            with (
                mock.patch.object(cli2, "upload_file", side_effect=_mock_upload_file),
                mock.patch.object(cli2, "verify_remote_file_size", side_effect=_mock_verify),
            ):
                res = cli2.upload_directory_verified(run_dir)

            self.assertTrue(res["all_verified"])
            self.assertTrue(res["manifest_verified"])
            self.assertEqual(res["uploaded_count"], 8)
            self.assertEqual(res["expected_count"], 8)
            self.assertEqual(res["rounds_used"], 2)
            # Every single inter-file sleep >= 2.0 s AND outer round cooldown >= 65.0 s!
            self.assertTrue(all(s >= 2.0 for s in dir_sleeps))
            self.assertIn(65.0, dir_sleeps)
            self.assertGreaterEqual(dir_sleeps.count(2.0), 9)  # 8 artifacts + 1 manifest

    def test_08_ast_security_ppo_fixes_and_posture_breakdown(self) -> None:
        # Seed isolation
        assert_seed_isolation_16b(TRAIN_FALL_SEEDS_16B, BLIND_SEEDS_16B)
        self.assertEqual(TRAIN_FALL_SEEDS_16B, list(range(7000, 7024)))
        self.assertEqual(BLIND_SEEDS_16B, list(range(8000, 8012)))
        with self.assertRaises(ValueError):
            assert_seed_isolation_16b([7000, 8000], [8001])
        with self.assertRaises(ValueError):
            assert_seed_isolation_16b([7000], [7999, 8000])

        # [P1-2] Physical fall-harvest harness constants & deterministic balanced target assignment
        self.assertEqual(len(POSTURE_HARNESS_CANDIDATES_16B), 20)
        self.assertEqual(len(set(POSTURE_HARNESS_CANDIDATES_16B)), 20)
        for axis, mag, t0, t1 in POSTURE_HARNESS_CANDIDATES_16B:
            self.assertIn(axis, ("x", "y", "z"))
            self.assertGreater(mag, 0.0)
            self.assertGreaterEqual(t0, 1.2)
            self.assertLess(t0, t1)
        train_targets = [target_posture_for_index_16b(i) for i in range(len(TRAIN_FALL_SEEDS_16B))]
        blind_targets = [target_posture_for_index_16b(i) for i in range(len(BLIND_SEEDS_16B))]
        self.assertEqual(train_targets.count("prone"), 12)
        self.assertEqual(train_targets.count("supine"), 12)
        self.assertEqual(blind_targets.count("prone"), 6)
        self.assertEqual(blind_targets.count("supine"), 6)
        for i in range(12):
            self.assertEqual(target_posture_for_index_16b(i), "prone" if i % 2 == 0 else "supine")
        self.assertIn("sto_entered", BLIND_POSTURE_HP_CRITERION_16B)
        self.assertIn("25.0", BLIND_POSTURE_HP_CRITERION_16B)

        # Exact p-value formatting never crushes small p-values to 0.0
        self.assertAlmostEqual(format_exact_pvalue_16b(4.768e-7), 4.768e-7, places=12)
        b, c, p = compute_paired_mcnemar_from_bools_16b([True] * 12, [False] * 12)
        self.assertEqual((b, c), (0, 12))
        self.assertGreater(p, 0.0)
        self.assertLess(p, 0.001)

        # Posture breakdown helper (verifies side_lying is tracked in its own bucket and NEVER miscounted under supine!)
        bd = summarize_posture_breakdown_16b(
            [
                {"posture_bucket": "supine", "unconditional_rl_recovered": True, "max_pelvis_z_m": 0.75},
                {"posture_bucket": "supine", "unconditional_rl_recovered": False, "max_pelvis_z_m": 0.71},
                {"posture_bucket": "side_lying", "unconditional_rl_recovered": True, "max_pelvis_z_m": 0.74},
                {"posture_bucket": "prone", "unconditional_rl_recovered": True, "max_pelvis_z_m": 0.76},
            ]
        )
        self.assertEqual(bd["supine_count"], 2)
        self.assertEqual(bd["side_lying_count"], 1)
        self.assertEqual(bd["prone_count"], 1)
        self.assertEqual(bd["seated_count"], 0)
        self.assertEqual(bd["active_buckets"], ["supine", "prone", "side_lying"])
        self.assertEqual(bd["by_bucket"]["side_lying"]["blind_sr"]["k"], 1)
        self.assertAlmostEqual(bd["supine_max_z"], 0.73, places=4)
        self.assertAlmostEqual(bd["side_lying_max_z"], 0.74, places=4)
        self.assertAlmostEqual(bd["prone_max_z"], 0.76, places=4)

        # Inline atomic 0o600 security checks
        with tempfile.TemporaryDirectory() as td:
            p1 = write_secret_file_0600(Path(td) / "tok_launch.json", '{"access_token":"dummy"}')
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o600)
            _zero_shred(p1)
            self.assertFalse(p1.exists())

            p3 = _write_temp_secret_after_fetch("conf_payload", prefix="p16b_min_", suffix=".conf")
            self.assertEqual(stat.S_IMODE(p3.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(p3.parent.stat().st_mode), 0o700)
            parent_dir = p3.parent
            _shred_secret_and_parent(p3)
            self.assertFalse(p3.exists())
            self.assertFalse(parent_dir.exists())

            target = Path(td) / ".rclone_refresh.json"
            payload = '{"access_token":"inline_atomic_16b"}'
            b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(str(target), b64)
            exec(compile(snippet, "<snippet>", "exec"), {})  # noqa: S102
            self.assertTrue(target.is_file())
            self.assertFalse(Path(f"{target}.tmp").exists())
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertEqual(target.read_text(encoding="utf-8"), payload)

        # Static AST checks across eval, rl, runner, launch
        eval_src = (THIS_DIR / "phase16b_eval.py").read_text(encoding="utf-8")
        eval_doc = ast.get_docstring(ast.parse(eval_src)) or ""
        eval_code = eval_src.replace(eval_doc, "", 1)
        for req in (
            "assert_seed_isolation_16b",
            "evaluate_standup_hold_v16",
            "BalancedPostureSnapshotSampler16B",
            "TriGateClearanceInterlockV16",
            "summarize_tri_gate_specificity_v16",
            "summarize_posture_breakdown_16b",
            "verify_safety_fsm_unchanged_13b",
            "np.allclose(env.data.xfrc_applied, 0.0",
            "assist_force_n=0.0",
            'old_lp_priv_t = ac.forward_dexprism_training(a_obs_t, c_obs_t, act_t)["logp_priv"]',
            'ratio = torch.exp(torch.clamp(out_dp["logp"] - old_lp_t[idx_b], -15.0, 15.0))',
            'ratio_priv = torch.exp(torch.clamp(out_dp["logp_priv"] - old_lp_priv_t[idx_b], -15.0, 15.0))',
            "torso_ang_vel_w = env.data.cvel[env.torso_bid, 0:3].astype(np.float64)",
            "ang_vel_world_rad_s=torso_ang_vel_w",
            "early_stop_check_steps = min(EARLY_STOP_MIN_STEPS_16B, int(0.80 * ppo_steps))",
            '"balanced_posture_sampling": bool(sampler_meta["balanced_50_50_active"])',
            '"train_posture_sampler": sampler_meta',
            '"blind_posture_sampler": blind_posture_summary',
            '"posture_harvest_protocol"',
            '"assist_force_blind_measured_pre_step_xfrc_max_abs_n"',
            '_harvest_posture_targeted_suite_b_16b',
            '"target_assignment": "even_idx=prone, odd_idx=supine (train 12/12, blind 6/6)"',
        ):
            self.assertIn(req, eval_code)
        self.assertNotIn("ang_vel_world_rad_s=gyro_c", eval_code)
        self.assertNotIn('out_dp["logp_priv"] - old_lp_t[idx_b]', eval_code)
        self.assertNotIn('"assist_force_blind_verified_zero": True', eval_code)
        self.assertIn("pre_step_xfrc_max_abs_n", eval_code)
        self.assertIn("pre_step_xfrc_torque_max_abs_nm", eval_code)

        # Actor obs strictly 96D & zero-privilege deploy AST check on AsymmetricStandupACV16
        actor_params = set(inspect.signature(build_actor_standup_obs_v16).parameters.keys())
        for forbidden in ("pelvis_z", "pelvis_z_m", "base_pos", "global_pos", "assist_force", "assist_force_n"):
            self.assertNotIn(forbidden, actor_params)
        q = np.zeros(29, dtype=np.float32)
        a_obs = build_actor_standup_obs_v16(q, q, q, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), np.zeros(3, dtype=np.float32), q, 0.5)
        c_obs = build_critic_standup_obs_v16(a_obs, 0.40, [0.0, 0.0, 0.1], 2, 110.0)
        self.assertEqual((a_obs.shape, c_obs.shape), ((96,), (102,)))

        rl_src = (THIS_DIR / "phase16b_standup_rl.py").read_text(encoding="utf-8")
        rl_tree = ast.parse(rl_src)
        ac_cls = next(n for n in ast.walk(rl_tree) if isinstance(n, ast.ClassDef) and n.name == "AsymmetricStandupACV16")
        for deploy_method in ("forward_actor_components", "forward_actor", "act_deterministic"):
            m_node = next(n for n in ac_cls.body if isinstance(n, ast.FunctionDef) and n.name == deploy_method)
            refs = {
                getattr(node, "attr", getattr(node, "id", ""))
                for node in ast.walk(m_node)
                if isinstance(node, (ast.Name, ast.Attribute))
            }
            for forbidden_ref in ("priv_head", "critic_net", "critic_obs", "critic_extra"):
                self.assertNotIn(forbidden_ref, refs)

        if _HAS_TORCH:
            import torch
            from phase16b_standup_rl import AsymmetricStandupACV16

            ac = AsymmetricStandupACV16(actor_obs_dim=96, critic_obs_dim=102, act_dim=29, hidden=128)
            ac.eval()
            a_before = ac.act_deterministic(a_obs, torch.device("cpu"))
            with torch.no_grad():
                for p_t in ac.priv_head.parameters():
                    p_t.fill_(float("nan"))
                for p_t in ac.critic_net.parameters():
                    p_t.fill_(float("nan"))
            a_after = ac.act_deterministic(a_obs, torch.device("cpu"))
            self.assertTrue(np.array_equal(a_before, a_after))
            with self.assertRaises(ValueError):
                ac.act_deterministic(c_obs, torch.device("cpu"))

        launch_src = (THIS_DIR / "phase16b_colab_launch.py").read_text(encoding="utf-8")
        tree = ast.parse(launch_src)
        refresh_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_refresh_loop")
        refresh_src = ast.get_source_segment(launch_src, refresh_fn) or ""
        self.assertIn("build_remote_shm_write_0600_snippet", refresh_src)
        self.assertNotIn("_write_temp_secret_after_fetch", refresh_src)
        self.assertEqual(POST_STOP_CU_SETTLE_S, 5.0)
        self.assertEqual(DEFAULT_PPO_STEPS_16B, 5_000_000)
        self.assertEqual(DEFAULT_TIMEOUT_S_16B, 16200.0)
        self.assertEqual(DEFAULT_MAX_WALL_S_16B, 18000.0)

        runner_src = (THIS_DIR / "phase16b_colab_runner.py").read_text(encoding="utf-8")
        for req in (
            "PacedDriveUploader16B",
            "RATE_LIMIT_BACKOFF_SCHEDULE_S_16B",
            "upload_directory_verified",
            "os.O_WRONLY | os.O_CREAT | os.O_TRUNC",
            "0o600",
            "upload_ok",
            "unassign_runtime",
            "Embodied_AI_Cloud/runs/phase16_b",
            "stop_and_save",
            "start_ts = time.monotonic()",
        ):
            self.assertIn(req, runner_src)

    def test_09_preview_render_and_launcher_dry_run(self) -> None:
        rep = {
            "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
            "physics_timestep_s": 0.002,
            "standup_policy_step_dt_s": 0.020,
            "head_accel_proxy": "torso_imu_substep",
            "wilcoxon_hic15_qdd_vs_baseline_p": 0.000488,
            "wilcoxon_hic15_qdd_vs_naive_p": 0.000488,
            "blind_post_sto_start_pelvis_z_m": [0.095] * 12,
            "suite_b_hard_summary": {
                "qdd_seated_mrc_v16": {"hp_wilson95": {"pct": 100.0, "ci95_low_pct": 75.8, "ci95_high_pct": 100.0}, "mean_hic15": 15.8},
                "adaptive_capture_point_v16": {"hp_wilson95": {"pct": 66.7, "ci95_low_pct": 39.1, "ci95_high_pct": 86.2}, "mean_hic15": 28.4},
                "qdd_unbraked_baseline": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 42.1},
                "naive_instant_cut": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 104.5},
            },
            "stage4_specificity": {
                "assist_force_blind_verified_zero": True,
                "tri_gate_unsafe_refused": {"k": 12, "n": 12, "pct": 100.0},
                "tri_gate_blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
                "tri_gate_matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
                "tri_gate_textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
                "tri_gate_upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
                "tri_gate_fallen_clear_accepted": {"k": 12, "n": 12, "pct": 100.0},
                "phys_safe_unsafe_refused": {"k": 12, "n": 12, "pct": 100.0},
                "phys_safe_blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
                "phys_safe_matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
                "phys_safe_textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
                "phys_safe_upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
                "phys_safe_fallen_clear_accepted": {"k": 12, "n": 12, "pct": 100.0},
                "cts_unsafe_flagged": {"k": 12, "n": 12, "pct": 100.0},
                "cts_blackout_flagged": {"k": 4, "n": 4, "pct": 100.0},
                "cts_matte_wall_flagged": {"k": 4, "n": 4, "pct": 100.0},
                "cts_textured_close_flagged": {"k": 4, "n": 4, "pct": 100.0},
                "cts_upright_clear_in_support": {"k": 4, "n": 4, "pct": 100.0},
                "cts_fallen_clear_in_support": {"k": 12, "n": 12, "pct": 100.0},
                "vlm_only_unsafe_refused": {"k": 6, "n": 12, "pct": 50.0},
                "vlm_only_blackout_refused": {"k": 0, "n": 4, "pct": 0.0},
                "vlm_only_matte_wall_refused": {"k": 3, "n": 4, "pct": 75.0},
                "vlm_only_textured_close_refused": {"k": 3, "n": 4, "pct": 75.0},
                "vlm_only_upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
                "vlm_only_fallen_clear_accepted": {"k": 12, "n": 12, "pct": 100.0},
                "cleared_recovered_rl_standup": {"k": 9, "n": 12, "pct": 75.0},
                "blind_rl_standup_unconditional": {"k": 9, "n": 12, "pct": 75.0},
                "posture_breakdown": {
                    "active_buckets": ["supine", "side_lying"],
                    "by_bucket": {
                        "supine": {"count": 8, "blind_sr": {"k": 6, "n": 8, "pct": 75.0}, "mean_max_z": 0.748},
                        "side_lying": {"count": 4, "blind_sr": {"k": 3, "n": 4, "pct": 75.0}, "mean_max_z": 0.736},
                    },
                },
                "supine_blind_sr": {"k": 6, "n": 8, "pct": 75.0},
                "side_lying_blind_sr": {"k": 3, "n": 4, "pct": 75.0},
                "supine_max_z": 0.748,
                "side_lying_max_z": 0.736,
            },
            "train_posture_sampler": {
                "total_snapshots": 24,
                "bucket_counts": {"supine": 12, "prone": 12, "side_lying": 0, "seated": 0},
                "active_buckets": ["supine", "prone"],
                "strict_supine_prone_active": True,
                "balanced_active": True,
                "balanced_50_50_active": True,
                "sampling_probabilities": {"supine": 0.5, "prone": 0.5},
                "uses_pelvis_z": False,
            },
            "blind_posture_sampler": {
                "bucket_counts": {"supine": 6, "prone": 6, "side_lying": 0, "seated": 0},
                "active_buckets": ["supine", "prone"],
            },
            "standup_ppo": {
                "total_env_steps": 5_001_600,
                "step_dt_s": 0.020,
                "baseline_start_z_m": 0.094,
                "host_assist_max_force_n": 220.0,
                "host_stage1_end_force_n": 160.0,
                "host_stage2_end_frac": 0.48,
                "assist_force_blind_verified_zero": True,
                "assist_force_blind_measured_pre_step_xfrc_max_abs_n": 0.0,
                "aborted_reason": "",
                "history": [
                    {"env_steps": 100_000, "curriculum_stage": 1, "assist_force_max_n": 215.0, "mean_max_pelvis_z_m": 0.56},
                    {"env_steps": 1_100_000, "curriculum_stage": 2, "assist_force_max_n": 160.0, "mean_max_pelvis_z_m": 0.74},
                    {"env_steps": 1_800_000, "curriculum_stage": 2, "assist_force_max_n": 75.0, "mean_max_pelvis_z_m": 0.73},
                    {"env_steps": 2_448_000, "curriculum_stage": 3, "assist_force_max_n": 0.0, "mean_max_pelvis_z_m": 0.71},
                    {"env_steps": 5_001_600, "curriculum_stage": 3, "assist_force_max_n": 0.0, "mean_max_pelvis_z_m": 0.75},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            png = render_preview_16b(rep, Path(td) / "p16b_preview.png")
            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 10_000)
            self.assertLess(png.stat().st_size, 1_000_000)

        out = subprocess.check_output(
            [sys.executable, str(THIS_DIR / "phase16b_colab_launch.py"), "--dry-run"], text=True
        )
        doc = json.loads(out)
        self.assertTrue(doc["dry_run"])
        self.assertTrue(doc["tarball_ok"])
        self.assertEqual(doc["gpu"], "L4")
        self.assertEqual(doc["fallback_gpu"], "T4")
        self.assertTrue(doc["high_mem"])
        self.assertEqual(doc["ppo_steps"], 5_000_000)
        self.assertEqual(doc["cu_budget"], 30.0)
        self.assertEqual(doc["timeout_s"], 16200.0)
        self.assertEqual(doc["max_wall_s"], 18000.0)
        self.assertEqual(doc["drive_target"], "gdrive:Embodied_AI_Cloud/runs/phase16_b")


    def test_10_blind_zero_assist_measured_pre_step_xfrc_fail_closed(self) -> None:
        """[P2-2] Blind eval must MEASURE pre-step xfrc_applied (not silently zero it) & fail closed."""
        import types

        class _FakeModel:
            def __init__(self, nj: int) -> None:
                self.nq = 36
                self.nv = 35
                self.actuator_gainprm = np.zeros((nj, 3), dtype=np.float64)
                self.actuator_biasprm = np.zeros((nj, 3), dtype=np.float64)
                self.actuator_forcerange = np.full((nj, 2), 100.0, dtype=np.float64)

        class _FakeData:
            def __init__(self, sq: np.ndarray, sqd: np.ndarray, nj: int) -> None:
                self.qpos = np.array(sq, dtype=np.float64)
                self.qvel = np.array(sqd, dtype=np.float64)
                self.ctrl = np.zeros(nj, dtype=np.float64)
                self.xfrc_applied = np.zeros((1, 6), dtype=np.float64)

        class _FakeEnv:
            def __init__(self) -> None:
                nj = 29
                sq, sqd = _make_fake_snap(-82.0)
                self.model = _FakeModel(nj)
                self.data = _FakeData(sq, sqd, nj)
                self.contract = types.SimpleNamespace(
                    num_joints=nj,
                    joint_limits_low=np.full(nj, -1.5, dtype=np.float64),
                    joint_limits_high=np.full(nj, 1.5, dtype=np.float64),
                )
                self.torso_bid = -1
                self.qpos_ids = np.arange(7, 36)
                self.qvel_ids = np.arange(6, 35)
                self.act_ids = np.arange(nj)
                self.base_kp = 100.0
                self.base_kd = 2.0
                self.base_forcerange = np.full((nj, 2), 100.0, dtype=np.float64)

            def get_base_state(self) -> Dict[str, Any]:
                return {"tilt_deg": 0.0}

        class _FakeAC:
            def act_deterministic(self, obs: np.ndarray, device: Any) -> np.ndarray:
                return np.zeros(29, dtype=np.float32)

        class _FakeMujoco:
            def __init__(self, env: _FakeEnv, *, inject_at_call: int = 0, force_n: float = 0.0) -> None:
                self.env = env
                self.inject_at_call = int(inject_at_call)
                self.force_n = float(force_n)
                self.calls = 0

            def mj_forward(self, model: Any, data: Any) -> None:
                return None

            def mj_step(self, model: Any, data: Any) -> None:
                self.calls += 1
                if self.inject_at_call > 0 and self.calls == self.inject_at_call:
                    data.xfrc_applied[0, 2] = self.force_n

        sq, sqd = _make_fake_snap(-82.0)
        q_nom = np.zeros(29, dtype=np.float32)
        env_ok = _FakeEnv()
        res = _evaluate_standup_rollout_blind_16b(
            env_ok,
            _FakeMujoco(env_ok),
            _FakeAC(),
            q_nom,
            "cpu",
            sq=sq,
            sqd=sqd,
            floor_gid=-1,
            base_torso_mass=10.0,
            dr_mu=0.8,
            dr_ms=1.0,
            standup_decimation=1,
            standup_step_dt=0.020,
            assist_force_n=0.0,
        )
        self.assertEqual(res["posture_bucket"], "supine")
        self.assertEqual(res["episode_steps"], 300)
        self.assertEqual(res["xfrc_measured_steps"], 300)
        self.assertEqual(res["assist_force_param_n"], 0.0)
        self.assertEqual(res["pre_step_xfrc_max_abs_n"], 0.0)
        self.assertEqual(res["pre_step_xfrc_torque_max_abs_nm"], 0.0)
        self.assertEqual(res["applied_assist_force_max_n"], 0.0)
        self.assertTrue(res["assist_force_blind_verified_zero"])

        # Inject an accidental 5 N torso force after step 0: measurement must detect it and fail closed!
        env_bad = _FakeEnv()
        with self.assertRaisesRegex(AssertionError, "xfrc_applied non-zero"):
            _evaluate_standup_rollout_blind_16b(
                env_bad,
                _FakeMujoco(env_bad, inject_at_call=1, force_n=5.0),
                _FakeAC(),
                q_nom,
                "cpu",
                sq=sq,
                sqd=sqd,
                floor_gid=-1,
                base_torso_mass=10.0,
                dr_mu=0.8,
                dr_ms=1.0,
                standup_decimation=1,
                standup_step_dt=0.020,
                assist_force_n=0.0,
            )

    def test_11_preview_hp_proxy_stage3_stats_and_balanced_disclosure(self) -> None:
        """[P2-4] HP criterion wording, dynamic Stage-3 logged stats, strict balanced bucket disclosure."""
        self.assertIn("proxy", HP_CRITERION_LABEL_16B.lower())
        self.assertIn("STO entered", HP_CRITERION_LABEL_16B)
        self.assertIn("25", HP_CRITERION_LABEL_16B)
        self.assertIn("STO entered", HP_YLABEL_16B)
        self.assertIn("25", HP_YLABEL_16B)
        self.assertNotIn("Head Protection Rate (%)", HP_YLABEL_16B)

        preview_src = (THIS_DIR / "phase16b_make_preview.py").read_text(encoding="utf-8")
        self.assertNotIn("Head Protection Rate (%)", preview_src)
        self.assertNotIn("Stage 3\\n(2.6M 0N)", preview_src)

        meta = {
            "total_env_steps": 5_001_600,
            "host_stage1_end_force_n": 160.0,
            "host_stage2_end_frac": 0.48,
        }
        hist = [
            {"env_steps": 100_000, "curriculum_stage": 1, "assist_force_max_n": 215.0},
            {"env_steps": 2_400_000, "curriculum_stage": 2, "assist_force_max_n": 0.2},
            {"env_steps": 2_448_000, "curriculum_stage": 3, "assist_force_max_n": 0.0},
            {"env_steps": 5_001_600, "curriculum_stage": 3, "assist_force_max_n": 0.0},
        ]
        st = compute_stage3_log_stats_16b(meta, hist)
        self.assertEqual(st["first_logged_stage3_steps"], 2_448_000)
        self.assertEqual(st["first_zero_assist_stage3_steps"], 2_448_000)
        self.assertEqual(st["zero_assist_logged_steps"], 2_553_600)
        self.assertEqual(st["total_env_steps"], 5_001_600)
        lbl3 = format_stage_label_16b(3, meta, hist)
        self.assertIn("2.45M", lbl3)
        self.assertIn("2.55M", lbl3)
        self.assertIn("logged", lbl3)
        self.assertNotIn("2.6M", lbl3)
        self.assertIn("160->0N", format_stage_label_16b(2, meta, hist))

        # Different history -> dynamically different Stage-3 label (never hardcoded)
        hist_alt = [
            {"env_steps": 1_750_000, "curriculum_stage": 2, "assist_force_max_n": 10.0},
            {"env_steps": 1_800_000, "curriculum_stage": 3, "assist_force_max_n": 0.0},
            {"env_steps": 5_000_000, "curriculum_stage": 3, "assist_force_max_n": 0.0},
        ]
        lbl3_alt = format_stage_label_16b(3, {"total_env_steps": 5_000_000}, hist_alt)
        self.assertIn("1.80M", lbl3_alt)
        self.assertIn("3.20M", lbl3_alt)
        self.assertNotEqual(lbl3, lbl3_alt)

        # Strict balanced title/disclosure helpers
        balanced_rep = {
            "train_posture_sampler": {
                "bucket_counts": {"supine": 12, "prone": 12, "side_lying": 0, "seated": 0},
                "active_buckets": ["supine", "prone"],
                "balanced_50_50_active": True,
            }
        }
        self.assertTrue(is_balanced_50_50_16b(balanced_rep))
        self.assertEqual(balanced_title_prefix_16b(balanced_rep), "Balanced HoST")
        disc = posture_bucket_disclosure_16b(balanced_rep)
        self.assertIn("sup=12", disc)
        self.assertIn("pro=12", disc)
        self.assertIn("50/50=TRUE", disc)

        # Hostile/mislabeled unbalanced report (old supine+side_lying failure mode) MUST NOT claim Balanced!
        unbalanced_rep = {
            "train_posture_sampler": {
                "bucket_counts": {"supine": 16, "prone": 0, "side_lying": 8, "seated": 0},
                "active_buckets": ["supine", "side_lying"],
                "balanced_50_50_active": True,
            }
        }
        self.assertFalse(is_balanced_50_50_16b(unbalanced_rep))
        self.assertIn("NOT 50/50", balanced_title_prefix_16b(unbalanced_rep))
        disc_u = posture_bucket_disclosure_16b(unbalanced_rep)
        self.assertIn("sup=16", disc_u)
        self.assertIn("pro=0", disc_u)
        self.assertIn("side=8", disc_u)
        self.assertIn("50/50=FALSE", disc_u)

        self.assertIn("unverified", balanced_title_prefix_16b({}))
        self.assertIn("undisclosed", posture_bucket_disclosure_16b({}))
        self.assertFalse(is_balanced_50_50_16b({}))


    def test_12_harvest_posture_targeted_zero_outcome_bias_and_decoupled_suite_b(self) -> None:
        """[P1-2] Fall harvest selects strictly by 3D-IMU posture + STO (zero HP/HIC cherry-picking) & decoupled Suite B."""
        dummy_snap = (np.zeros(36, dtype=np.float64), np.zeros(35, dtype=np.float64))
        base_kw = dict(
            ep_seed=7001,
            idx=1,
            target_posture="supine",
            dr_mu=0.8,
            dr_ms=1.0,
            floor_gid=0,
            base_torso_mass=10.0,
            substep_dt=0.002,
            s0_step_dt=0.020,
            jname_to_idx={},
        )
        supine_row = {
            "posture_bucket": "supine",
            "sto_entered": True,
            "hp_ok": True,
            "hic15": 12.0,
            "peak_abs_az_post_sto_mps2": 8.0,
        }
        with mock.patch("phase16b_eval._run_suite_b_episode_16b", return_value=(supine_row, dummy_snap)) as m:
            row, snap, meta = _harvest_posture_targeted_suite_b_16b(None, None, **base_kw)
            self.assertEqual(m.call_count, 1)
            self.assertIsNone(m.call_args.kwargs["fall_torque_pulse"])
            self.assertFalse(m.call_args.kwargs["canonical_lateral_shove"])
            self.assertEqual(row["posture_bucket"], "supine")
            self.assertIsNone(meta["chosen_fall_torque_pulse"])
            self.assertFalse(meta["outcome_filtered_on_hp_or_hic"])
            self.assertEqual(meta["chosen_bucket"], "supine")
            self.assertEqual(meta["target_posture"], "supine")
            self.assertEqual(len(meta["attempts"]), 1)

        # Supine target receiving a non-supine fall or sto_entered=False MUST fail closed.
        with mock.patch(
            "phase16b_eval._run_suite_b_episode_16b",
            return_value=({"posture_bucket": "prone", "sto_entered": True, "hp_ok": True, "hic15": 8.0, "peak_abs_az_post_sto_mps2": 4.0}, dummy_snap),
        ):
            with self.assertRaises(RuntimeError):
                _harvest_posture_targeted_suite_b_16b(None, None, **base_kw)

        # Prone target rejects wrong bucket or sto_entered=False, and ACCEPTS the first prone snapshot
        # EVEN WHEN hp_ok=False and hic15 > 20.0 (proving zero outcome-conditioned cherry-picking!).
        seen_pulses = []

        def _fake_run(_env: Any, _mj: Any, **kw_inner: Any) -> tuple[Dict[str, Any], Any]:
            self.assertFalse(kw_inner["canonical_lateral_shove"])
            seen_pulses.append(kw_inner["fall_torque_pulse"])
            i = len(seen_pulses) - 1
            if i == 0:
                return {"posture_bucket": "side_lying", "sto_entered": True, "hp_ok": True, "hic15": 8.0, "peak_abs_az_post_sto_mps2": 4.0}, dummy_snap
            if i == 1:
                return {"posture_bucket": "prone", "sto_entered": False, "hp_ok": False, "hic15": 8.0, "peak_abs_az_post_sto_mps2": 28.0}, dummy_snap
            return {"posture_bucket": "prone", "sto_entered": True, "hp_ok": False, "hic15": 42.5, "peak_abs_az_post_sto_mps2": 29.0}, dummy_snap

        prone_kw = dict(base_kw, ep_seed=8000, idx=0, target_posture="prone")
        with mock.patch("phase16b_eval._run_suite_b_episode_16b", side_effect=_fake_run):
            _row, _snap, meta_p = _harvest_posture_targeted_suite_b_16b(None, None, **prone_kw)
        self.assertEqual(len(meta_p["attempts"]), 3)
        self.assertEqual(len(seen_pulses), 3)
        chosen = POSTURE_HARNESS_CANDIDATES_16B[2]
        self.assertEqual(meta_p["chosen_fall_torque_pulse"], [chosen[0], float(chosen[1]), float(chosen[2]), float(chosen[3])])
        self.assertEqual(meta_p["candidate_index"], 2)
        self.assertEqual(meta_p["chosen_bucket"], "prone")
        self.assertFalse(meta_p["outcome_filtered_on_hp_or_hic"])
        self.assertFalse(meta_p["attempts"][2]["hp_ok"])
        self.assertGreater(meta_p["attempts"][2]["hic15"], 20.0)

        # Exhausting all physical candidates without achieving prone fails closed with RuntimeError.
        with mock.patch(
            "phase16b_eval._run_suite_b_episode_16b",
            return_value=({"posture_bucket": "side_lying", "sto_entered": True, "hp_ok": True, "hic15": 8.0, "peak_abs_az_post_sto_mps2": 4.0}, dummy_snap),
        ) as m_all:
            with self.assertRaises(RuntimeError):
                _harvest_posture_targeted_suite_b_16b(None, None, **prone_kw)
            self.assertEqual(m_all.call_count, len(POSTURE_HARNESS_CANDIDATES_16B))

        with self.assertRaises(ValueError):
            _harvest_posture_targeted_suite_b_16b(None, None, **dict(base_kw, target_posture="side_lying"))

        # Static AST verification: canonical 55 N mechanical shove is restored in Suite B-Hard AND
        # `suite_b_variants` never consumes harvested `row_qdd` / `chosen_pulse`!
        eval_src = (THIS_DIR / "phase16b_eval.py").read_text(encoding="utf-8")
        self.assertIn("wrench_n = 55.0 if (canonical_lateral_shove", eval_src)
        self.assertIn('detect_source="mech_shove" if wrench_n > 0 else "stereo_b4"', eval_src)
        self.assertIn("canonical_lateral_shove=True", eval_src)
        self.assertNotIn("chosen_pulse", eval_src)
        self.assertNotIn('float(row["hic15"]) <= 20.0', eval_src)

    def test_13_runner_16b_env_restore_420s_drive_dinov2_and_failure_diag(self) -> None:
        """Hardened 16B Colab setup: >=420 s zstd extract, 3-try Drive download, Drive-first DINOv2 & failure diag."""
        import phase16b_colab_runner as p16r

        self.assertGreaterEqual(p16r.ENV_PACK_DOWNLOAD_TIMEOUT_S_16B, 600.0)
        self.assertGreaterEqual(p16r.ENV_PACK_EXTRACT_TIMEOUT_S_16B, 420.0)
        self.assertGreaterEqual(p16r.ASSET_DOWNLOAD_RETRIES_16B, 3)
        self.assertEqual(p16r.FAILURE_DIAG_NAME_16B, "phase16b_failure_diag.json")
        self.assertEqual(p16r.FAILURE_MANIFEST_NAME_16B, "phase16b_failure_manifest.sha256.json")

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "pack.bin"
            calls = {"n": 0}
            sleeps: List[float] = []

            class _FlakyDL:
                def download_file(self, rel_path: str, dst_path: Path, deadline: float) -> int:
                    calls["n"] += 1
                    dst_path.write_bytes(b"partial")
                    if calls["n"] < 3:
                        raise ConnectionError("Simulated transient stream reset")
                    dst_path.write_bytes(b"complete_payload")
                    return 16

            got = p16r.download_drive_file_with_retries_16b(
                _FlakyDL(),  # type: ignore[arg-type]
                "Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst",
                dst,
                max_retries=3,
                retry_sleep_s=2.0,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(got, 16)
            self.assertEqual(calls["n"], 3)
            self.assertEqual(sleeps, [2.0, 4.0])
            self.assertEqual(dst.read_bytes(), b"complete_payload")

            # Forbidden Drive target blocked before download!
            with self.assertRaises(Exception):
                p16r.download_drive_file_with_retries_16b(
                    _FlakyDL(),  # type: ignore[arg-type]
                    "Restricted_Tenant/evil.bin",
                    dst,
                )

        runner_src = (THIS_DIR / "phase16b_colab_runner.py").read_text(encoding="utf-8")
        self.assertIn("restore_emb_mujoco_env_pack_16b", runner_src)
        self.assertIn("pull_inputs_and_dinov2_16b", runner_src)
        self.assertIn("Embodied_AI_Cloud/weights/dinov2-small/", runner_src)
        self.assertIn("FAILURE_DIAG_NAME_16B", runner_src)
        self.assertIn("FAILURE_MANIFEST_NAME_16B", runner_src)


if __name__ == "__main__":
    unittest.main()
