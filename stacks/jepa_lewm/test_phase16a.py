#!/usr/bin/env python3
"""Comprehensive Mac CPU Unit Tests for Phase 16A (`0.00 CU`).

Verifies EVERY Phase 16A deliverable & inherited Phase 15A invariant:
  1. `PegAdmittanceResidualPPO16A` (NumPy mirror + PyTorch source invariants + live PyTorch if available):
     exact zero-init equivalence to Arm B, bounded `0.14 * tanh(u)`, `init_log_std = -2.3`,
     log-ratio clamp `[-15.0, 15.0]` before `exp`, finite PPO updates, native dense reward + force-safety penalty.
  2. Strict non-privileged obs (`97D`, `assert_non_privileged_obs`), `< 8000` demo + RL train seed isolation,
     and deterministic CPU mock harness confirming zero-init Arm B parity, finite online PPO updates,
     and active `CartesianAdmittanceFilter15A` force spike reduction with residual RL active.
  3. Phase 15A `P2-1` Fix: `exact_mcnemar_16a` returns full float precision `4.76837158203125e-7`
     (`p_value_str == "4.77e-7"`, NEVER `0.0`!) on `22:0`, plus full-precision `exact_wilcoxon_16a`.
  4. Phase 15A `P2-2` Fix: True JEPA-CTS Adaptive-Gated Recovery (`CTSGatedRecoveryController16A`):
     - `cts_in_support == True` retry #1 SKIPS redundant `RE_HOME` and takes direct in-place `CoWM-Selection (K=4)`;
     - `cts_in_support == False` immediately triggers deterministic `RE_HOME_TO_READY`;
     - `cts_in_support == True` retry #2 escalates to `RE_HOME_TO_READY` fallback;
     - S0 safety precedence immediately aborts active `RE_HOMING` on mid-rehome overforce.
  5. Full 7-axis x 12-seed (84 eps/arm) CPU mock rollout confirming `28/28/28` symmetric faults,
     `prev_grip_cmd < 0.0` no-false-slip gate, `s1_interruptions_during_normal == 0`, exact CTS counter
     accounting, and full-precision exact McNemar `p` in `summarize_faulted_and_clean_subsets_16a`.
  6. Unified `>= 65 s` Drive 403/429 backoff (`(65.0, 90.0, 120.0, 150.0)`) + `>= 2.0 s` pacing +
     `validate_drive_target`, inline atomic `/dev/shm` `0o600`, AST audit across `phase16a_*.py`,
     and `phase16a_colab_launch.py --dry-run` (`0.00 CU`).
  7. Zero-overlap 4-panel `phase16a_make_preview.py` rendering with exact sci-notation `p=4.77e-7`,
     CTS adaptive-gated badge, VRAM inset, 3-arm Peg (`DP+CoWM Vis` vs `DP+CoWM+Adm` vs `DP+Adm+ResRL`), `< 1 MB`.
"""

from __future__ import annotations

import ast
import base64
import concurrent.futures
import json
import math
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13a_recoverable_fsm import DesktopFSMState  # noqa: E402
from phase13a_tier1_env import (  # noqa: E402
    OOD_AXES_7_13A,
    assert_non_privileged_obs,
    sample_axis_perturbation,
)
from phase13a_vlm_client import SubgoalCommand, VLMClientConfig, VLMPlannerClient  # noqa: E402
from phase14a_eval_pipeline import (  # noqa: E402
    VLMTelemetryTracker,
    run_timeout_2s_injection_test,
    sample_symmetric_physical_fault,
)
from phase15a_eval_pipeline import compute_non_privileged_cts_latent_15a  # noqa: E402
from phase15a_peg_policy import LeWMOnlineResidualCalibrator15A  # noqa: E402
from phase15a_recovery_skills import (  # noqa: E402
    READY_QPOS_PANDA,
    JEPACTSCompiledMemory15A,
    ReHomeBridgeConfig15A,
)
from phase16a_colab_launch import (  # noqa: E402
    DEFAULT_PEG_RL_STEPS_16A,
    MAX_CU_BUDGET_16A,
    POST_STOP_SETTLE_S_16A,
    _zero_shred,
    build_remote_shm_write_0600_snippet,
    write_secret_file_0600,
)
from phase16a_colab_runner import (  # noqa: E402
    DRIVE_RUN_BASE_16A,
    INTER_FILE_PACE_S_16A,
    RATE_LIMIT_BACKOFF_SCHEDULE_16A,
    PacedDriveUploader16A,
    write_shm_secret_0600,
)
from phase16a_eval_pipeline import (  # noqa: E402
    ARMS_16A,
    BLIND_SEEDS_16A,
    CTS_COMPILE_SEEDS_16A,
    CTSGatedRecoveryController16A,
    PHASE16A_COMPOUND_FAULT_STEP,
    compute_fault_injection_symmetry_16a,
    derive_s2_s1_boundary_isolated_16a,
    make_phase16a_compound_fault_spec,
    run_single_episode_16a,
    s1_normal_execution_violates_boundary_16a,
    s2_async_replan_submission_violates_boundary_16a,
    summarize_faulted_and_clean_subsets_16a,
)
from phase16a_make_preview import (  # noqa: E402
    PANEL_C_INSET_BOUNDS_16A,
    PANEL_C_YLIM_SCALE_16A,
    format_cts_recovery_badge_16a,
    format_fault_symmetry_badge_16a,
    format_peg_demo_caption_16a,
    render_preview_16a,
)
from phase16a_peg_residual_rl import (  # noqa: E402
    PEG_BLIND_SEEDS_16A,
    PEG_DEMO_SEEDS_16A,
    PEG_RL_TRAIN_SEEDS_16A,
    PEG_VAL_SEEDS_16A,
    PPO_LOG_RATIO_CLAMP_16A,
    RESIDUAL_ACTION_SCALE_16A,
    RESIDUAL_INIT_LOG_STD_16A,
    RESIDUAL_OBS_DIM_16A,
    PureNumPyPegResidualPPO16A,
    ResidualPPOConfig16A,
    assert_peg_16a_seed_isolation,
    build_peg_residual_ppo_16a,
    build_residual_rl_obs_16a,
    compute_gae_returns_16a,
    compute_peg_rl_reward_16a,
    exact_mcnemar_16a,
    exact_wilcoxon_16a,
    format_exact_p_16a,
    run_cpu_mock_peg_residual_rl_verification,
)


class _MockCTSGatedTabletopEnv16A:
    """Deterministic Mac CPU mock where disturbed episodes can recover via direct CoWM OR RE_HOME_TO_READY."""

    def __init__(self, *, allow_direct_cowm_recovery: bool = True) -> None:
        self.act_low = np.array([-2.89, -1.76, -2.89, -3.07, -2.89, -0.01, -2.89, -1.0], dtype=np.float32)
        self.act_high = np.array([2.89, 1.76, 2.89, -0.06, 2.89, 3.75, 2.89, 1.0], dtype=np.float32)
        self.allow_direct_cowm_recovery = bool(allow_direct_cowm_recovery)
        self.q = np.zeros(9, dtype=np.float32)
        self.step_count = 0
        self.disturbed = False
        self.recovered_after_disturb = False
        self.steps_after_recover = 0
        self.cowm_kick_received = False

    def reset(self, seed: int) -> Dict[str, Any]:
        self.q = np.zeros(9, dtype=np.float32)
        self.q[:7] = READY_QPOS_PANDA.copy()
        self.q[7:9] = 0.04
        self.step_count = 0
        self.disturbed = False
        self.recovered_after_disturb = False
        self.steps_after_recover = 0
        self.cowm_kick_received = False
        return self._obs(is_grasped=False, is_success=False)

    def apply_mock_physical_slip(self, dx: float, dy: float) -> None:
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

        if self.disturbed and (not self.recovered_after_disturb):
            err_home = float(np.max(np.abs(self.q[:7] - READY_QPOS_PANDA)))
            if err_home <= 0.12 and a[7] > 0.5:
                self.recovered_after_disturb = True
                self.steps_after_recover = 0
            elif self.allow_direct_cowm_recovery and self.cowm_kick_received:
                self.recovered_after_disturb = True
                self.steps_after_recover = 0
        elif self.recovered_after_disturb:
            self.steps_after_recover += 1

        if not self.disturbed:
            grasped = 5 <= self.step_count <= 16
            success = self.step_count >= 18
        else:
            grasped = self.recovered_after_disturb and (self.steps_after_recover >= 3)
            success = self.recovered_after_disturb and (self.steps_after_recover >= 8)
        return self._obs(is_grasped=grasped, is_success=success)


class TestPhase16A(unittest.TestCase):
    def test_01_peg_residual_ppo_zero_init_finite_update_and_clamp(self) -> None:
        # 1) PyTorch source invariants
        src = (THIS_DIR / "phase16a_peg_residual_rl.py").read_text(encoding="utf-8")
        for tok in (
            "nn.init.zeros_(self.mu_head.weight)",
            "nn.init.zeros_(self.mu_head.bias)",
            "torch.clamp(new_lp - old_lp_t[idx], -clamp_lim, clamp_lim)",
            "torch.exp(log_ratio)",
            "pol.strip_privileged_modules_for_deploy()",
            'reward_mode="dense"',
            "assert_non_privileged_obs",
        ):
            self.assertIn(tok, src, f"Missing Peg Residual PPO invariant {tok!r}")

        self.assertEqual(RESIDUAL_OBS_DIM_16A, 97)
        self.assertAlmostEqual(RESIDUAL_ACTION_SCALE_16A, 0.14, places=6)
        self.assertAlmostEqual(RESIDUAL_INIT_LOG_STD_16A, -2.3, places=6)
        self.assertAlmostEqual(PPO_LOG_RATIO_CLAMP_16A, 15.0, places=6)

        # 2) Pure-NumPy behavioral checks
        cfg = ResidualPPOConfig16A(rollout_steps=32, ppo_epochs=4, lr=5e-3)
        ppo = PureNumPyPegResidualPPO16A(cfg, seed=1601)
        rng = np.random.default_rng(1601)
        obs = rng.standard_normal((8, RESIDUAL_OBS_DIM_16A)).astype(np.float32)

        # Exact zero-init: delta_a_rl == 0.0 identically at initialization!
        d0 = ppo.act_deterministic(obs)
        self.assertEqual(d0.shape, (8, 8))
        self.assertTrue(np.allclose(d0, 0.0, atol=1e-12), "Zero-init residual PPO must output exact 0.0!")
        self.assertTrue(np.allclose(ppo.log_std, -2.3, atol=1e-6))

        # Log-ratio clamp [-15.0, 15.0] before exp prevents Inf/NaN even under extreme shifts!
        ratios, log_rs = ppo.compute_clamped_ratio(
            np.array([1000.0, -1000.0, 0.5]), np.array([0.0, 0.0, 0.0])
        )
        self.assertTrue(np.all(np.isfinite(ratios)))
        self.assertAlmostEqual(float(log_rs[0]), 15.0, places=6)
        self.assertAlmostEqual(float(log_rs[1]), -15.0, places=6)
        self.assertAlmostEqual(float(ratios[0]), math.exp(15.0), places=3)
        self.assertAlmostEqual(float(ratios[1]), math.exp(-15.0), places=9)

        # Reward shaping formula check
        r_hi, f_pen, s_pen = compute_peg_rl_reward_16a(1.5, 40.0, np.full(8, 0.1, dtype=np.float32))
        self.assertAlmostEqual(f_pen, 0.005 * 20.0, places=6)
        self.assertAlmostEqual(s_pen, 0.02 * 0.01, places=6)
        self.assertAlmostEqual(r_hi, 1.5 - 0.1 - 0.0002, places=6)
        _, f_pen_low, _ = compute_peg_rl_reward_16a(1.0, 15.0, np.zeros(8, dtype=np.float32))
        self.assertEqual(f_pen_low, 0.0)

        # Finite PPO update + action bound <= 0.14
        obs_b = rng.standard_normal((32, RESIDUAL_OBS_DIM_16A)).astype(np.float32)
        u_list, lp_list, val_list = [], [], []
        for i in range(32):
            da, u, lp, val = ppo.sample_action(obs_b[i], deterministic=False, rng=rng)
            self.assertTrue(np.all(np.abs(da) <= 0.14 + 1e-6))
            u_list.append(u); lp_list.append(lp); val_list.append(val)
        rew_b = rng.uniform(0.0, 2.0, size=32).astype(np.float32)
        done_b = np.zeros(32, dtype=np.float32)
        done_b[-1] = 1.0
        adv_b, ret_b = compute_gae_returns_16a(rew_b, np.asarray(val_list), done_b, last_value=0.0)
        st = ppo.ppo_update(obs_b, np.stack(u_list), np.asarray(lp_list), adv_b, ret_b)
        self.assertTrue(all(math.isfinite(v) for v in st.values()))
        d1 = ppo.act_deterministic(obs)
        self.assertTrue(np.all(np.isfinite(d1)))
        self.assertTrue(np.all(np.abs(d1) <= 0.14 + 1e-6))
        self.assertGreater(float(np.max(np.abs(d1))), 1e-6, "PPO update must move residual actor off zero!")

        # Optional live PyTorch check if torch is installed
        try:
            import torch  # type: ignore
        except ImportError:
            torch = None
        if torch is not None:
            m_t = build_peg_residual_ppo_16a(cfg)
            xt = torch.randn(4, RESIDUAL_OBS_DIM_16A)
            self.assertTrue(torch.allclose(m_t.act_deterministic(xt), torch.zeros(4, 8), atol=1e-12))

    def test_02_peg_non_privileged_obs_seed_isolation_and_cpu_mock_harness(self) -> None:
        # 1) Non-privileged obs builder & firewall
        v64 = np.ones(64, dtype=np.float32) / 8.0
        p18 = np.zeros(18, dtype=np.float32)
        w7 = np.zeros(7, dtype=np.float32)
        a8 = np.zeros(8, dtype=np.float32)
        vec = build_residual_rl_obs_16a(
            v64, p18, w7, a8, base_rgb=np.zeros((8, 8, 3), dtype=np.uint8), wrist_rgb=np.zeros((8, 8, 3), dtype=np.uint8)
        )
        self.assertEqual(vec.shape, (97,))
        with self.assertRaises(AssertionError):
            assert_non_privileged_obs({"proprio": p18, "peg_pos": [0.1, 0.2, 0.3]})
        with self.assertRaises(AssertionError):
            assert_non_privileged_obs({"proprio": p18, "hole_pose": [0.1, 0.2, 0.3]})

        # 2) Strict < 8000 demo & RL train seed isolation vs >= 8000 blind
        assert_peg_16a_seed_isolation(PEG_DEMO_SEEDS_16A, PEG_RL_TRAIN_SEEDS_16A, PEG_BLIND_SEEDS_16A, val_seeds=PEG_VAL_SEEDS_16A)
        self.assertLess(max(PEG_DEMO_SEEDS_16A), 8000)
        self.assertLess(max(PEG_RL_TRAIN_SEEDS_16A), 8000)
        self.assertGreaterEqual(min(PEG_BLIND_SEEDS_16A), 8000)
        with self.assertRaises(AssertionError):
            assert_peg_16a_seed_isolation(PEG_DEMO_SEEDS_16A, [5000, 8000], PEG_BLIND_SEEDS_16A)

        # 3) Full deterministic CPU mock harness
        mock_res = run_cpu_mock_peg_residual_rl_verification(rl_steps=128, seed_rl_start=5000)
        self.assertAlmostEqual(mock_res["zero_init_max_diff"], 0.0, places=10, msg="Zero-init Arm C MUST match Arm B!")
        self.assertGreaterEqual(mock_res["updates_completed"], 2)
        self.assertTrue(mock_res["all_finite"])
        self.assertLess(mock_res["max_rl_seed_used"], 8000)
        self.assertGreaterEqual(mock_res["wall_adm_active_steps"], 1)
        self.assertLess(
            mock_res["wall_peak_force_with_adm_n"],
            mock_res["wall_peak_force_no_adm_n"] * 0.70,
            f"Admittance must stay active and cut force with residual RL: {mock_res}",
        )

    def test_03_exact_mcnemar_16a_and_wilcoxon_full_precision(self) -> None:
        # Phase 15A P2-1 Fix: 22:0 MUST preserve full float precision 4.76837158203125e-7 (NOT 0.0!)
        res_22 = exact_mcnemar_16a([1] * 22 + [0] * 6, [0] * 28)
        expected_22 = 2.0 * (0.5 ** 22)
        self.assertEqual(res_22["a_only"], 22)
        self.assertEqual(res_22["b_only"], 0)
        self.assertGreater(res_22["p_value"], 0.0, "Exact McNemar p must NEVER round down to 0.0!")
        self.assertAlmostEqual(res_22["p_value"], expected_22, delta=1e-15)
        self.assertEqual(res_22["p_value_str"], "4.77e-7")

        res_17 = exact_mcnemar_16a([1] * 17 + [0] * 11, [0] * 28)
        self.assertAlmostEqual(res_17["p_value"], 2.0 * (0.5 ** 17), delta=1e-15)
        self.assertEqual(res_17["p_value_str"], "1.53e-5")

        res_18 = exact_mcnemar_16a([1] * 18 + [0] * 10, [0] * 28)
        self.assertAlmostEqual(res_18["p_value"], 2.0 * (0.5 ** 18), delta=1e-15)
        self.assertEqual(res_18["p_value_str"], "7.63e-6")

        res_28 = exact_mcnemar_16a([1] * 28, [0] * 28)
        self.assertGreater(res_28["p_value"], 0.0)
        self.assertEqual(res_28["p_value_str"], "7.45e-9")

        res_tie = exact_mcnemar_16a([1, 0, 1], [1, 0, 1])
        self.assertEqual(res_tie["p_value"], 1.0)
        self.assertEqual(res_tie["p_value_str"], "1.0")

        self.assertEqual(format_exact_p_16a(4.76837158203125e-7), "4.77e-7")
        self.assertEqual(format_exact_p_16a(0.004811), "0.0048")

        # Full-precision exact Wilcoxon check (24 pairs -> 2^-23 ~ 1.19e-7, NEVER 0.0!)
        a_f = [10.0 + 0.1 * i for i in range(24)]
        b_f = [45.0 + 0.2 * i for i in range(24)]
        w_res = exact_wilcoxon_16a(a_f, b_f)
        ref_p = float(stats.wilcoxon(a_f, b_f, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
        self.assertEqual(w_res["method"], "exact")
        self.assertGreater(w_res["p_value"], 0.0)
        self.assertAlmostEqual(w_res["p_value"], ref_p, delta=1e-15)
        self.assertEqual(w_res["p_value_str"], "1.19e-7")

    def test_04_true_jepa_cts_adaptive_gated_recovery_all_branches(self) -> None:
        # Compile strictly < 8000 JEPA-CTS memory
        cts = JEPACTSCompiledMemory15A(support_radius_r=0.35)
        traj = np.stack([np.array([0.0, 0.0, float(k) * 0.1], dtype=np.float32) for k in range(6)], axis=0)
        cts.compile_from_trajectories([traj], train_seeds=[7991], success_flags=[True])
        cmd_ok = SubgoalCommand("stack", (0.5, 0.5), (0.5, 0.5), 35.0, 6.0, status="ok")
        z_in = np.array([0.0, 0.0, 0.1], dtype=np.float32)
        z_off = np.array([3.0, -2.5, 1.0], dtype=np.float32)
        q_cur = READY_QPOS_PANDA + 0.15

        # Case A: In-support Retry #1 -> SKIP redundant RE_HOME, trigger direct CoWM!
        ctrl_in = CTSGatedRecoveryController16A(
            rehome_cfg=ReHomeBridgeConfig15A(re_home_steps=6, settle_steps=1, max_retries=2),
            cts_gated_rehome=True,
        )
        d1 = ctrl_in.on_retry(
            fsm_state=DesktopFSMState.RETRY,
            fsm_retry_count=1,
            active_cmd=cmd_ok,
            cur_q7=q_cur,
            cts_memory=cts,
            z_cur_latent=z_in,
        )
        self.assertEqual(d1.action_taken, "cts_in_support_direct_cowm")
        self.assertFalse(d1.started_rehome, "In-support retry #1 must SKIP redundant RE_HOME!")
        self.assertTrue(d1.trigger_direct_cowm)
        self.assertTrue(d1.flush_s1_buffer)
        self.assertFalse(ctrl_in.is_active)
        self.assertEqual(ctrl_in.stats.cts_in_support_direct_cowm_recoveries, 1)
        self.assertEqual(ctrl_in.stats.total_rehomes, 0)

        # Case B: In-support Retry #2 (second fault) -> escalate to RE_HOME_TO_READY fallback!
        d2 = ctrl_in.on_retry(
            fsm_state=DesktopFSMState.RETRY,
            fsm_retry_count=2,
            active_cmd=cmd_ok,
            cur_q7=q_cur,
            cts_memory=cts,
            z_cur_latent=z_in,
        )
        self.assertEqual(d2.action_taken, "cts_in_support_retry2_fallback_rehome")
        self.assertTrue(d2.started_rehome, "Retry #2 must escalate to RE_HOME_TO_READY fallback!")
        self.assertTrue(ctrl_in.is_active)
        self.assertEqual(ctrl_in.stats.cts_in_support_retry2_fallback_rehomes, 1)
        self.assertEqual(ctrl_in.stats.total_rehomes, 1)

        # Case C: Off-support Retry #1 -> IMMEDIATELY trigger RE_HOME_TO_READY!
        ctrl_off = CTSGatedRecoveryController16A(
            rehome_cfg=ReHomeBridgeConfig15A(re_home_steps=6, settle_steps=1, max_retries=2),
            cts_gated_rehome=True,
        )
        d_off = ctrl_off.on_retry(
            fsm_state=DesktopFSMState.RETRY,
            fsm_retry_count=1,
            active_cmd=cmd_ok,
            cur_q7=q_cur,
            cts_memory=cts,
            z_cur_latent=z_off,
        )
        self.assertEqual(d_off.action_taken, "cts_off_support_rehome")
        self.assertTrue(d_off.started_rehome, "Off-support state must immediately trigger RE_HOME_TO_READY!")
        self.assertTrue(ctrl_off.is_active)
        self.assertEqual(ctrl_off.stats.cts_off_support_rehomes, 1)
        self.assertEqual(ctrl_off.stats.total_rehomes, 1)

        # Case D: End-to-end episode check for In-Support Direct CoWM vs Off-Support ReHome & S0 safety abort
        env = _MockCTSGatedTabletopEnv16A(allow_direct_cowm_recovery=True)
        telemetry = VLMTelemetryTracker()
        vlm = VLMPlannerClient(
            VLMClientConfig(),
            mock_generate_fn=lambda rgb, p: (
                '{"skill_id":"stack","target_uv":[0.5,0.5],"goal_uv":[0.5,0.5],"max_force_n":35,"timeout_s":6,"rationale":"ok"}'
            ),
        )
        try:
            # Build wide-radius CTS (covers retracted state -> in_support=True) and tight-radius CTS (off_support!)
            nom = []
            st0 = env.reset(seed=7992)
            for k in range(10):
                nom.append(compute_non_privileged_cts_latent_15a(st0["proprio_16d"], st0["base_rgb"], st0["hand_rgb"]))
                st0 = env.step_action(np.concatenate([READY_QPOS_PANDA + 0.01 * k, np.array([-1.0], dtype=np.float32)]))
            cts_wide = JEPACTSCompiledMemory15A(support_radius_r=5.0)
            cts_wide.compile_from_trajectories([np.stack(nom, axis=0)], train_seeds=[7992], success_flags=[True])
            cts_tight = JEPACTSCompiledMemory15A(support_radius_r=0.05)
            cts_tight.compile_from_trajectories([np.stack(nom, axis=0)], train_seeds=[7992], success_flags=[True])

            def _s1_direct(step_i, b, w, prop, pb, ph, fr, use_cowm_sel, cal=None):
                if use_cowm_sel:
                    env.cowm_kick_received = True
                return np.concatenate([READY_QPOS_PANDA + 0.15, np.array([-1.0], dtype=np.float32)])

            # In-support episode -> direct CoWM without RE_HOME!
            res_in = run_single_episode_16a(
                env=env,
                arm_name="arm2_vlm_cali_cts_gated_fsm",
                axis="lighting_shift",
                seed=8001,
                spec=sample_axis_perturbation("lighting_shift", 8001),
                fault_spec=sample_symmetric_physical_fault(8001),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=_s1_direct,
                reset_s1_buffer_fn=lambda: None,
                extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                vlm=vlm,
                telemetry=telemetry,
                cts_memory=cts_wide,
                cts_gated_rehome=True,
                max_steps=45,
                ready_qpos_7=READY_QPOS_PANDA,
            )
            self.assertEqual(res_in.cts_in_support_direct_cowm_recoveries, 1)
            self.assertEqual(res_in.total_rehomes, 0)
            self.assertEqual(res_in.cowm_recovery_selections, 1)
            self.assertEqual(res_in.success, 1)

            # Off-support episode -> immediate RE_HOME_TO_READY!
            res_off = run_single_episode_16a(
                env=env,
                arm_name="arm2_vlm_cali_cts_gated_fsm",
                axis="lighting_shift",
                seed=8001,
                spec=sample_axis_perturbation("lighting_shift", 8001),
                fault_spec=sample_symmetric_physical_fault(8001),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=_s1_direct,
                reset_s1_buffer_fn=lambda: None,
                extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                vlm=vlm,
                telemetry=telemetry,
                cts_memory=cts_tight,
                cts_gated_rehome=True,
                max_steps=45,
                ready_qpos_7=READY_QPOS_PANDA,
                rehome_cfg=ReHomeBridgeConfig15A(re_home_steps=6, settle_steps=1, max_retries=2),
            )
            self.assertEqual(res_off.cts_off_support_rehomes, 1)
            self.assertEqual(res_off.total_rehomes, 1)
            self.assertEqual(res_off.rehome_completed, 1)
            self.assertEqual(res_off.success, 1)

            # S0 safety precedence: mid-rehome 60 N overforce aborts active RE_HOMING!
            w_idx = {"i": 0}

            def _mid_rehome_spike() -> np.ndarray:
                t = w_idx["i"]
                w_idx["i"] += 1
                if t == 18:
                    return np.array([0.0, 0.0, -60.0, 0.0, 0.0, 0.0], dtype=np.float32)
                return np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32)

            res_saf = run_single_episode_16a(
                env=env,
                arm_name="arm2_vlm_cali_cts_gated_fsm",
                axis="lighting_shift",
                seed=8001,
                spec=sample_axis_perturbation("lighting_shift", 8001),
                fault_spec=sample_symmetric_physical_fault(8001),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=_s1_direct,
                reset_s1_buffer_fn=lambda: None,
                extract_wrench_fn=_mid_rehome_spike,
                vlm=vlm,
                telemetry=telemetry,
                cts_memory=cts_tight,
                cts_gated_rehome=True,
                max_steps=40,
                ready_qpos_7=READY_QPOS_PANDA,
                rehome_cfg=ReHomeBridgeConfig15A(re_home_steps=10, settle_steps=1, max_retries=2),
            )
            self.assertIsNotNone(res_saf.cts_recovery_summary)
            self.assertGreaterEqual(res_saf.cts_recovery_summary["rehome_aborted_safety"], 1)
        finally:
            vlm.close()

    def test_05_symmetric_28_28_28_faults_cts_gated_84eps_and_full_p(self) -> None:
        env = _MockCTSGatedTabletopEnv16A(allow_direct_cowm_recovery=True)
        telemetry = VLMTelemetryTracker()
        vlm = VLMPlannerClient(
            VLMClientConfig(),
            mock_generate_fn=lambda rgb, p: (
                '{"skill_id":"stack","target_uv":[0.5,0.5],"goal_uv":[0.5,0.5],"max_force_n":35,"timeout_s":6,"rationale":"ok"}'
            ),
        )
        cts = JEPACTSCompiledMemory15A(support_radius_r=5.0)
        nom = []
        st0 = env.reset(seed=7995)
        for k in range(10):
            nom.append(compute_non_privileged_cts_latent_15a(st0["proprio_16d"], st0["base_rgb"], st0["hand_rgb"]))
            st0 = env.step_action(np.concatenate([READY_QPOS_PANDA + 0.01 * k, np.array([-1.0], dtype=np.float32)]))
        cts.compile_from_trajectories([np.stack(nom, axis=0)], train_seeds=[7995], success_flags=[True])

        all_outcomes: Dict[str, List[int]] = {a: [] for a in ARMS_16A}
        all_faults: Dict[str, List[bool]] = {a: [] for a in ARMS_16A}
        arm2_rh: List[int] = []
        arm2_dc: List[int] = []
        fault_eps_by_arm: Dict[str, int] = {a: 0 for a in ARMS_16A}
        overforce_by_arm: Dict[str, int] = {a: 0 for a in ARMS_16A}
        slip_by_arm: Dict[str, int] = {a: 0 for a in ARMS_16A}
        normal_interrupts = 0
        normal_policy_steps_total = 0
        async_replans_total = 0
        async_outside_reobserve_total = 0
        sync_after_step0_total = 0
        tot_off_rh = 0
        tot_in_dc = 0
        tot_r2_rh = 0
        tot_rh = 0

        # Phase 16A P1-1 compound fault spec co-locates overforce + slip at the same deterministic step.
        norm_spec = make_phase16a_compound_fault_spec(sample_symmetric_physical_fault(8001))
        self.assertTrue(norm_spec.inject_fault)
        self.assertEqual(norm_spec.overforce_step, PHASE16A_COMPOUND_FAULT_STEP)
        self.assertEqual(norm_spec.slip_step, norm_spec.overforce_step)
        clean_spec = sample_symmetric_physical_fault(8002)
        self.assertIs(make_phase16a_compound_fault_spec(clean_spec), clean_spec)

        def _s1_mock(step_i, b, w, prop, pb, ph, fr, use_cowm_sel, cal=None):
            if use_cowm_sel:
                env.cowm_kick_received = True
            return np.concatenate(
                [READY_QPOS_PANDA + np.array([0.05, 0.12, 0.0, 0.08, 0.0, 0.0, 0.0], dtype=np.float32),
                 np.array([1.0 if step_i >= 16 else -1.0], dtype=np.float32)]
            )

        try:
            for axis in OOD_AXES_7_13A:
                for s in BLIND_SEEDS_16A[:12]:
                    spec = sample_axis_perturbation(axis, s)
                    fspec = sample_symmetric_physical_fault(s)
                    for arm in ARMS_16A:
                        res = run_single_episode_16a(
                            env=env,
                            arm_name=arm,
                            axis=axis,
                            seed=s,
                            spec=spec,
                            fault_spec=fspec,
                            instr="Stack the red cube onto the green cube.",
                            s1_policy_step_fn=_s1_mock,
                            reset_s1_buffer_fn=lambda: None,
                            extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                            vlm=(vlm if arm != "arm0_flat" else None),
                            telemetry=telemetry,
                            cts_memory=cts,
                            cts_gated_rehome=True,
                            max_steps=45,
                            ready_qpos_7=READY_QPOS_PANDA,
                            rehome_cfg=ReHomeBridgeConfig15A(re_home_steps=6, settle_steps=1, max_retries=2),
                        )
                        all_outcomes[arm].append(res.success)
                        all_faults[arm].append(res.fault_injected_episode)
                        overforce_by_arm[arm] += res.injected_overforce_events
                        slip_by_arm[arm] += res.injected_slip_events
                        if res.fault_injected_episode:
                            fault_eps_by_arm[arm] += 1
                            self.assertEqual(res.injected_overforce_events, 1)
                            self.assertEqual(res.injected_slip_events, 1)
                            self.assertIn((PHASE16A_COMPOUND_FAULT_STEP, "physical_overforce_impulse"), res.injected_event_steps)
                            self.assertIn((PHASE16A_COMPOUND_FAULT_STEP, "physical_gripper_slip"), res.injected_event_steps)
                            if arm == "arm1_vlm_cali_no_rec":
                                self.assertIsNotNone(res.fsm_summary)
                                self.assertEqual(res.fsm_summary["final_state"], "SAFE_REFUSAL")
                        else:
                            self.assertEqual(res.injected_overforce_events, 0)
                            self.assertEqual(res.injected_slip_events, 0)
                        normal_interrupts += res.s1_interruptions_during_normal
                        normal_policy_steps_total += res.s1_normal_policy_steps
                        async_replans_total += res.s2_async_replans_submitted
                        async_outside_reobserve_total += res.s2_async_replans_submitted_outside_reobserve
                        sync_after_step0_total += res.s2_sync_vlm_calls_after_step0
                        if arm == "arm2_vlm_cali_cts_gated_fsm":
                            arm2_rh.append(res.total_rehomes)
                            arm2_dc.append(res.cts_in_support_direct_cowm_recoveries)
                            tot_off_rh += res.cts_off_support_rehomes
                            tot_in_dc += res.cts_in_support_direct_cowm_recoveries
                            tot_r2_rh += res.cts_in_support_retry2_fallback_rehomes
                            tot_rh += res.total_rehomes
        finally:
            vlm.close()

        self.assertEqual(
            fault_eps_by_arm,
            {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, "arm2_vlm_cali_cts_gated_fsm": 28},
        )
        self.assertEqual(
            overforce_by_arm,
            {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, "arm2_vlm_cali_cts_gated_fsm": 28},
        )
        self.assertEqual(
            slip_by_arm,
            {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, "arm2_vlm_cali_cts_gated_fsm": 28},
        )
        sym = compute_fault_injection_symmetry_16a(fault_eps_by_arm, overforce_by_arm, slip_by_arm)
        self.assertTrue(sym["fault_injection_symmetric"])
        self.assertTrue(sym["equal_across_arms"])
        self.assertTrue(sym["all_positive"])
        self.assertTrue(sym["per_fault_episode_both_faults_received"])
        # Computed symmetry flag MUST flip false whenever any arm/metric diverges.
        bad_slip = dict(slip_by_arm)
        bad_slip["arm1_vlm_cali_no_rec"] = 0
        self.assertFalse(
            compute_fault_injection_symmetry_16a(fault_eps_by_arm, overforce_by_arm, bad_slip)[
                "fault_injection_symmetric"
            ]
        )
        bad_overforce = dict(overforce_by_arm)
        bad_overforce["arm0_flat"] = 27
        self.assertFalse(
            compute_fault_injection_symmetry_16a(fault_eps_by_arm, bad_overforce, slip_by_arm)[
                "fault_injection_symmetric"
            ]
        )
        bad_faults = dict(fault_eps_by_arm)
        bad_faults["arm2_vlm_cali_cts_gated_fsm"] = 27
        self.assertFalse(
            compute_fault_injection_symmetry_16a(bad_faults, overforce_by_arm, slip_by_arm)[
                "fault_injection_symmetric"
            ]
        )
        zeros = {a: 0 for a in ARMS_16A}
        self.assertFalse(
            compute_fault_injection_symmetry_16a(zeros, zeros, zeros)["fault_injection_symmetric"]
        )

        self.assertEqual(normal_interrupts, 0)
        self.assertGreater(normal_policy_steps_total, 0)
        self.assertGreater(async_replans_total, 0)
        self.assertEqual(async_outside_reobserve_total, 0)
        self.assertEqual(sync_after_step0_total, 0)
        self.assertEqual(telemetry.s1_interruptions_during_normal, 0)
        self.assertTrue(
            derive_s2_s1_boundary_isolated_16a(
                s1_normal_policy_steps=normal_policy_steps_total,
                s1_interruptions_during_normal=normal_interrupts,
                s2_async_replans_submitted_outside_reobserve=async_outside_reobserve_total,
                s2_sync_vlm_calls_after_step0=sync_after_step0_total,
            )
        )
        self.assertFalse(
            derive_s2_s1_boundary_isolated_16a(
                s1_normal_policy_steps=normal_policy_steps_total,
                s1_interruptions_during_normal=1,
                s2_async_replans_submitted_outside_reobserve=0,
                s2_sync_vlm_calls_after_step0=0,
            )
        )
        self.assertFalse(
            derive_s2_s1_boundary_isolated_16a(
                s1_normal_policy_steps=normal_policy_steps_total,
                s1_interruptions_during_normal=0,
                s2_async_replans_submitted_outside_reobserve=1,
                s2_sync_vlm_calls_after_step0=0,
            )
        )
        self.assertFalse(
            derive_s2_s1_boundary_isolated_16a(
                s1_normal_policy_steps=normal_policy_steps_total,
                s1_interruptions_during_normal=0,
                s2_async_replans_submitted_outside_reobserve=0,
                s2_sync_vlm_calls_after_step0=1,
            )
        )
        self.assertFalse(
            derive_s2_s1_boundary_isolated_16a(
                s1_normal_policy_steps=0,
                s1_interruptions_during_normal=0,
                s2_async_replans_submitted_outside_reobserve=0,
                s2_sync_vlm_calls_after_step0=0,
            )
        )
        self.assertEqual(tot_rh, tot_off_rh + tot_r2_rh)
        self.assertEqual(tot_in_dc, 28)

        sub = summarize_faulted_and_clean_subsets_16a(
            all_outcomes, all_faults, arm2_rehome_counts=arm2_rh, arm2_direct_cowm_counts=arm2_dc
        )
        self.assertEqual(sub["faulted_subset_sr"]["arm2_vlm_cali_cts_gated_fsm"]["k"], 28)
        self.assertEqual(sub["faulted_episodes_recovered_success"], 28)
        self.assertEqual(sub["faulted_recovered_via_direct_cowm"], 28)
        # Full-precision exact p-value MUST be > 0.0 (7.45e-9 for 28:0, NEVER 0.0!)
        mcn_f = sub["faulted_subset_sr"]["mcnemar_a2_vs_a1"]
        self.assertGreater(mcn_f["p_value"], 0.0)
        self.assertEqual(mcn_f["p_value_str"], "7.45e-9")

        # Dedicated local-timer 2.0 s timeout test still passes cleanly
        to_rep = run_timeout_2s_injection_test(timeout_s=2.0, mock_sleep_s=2.2)
        self.assertEqual(to_rep["cmd_status"], "timeout")
        self.assertTrue(to_rep["within_expected_band"])

    def test_06_drive_65s_backoff_0600_secrets_ast_audit_and_dry_run(self) -> None:
        # 1) Unified >= 65 s Drive backoff + >= 2.0 s inter-file pacing assertions
        self.assertEqual(DRIVE_RUN_BASE_16A, "Embodied_AI_Cloud/runs/phase16_a")
        self.assertEqual(RATE_LIMIT_BACKOFF_SCHEDULE_16A, (65.0, 90.0, 120.0, 150.0))
        self.assertTrue(all(w >= 65.0 for w in RATE_LIMIT_BACKOFF_SCHEDULE_16A))
        self.assertGreaterEqual(INTER_FILE_PACE_S_16A, 2.0)

        # Mock HTTP 429 -> 403 -> 200 on PacedDriveUploader16A._req to verify actual >= 65 s sleeps!
        with tempfile.TemporaryDirectory() as td:
            conf = Path(td) / "rclone.conf"
            write_shm_secret_0600(
                conf, '[gdrive]\ntype = drive\nscope = drive\ntoken = {"access_token":"dummy_tok_16a"}\n'
            )

            class _Resp:
                def __init__(self, code: int) -> None:
                    self.status_code = code
                    self.text = f"status={code}"

            class _DummySess:
                def __init__(self, seq_it: Any) -> None:
                    self.headers: Dict[str, str] = {}
                    self._seq = seq_it

                def request(self, *a: Any, **kw: Any) -> Any:
                    return next(self._seq)

            cli = object.__new__(PacedDriveUploader16A)
            cli._conf_path = conf
            cli._remote_section = "gdrive"
            cli._refreshed_count = 0
            cli._current_token = "dummy_tok_16a"
            cli._sess = _DummySess(iter([_Resp(429), _Resp(403), _Resp(200)]))

            sleeps: List[float] = []
            with mock.patch("phase16a_colab_runner.time.sleep", side_effect=lambda s: sleeps.append(float(s))):
                resp = cli._req("GET", "https://www.googleapis.com/drive/v3/files", deadline=1e12)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(sleeps, [65.0, 90.0], f"Expected >=65s backoffs [65.0, 90.0], got {sleeps}")

            # Verify validate_drive_target blocks forbidden Drive roots before any HTTP call!
            dummy_file = Path(td) / "f.json"
            dummy_file.write_text("{}", encoding="utf-8")
            with self.assertRaises(Exception):
                cli.upload_file_verified(dummy_file, "Restricted_Tenant/illegal.json", deadline=1e12)

        # 2) Inline atomic 0o600 secret writes + zero-shred
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "tok_launch.json"
            write_secret_file_0600(p1, '{"access_token":"p16"}')
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o600)
            _zero_shred(p1)
            self.assertFalse(p1.exists())

            p2 = Path(td) / "tok_runner.json"
            write_shm_secret_0600(p2, '{"access_token":"p16r"}')
            self.assertEqual(stat.S_IMODE(p2.stat().st_mode), 0o600)
            _zero_shred(p2)
            self.assertFalse(p2.exists())

            p3 = Path(td) / "remote_refresh.json"
            b64 = base64.b64encode(b'{"access_token":"t16"}').decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(str(p3), b64)
            self.assertIn("os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600", snippet)
            self.assertIn("os.replace(", snippet)
            exec(compile(snippet, "<p16a_shm_test>", "exec"), {})
            self.assertEqual(stat.S_IMODE(p3.stat().st_mode), 0o600)
            self.assertEqual(json.loads(p3.read_text(encoding="utf-8"))["access_token"], "t16")

        # 3) AST audit across ALL phase16a_*.py files
        p16a_files = (
            "phase16a_peg_residual_rl.py",
            "phase16a_eval_pipeline.py",
            "phase16a_colab_runner.py",
            "phase16a_colab_launch.py",
            "phase16a_make_preview.py",
        )
        for fn in p16a_files:
            src = (THIS_DIR / fn).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for forbidden in ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com", "Restricted_Tenant"):
                self.assertNotIn(forbidden, src, f"Forbidden token {forbidden!r} in {fn}")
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

        self.assertLessEqual(MAX_CU_BUDGET_16A, 26.0)
        self.assertEqual(POST_STOP_SETTLE_S_16A, 5.0)
        self.assertEqual(DEFAULT_PEG_RL_STEPS_16A, 16000)
        self.assertLess(max(CTS_COMPILE_SEEDS_16A), 8000)
        self.assertGreaterEqual(min(BLIND_SEEDS_16A), 8000)

        # 4) --dry-run check (0.00 CU)
        out = subprocess.check_output(
            [
                sys.executable,
                str(THIS_DIR / "phase16a_colab_launch.py"),
                "--gpu", "L4",
                "--fallback-gpu", "T4",
                "--high-mem",
                "--cu-budget", "26.0",
                "--peg-rl-steps", "16000",
                "--dry-run",
            ],
            text=True,
        )
        dry = json.loads(out)
        self.assertTrue(dry["dry_run_ok"])
        self.assertTrue(dry["tarball_ok"])
        self.assertEqual(dry["peg_rl_steps"], 16000)
        self.assertEqual(dry["peg_train_demos"], 160)
        self.assertEqual(dry["cu_budget"], 26.0)
        self.assertGreaterEqual(len(dry["phase16a_files"]), 5)

    def test_07_preview_rendering_4panel_sci_notation_zero_overlap(self) -> None:
        self.assertGreaterEqual(PANEL_C_YLIM_SCALE_16A, 2.15)
        self.assertEqual(PANEL_C_INSET_BOUNDS_16A, (0.56, 0.65, 0.40, 0.29))

        arm2_k = "arm2_vlm_cali_cts_gated_fsm"
        p_22_0 = 2.0 * (0.5 ** 22)
        rep = {
            "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
            "fault_injection_symmetric": True,
            "injected_fault_counts_by_arm": {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, arm2_k: 28},
            "smoke_test": {"peak_vram_gib": 8.6},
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
            "cts_off_support_rehomes": 39,
            "cts_in_support_direct_cowm_recoveries": 10,
            "cts_in_support_retry2_fallback_rehomes": 3,
            "total_rehomes": 42,
            "lewm_online_cal_applied_steps": 1480,
            "pooled_7axis": {
                "arm0_flat": {"pct": 45.2, "ci95_low_pct": 35.0, "ci95_high_pct": 55.9},
                "arm1_vlm_cali_no_rec": {"pct": 44.0, "ci95_low_pct": 33.9, "ci95_high_pct": 54.7},
                arm2_k: {"pct": 72.6, "ci95_low_pct": 62.2, "ci95_high_pct": 81.0},
                "faulted_subset_sr": {
                    "arm0_flat": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 12.1},
                    "arm1_vlm_cali_no_rec": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 12.1},
                    arm2_k: {"pct": 53.6, "ci95_low_pct": 36.0, "ci95_high_pct": 70.2},
                    "mcnemar_a2_vs_a1": {"a_only": 22, "b_only": 0, "p_value": p_22_0, "p_value_str": "4.77e-7"},
                },
                "clean_subset_sr": {
                    "arm0_flat": {"pct": 67.9, "ci95_low_pct": 54.8, "ci95_high_pct": 78.6},
                    "arm1_vlm_cali_no_rec": {"pct": 66.1, "ci95_low_pct": 53.0, "ci95_high_pct": 77.1},
                    arm2_k: {"pct": 82.1, "ci95_low_pct": 70.2, "ci95_high_pct": 89.9},
                },
                "recovery_summary": {
                    "cts_off_support_rehomes": 39,
                    "cts_in_support_direct_cowm_recoveries": 10,
                    "cts_in_support_retry2_fallback_rehomes": 3,
                    "total_rehomes": 42,
                    "faulted_episodes_recovered_success": 15,
                    "faulted_recovered_via_rehome": 15,
                    "faulted_recovered_via_direct_cowm": 0,
                },
            },
            "libero_plus_7axis": {
                ax: {
                    "arm0_flat": {"pct": 41.7, "ci95_low_pct": 19.3, "ci95_high_pct": 68.0},
                    "arm1_vlm_cali_no_rec": {"pct": 41.7, "ci95_low_pct": 19.3, "ci95_high_pct": 68.0},
                    arm2_k: {"pct": 75.0, "ci95_low_pct": 46.8, "ci95_high_pct": 91.1},
                }
                for ax in OOD_AXES_7_13A
            },
            "peg_insertion_paired": {
                "status": "OK",
                "demo_successes": 160,
                "demo_attempts": 212,
                "residual_rl_training": {"rl_total_steps": 16000},
                "arms": {
                    "dexprism_cowm_vision": {"sr_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 13.8}, "mean_peak_force_n": 68.4},
                    "dexprism_cowm_ft_admittance": {"sr_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 13.8}, "mean_peak_force_n": 18.9},
                    "dexprism_ft_admittance_res_rl": {"sr_wilson95": {"pct": 33.3, "ci95_low_pct": 18.0, "ci95_high_pct": 53.3}, "mean_peak_force_n": 17.5},
                },
                "mcnemar_rl_vs_adm": {"a_only": 8, "b_only": 0, "p_value": 0.0078125, "p_value_str": "0.0078"},
                "wilcoxon_peak_force_rl_vs_vis": {"p_value": 7.62939453125e-5, "p_value_str": "7.63e-5"},
            },
        }
        vram_mock = {
            "gpu_peak_mib": 8840,
            "gpu_total_mib": 22564,
            "vram_series_mib": [4000 + (i % 40) * 115 for i in range(250)],
        }

        # P2-3 unit checks: labels honestly separate totals vs faulted attribution & demo successes/attempts.
        self.assertEqual(
            format_peg_demo_caption_16a({"demo_successes": 160, "demo_attempts": 212}),
            "160/212 Demo Successes",
        )
        self.assertEqual(format_peg_demo_caption_16a({"demo_successes": 160}), "160 Demo Successes")
        self.assertEqual(format_peg_demo_caption_16a({}), "Demos")
        cts_badge_txt = format_cts_recovery_badge_16a(rep)
        self.assertIn("All-Episode Totals", cts_badge_txt)
        self.assertIn("Direct CoWM=10", cts_badge_txt)
        self.assertIn(
            "Faulted-28 Recovery: 15/28 (via ReHome=15, via Direct CoWM=0)", cts_badge_txt
        )
        sym_badge_txt, sym_flag_txt = format_fault_symmetry_badge_16a(rep)
        self.assertTrue(sym_flag_txt)
        self.assertIn("100% Symmetric Faults", sym_badge_txt)
        rep_unsym = dict(rep)
        rep_unsym["fault_injection_symmetric"] = False
        unsym_txt, unsym_flag = format_fault_symmetry_badge_16a(rep_unsym)
        self.assertFalse(unsym_flag)
        self.assertEqual(unsym_txt, "Fault Symmetry: UNVERIFIED")

        with tempfile.TemporaryDirectory() as td:
            import matplotlib.pyplot as _plt

            orig_savefig = _plt.Figure.savefig
            captured_labels: List[Tuple[str, str]] = []
            captured_titles: List[str] = []
            captured_texts: List[List[str]] = []
            panel_c_ylim: List[Tuple[float, float]] = []

            def _spy_savefig(fig_self: Any, *a: Any, **kw: Any) -> Any:
                for ax in fig_self.axes[:4]:
                    captured_labels.append((ax.get_xlabel(), ax.get_ylabel()))
                    captured_titles.append(ax.get_title())
                    captured_texts.append([t.get_text() for t in ax.texts])
                panel_c_ylim.append(fig_self.axes[2].get_ylim())
                return orig_savefig(fig_self, *a, **kw)

            _plt.Figure.savefig = _spy_savefig  # type: ignore[method-assign]
            try:
                out_png = render_preview_16a(rep, Path(td) / "phase16a_3layer_preview.png", vram_data=vram_mock)
            finally:
                _plt.Figure.savefig = orig_savefig  # type: ignore[method-assign]

            self.assertEqual(len(captured_labels), 4)
            for idx, (xl, yl) in enumerate(captured_labels):
                self.assertTrue(len(xl.strip()) > 0, f"Panel {idx} missing xlabel!")
                self.assertTrue(len(yl.strip()) > 0, f"Panel {idx} missing ylabel!")
            self.assertIn("4.77e-7", captured_titles[1], "Panel B title must show exact sci-notation p=4.77e-7!")
            self.assertIn("7.63e-5", captured_titles[3], "Panel D title must show exact sci-notation Wilcoxon p!")
            self.assertGreaterEqual(panel_c_ylim[0][1], 8.90 * 2.14, "Panel C ylim must be >= 2.15 * max_lat!")
            panel_a_txt = "\n".join(captured_texts[0])
            panel_b_txt = "\n".join(captured_texts[1])
            self.assertIn("100% Symmetric Faults", panel_a_txt)
            self.assertIn("All-Episode Totals", panel_b_txt)
            self.assertIn("Direct CoWM=10", panel_b_txt)
            self.assertIn(
                "Faulted-28 Recovery: 15/28 (via ReHome=15, via Direct CoWM=0)", panel_b_txt
            )
            self.assertIn("160/212 Demo Successes", captured_labels[3][0])
            self.assertNotIn("160 Demos", captured_labels[3][0])
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 15_000)
            self.assertLess(out_png.stat().st_size, 1_000_000)

    def test_08_measured_s1_interruption_counter_and_boundary_derivation(self) -> None:
        # Pure boundary helper truth table.
        self.assertTrue(
            s1_normal_execution_violates_boundary_16a(
                fsm_is_normal=True,
                pending_async_replan_in_flight=True,
                sync_vlm_called_this_step=False,
                step_i=5,
            )
        )
        self.assertTrue(
            s1_normal_execution_violates_boundary_16a(
                fsm_is_normal=True,
                pending_async_replan_in_flight=False,
                sync_vlm_called_this_step=True,
                step_i=7,
            )
        )
        self.assertFalse(
            s1_normal_execution_violates_boundary_16a(
                fsm_is_normal=True,
                pending_async_replan_in_flight=False,
                sync_vlm_called_this_step=True,
                step_i=0,
            )
        )
        self.assertFalse(
            s1_normal_execution_violates_boundary_16a(
                fsm_is_normal=False,
                pending_async_replan_in_flight=True,
                sync_vlm_called_this_step=True,
                step_i=5,
            )
        )
        self.assertFalse(
            s2_async_replan_submission_violates_boundary_16a(
                state_before_tick=DesktopFSMState.RETRACT,
                state_after_tick=DesktopFSMState.RE_OBSERVE,
            )
        )
        self.assertTrue(
            s2_async_replan_submission_violates_boundary_16a(
                state_before_tick=DesktopFSMState.NORMAL,
                state_after_tick=DesktopFSMState.RE_OBSERVE,
            )
        )
        self.assertTrue(
            s2_async_replan_submission_violates_boundary_16a(
                state_before_tick=DesktopFSMState.RETRACT,
                state_after_tick=DesktopFSMState.RETRY,
            )
        )

        class _NeverDoneFuture16A:
            def done(self) -> bool:
                return False

            def result(self, timeout: Optional[float] = None) -> Any:
                raise concurrent.futures.TimeoutError()

        class _FakeInFlightVLM16A:
            def __init__(self) -> None:
                self.cfg = SimpleNamespace(normal_timeout_s=15.0)
                self.sync_calls = 0
                self.async_calls = 0

            def plan_subgoal_sync(self, rgb: Any, instr: str, timeout_s: float = 6.0) -> SubgoalCommand:
                self.sync_calls += 1
                return SubgoalCommand("stack", (0.5, 0.5), (0.5, 0.5), 35.0, 6.0, status="ok")

            def submit_subgoal_async(self, rgb: Any, instr: str, last_fault: str = "") -> Any:
                self.async_calls += 1
                return _NeverDoneFuture16A()

        class _FakeNormalReplanFSM16A:
            """Deliberately violates S2/S1 boundary: async replan triggered in NORMAL."""

            def __init__(self, cfg: Any) -> None:
                self.cfg = cfg
                self.state = DesktopFSMState.NORMAL
                self.retry_count = 0

            def tick(self, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    state=DesktopFSMState.NORMAL,
                    action_mode="policy",
                    fault_reason="",
                    trigger_vlm_replan=True,
                    interlock_allow=True,
                    retry_count=0,
                )

            def summary(self) -> Dict[str, Any]:
                return {
                    "final_state": self.state.value,
                    "faults_detected": 0,
                    "recoveries_attempted": 0,
                    "recoveries_succeeded": 0,
                }

        env = _MockCTSGatedTabletopEnv16A()
        telemetry = VLMTelemetryTracker()
        fake_vlm = _FakeInFlightVLM16A()
        with mock.patch("phase16a_eval_pipeline.DesktopRecoverableSafetyFSM", _FakeNormalReplanFSM16A):
            res = run_single_episode_16a(
                env=env,
                arm_name="arm1_vlm_cali_no_rec",
                axis="lighting_shift",
                seed=8002,
                spec=sample_axis_perturbation("lighting_shift", 8002),
                fault_spec=sample_symmetric_physical_fault(8002),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=lambda step_i, b, w, prop, pb, ph, fr, use, cal=None: (
                    np.concatenate([READY_QPOS_PANDA, np.array([-1.0], dtype=np.float32)])
                ),
                reset_s1_buffer_fn=lambda: None,
                extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                vlm=fake_vlm,  # type: ignore[arg-type]
                telemetry=telemetry,
                cts_memory=None,
                cts_gated_rehome=True,
                max_steps=2,
                ready_qpos_7=READY_QPOS_PANDA,
            )

        self.assertEqual(fake_vlm.sync_calls, 1)
        self.assertEqual(fake_vlm.async_calls, 1)
        self.assertEqual(res.s1_normal_policy_steps, 2)
        self.assertEqual(res.s1_interruptions_during_normal, 3)
        self.assertEqual(telemetry.s1_interruptions_during_normal, 3)
        self.assertEqual(res.s2_async_replans_submitted, 1)
        self.assertEqual(res.s2_async_replans_submitted_outside_reobserve, 1)
        self.assertEqual(res.s2_sync_vlm_calls, 1)
        self.assertEqual(res.s2_sync_vlm_calls_after_step0, 0)
        reasons = {reason for _, reason in res.s1_interruption_events}
        self.assertIn("pending_async_replan_in_flight", reasons)
        self.assertIn("async_replan_outside_reobserve", reasons)
        self.assertEqual(telemetry.async_calls, 1)
        self.assertEqual(telemetry.async_timeouts, 1)

        self.assertFalse(
            derive_s2_s1_boundary_isolated_16a(
                s1_normal_policy_steps=res.s1_normal_policy_steps,
                s1_interruptions_during_normal=res.s1_interruptions_during_normal,
                s2_async_replans_submitted_outside_reobserve=(
                    res.s2_async_replans_submitted_outside_reobserve
                ),
                s2_sync_vlm_calls_after_step0=res.s2_sync_vlm_calls_after_step0,
            )
        )


if __name__ == "__main__":
    unittest.main()
