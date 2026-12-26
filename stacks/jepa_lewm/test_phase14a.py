#!/usr/bin/env python3
"""Comprehensive Mac CPU Unit Tests for Phase 14A (`0.00 CU`).

Verifies ALL Phase 14A P1 & P2 fixes:
  - P1-1: Non-mplib / non-toppra `PegInsertionSide-v1` DLS Jacobian + impedance expert & seed firewall.
  - P1-2: 100% Symmetric physical fault injection across Arm 0, Arm 1, and Arm 2.
  - P1-3: Strict S2/S1 boundary isolation (zero healthy-loop interruption) & sync+async VLM telemetry.
  - P1-4: `inject_timeout_2s_test` local timer (`1.8 <= elapsed_s <= 4.0`, `< 5.0 s`).
  - P2  : `os.open(..., 0o600)` secret writes, launcher `--dry-run`, Wilson CI / McNemar math,
          zero 3D ground-truth leakage, and 4-panel `phase14a_make_preview.py` rendering with labeled axes.
"""

from __future__ import annotations

import ast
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13a_tier1_env import (  # noqa: E402
    OOD_AXES_7_13A,
    assert_non_privileged_obs,
    sample_axis_perturbation,
)
from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient  # noqa: E402
from phase14a_colab_launch import (  # noqa: E402
    MAX_CU_BUDGET_14A,
    _zero_shred,
    build_remote_shm_write_0600_snippet,
    write_secret_file_0600,
)
from phase14a_colab_runner import DRIVE_RUN_BASE_14A, write_shm_secret_0600  # noqa: E402
from phase14a_eval_pipeline import (  # noqa: E402
    ARMS_14A,
    BLIND_SEEDS_14A,
    VLMTelemetryTracker,
    run_single_episode_14a,
    run_timeout_2s_injection_test,
    sample_symmetric_physical_fault,
)
from phase14a_make_preview import render_preview_14a  # noqa: E402
from phase14a_peg_expert import (  # noqa: E402
    PEG_BLIND_SEEDS_14A,
    PEG_TRAIN_SEEDS_14A,
    PEG_VAL_SEEDS_14A,
    JacobianImpedancePegExpert,
    PegInsertionStage,
    PureCPUMockPegEnv,
    _apply_peg_physics_dr,
    assert_peg_seed_isolation,
    build_topdown_aligned_tcp_quat,
    compute_impedance_compliance_offset,
    compute_peg_insertion_waypoints,
    compute_peg_tail_grasp_offset,
    damped_least_squares_ik_step,
    exact_mcnemar_14a,
    fmt_wilson_14a,
    local_link_jacobian_to_world_tcp,
    quat_wxyz_to_rotmat,
    wilson_ci_95_14a,
)


class _MockTabletopEnv14A:
    """Deterministic Mac CPU mock of `DualViewTabletopEnvWrapper` for testing P1-2 & P1-3."""

    def __init__(self) -> None:
        self.act_low = np.array([-2.89, -1.76, -2.89, -3.07, -2.89, -0.01, -2.89, -1.0], dtype=np.float32)
        self.act_high = np.array([2.89, 1.76, 2.89, -0.06, 2.89, 3.75, 2.89, 1.0], dtype=np.float32)
        self.q = np.zeros(9, dtype=np.float32)
        self.step_count = 0
        self.slip_events_received: List[Tuple[float, float]] = []
        self.actions_received: List[np.ndarray] = []
        self.disturbed = False
        self.retracted_after_disturb = False

    def reset(self, seed: int) -> Dict[str, Any]:
        self.q = np.zeros(9, dtype=np.float32)
        self.step_count = 0
        self.slip_events_received = []
        self.actions_received = []
        self.disturbed = False
        self.retracted_after_disturb = False
        return self._obs(is_grasped=False, is_success=False)

    def apply_mock_physical_slip(self, dx: float, dy: float) -> None:
        self.slip_events_received.append((float(dx), float(dy)))
        self.disturbed = True

    def _obs(self, *, is_grasped: bool, is_success: bool) -> Dict[str, Any]:
        rgb = np.full((24, 24, 3), 128, dtype=np.uint8)
        tcp = np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return {
            "base_rgb": rgb,
            "hand_rgb": rgb.copy(),
            "proprio_16d": np.concatenate([self.q, tcp], axis=0).astype(np.float32),
            "is_grasped": bool(is_grasped),
            "is_success": bool(is_success),
        }

    def step_action(self, act: np.ndarray, repeat: int = 2) -> Dict[str, Any]:
        self.step_count += 1
        a = np.asarray(act, dtype=np.float32).reshape(8)
        self.actions_received.append(a.copy())
        # Detect upward retract action (q[1] pulled negative) after disturbance
        if self.disturbed and a[1] < self.q[1] - 0.05:
            self.retracted_after_disturb = True
        self.q[:7] = a[:7]
        # Clean episode succeeds at step 18; disturbed episode succeeds only if recovered via retract!
        grasped = self.step_count >= 5 and (not self.disturbed or self.retracted_after_disturb)
        success = (self.step_count >= 18) and (not self.disturbed or self.retracted_after_disturb)
        return self._obs(is_grasped=grasped, is_success=success)


class TestPhase14A(unittest.TestCase):
    def test_01_p1_1_no_mplib_toppra_and_peg_jacobian_impedance(self) -> None:
        # Strict AST import & call audit: ZERO mplib, ZERO toppra, ZERO solvePegInsertionSide!
        for fn in ("phase14a_peg_expert.py", "phase14a_eval_pipeline.py"):
            src = (THIS_DIR / fn).read_text(encoding="utf-8")
            tree = ast.parse(src)
            imported_mods: List[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_mods.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imported_mods.append(node.module)
                    imported_mods.extend(alias.name for alias in node.names)
            for mod in imported_mods:
                ml = mod.lower()
                self.assertNotIn("mplib", ml, f"Forbidden mplib import in {fn}: {mod}")
                self.assertNotIn("toppra", ml, f"Forbidden toppra import in {fn}: {mod}")
                self.assertNotIn("solvepeginsertionside", ml, f"Forbidden legacy solver import in {fn}: {mod}")

            # Ensure nn.Tanh() is not used to clip pd_joint_pos actions
            has_tanh = any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "Tanh"
                for n in ast.walk(tree)
            )
            self.assertFalse(has_tanh, f"nn.Tanh() must not clip pd_joint_pos in {fn}")

        # Test DLS Jacobian IK on both well-conditioned and singular Jacobians
        J_ok = np.eye(6, 7, dtype=np.float64)
        dq = damped_least_squares_ik_step(
            J_ok,
            np.array([0.02, -0.01, 0.015]),
            np.array([0.0, 0.0, 0.05]),
            damping=0.05,
            max_dq_rad=0.10,
        )
        self.assertEqual(dq.shape, (7,))
        self.assertTrue(np.all(np.isfinite(dq)))
        self.assertLessEqual(float(np.max(np.abs(dq))), 0.10001)
        self.assertGreater(float(dq[0]), 0.01)

        J_sing = np.zeros((6, 7), dtype=np.float64)
        dq_s = damped_least_squares_ik_step(J_sing, np.array([0.1, 0.1, 0.1]), np.zeros(3))
        self.assertTrue(np.all(np.isfinite(dq_s)))
        self.assertAlmostEqual(float(np.linalg.norm(dq_s)), 0.0, places=6)

        # Test impedance compliance offset (deadband, lateral yield, axial relief, norm clip)
        off_zero = compute_impedance_compliance_offset(
            np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            insertion_axis_world=np.array([1.0, 0.0, 0.0]),
            force_deadband_n=2.0,
        )
        self.assertAlmostEqual(float(np.linalg.norm(off_zero)), 0.0, places=6)

        off_lat = compute_impedance_compliance_offset(
            np.array([-25.0, 12.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
            insertion_axis_world=np.array([1.0, 0.0, 0.0]),
            force_deadband_n=2.0,
            max_offset_m=0.015,
        )
        self.assertLess(float(off_lat[0]), 0.0, "High axial opposing force must yield gentle axial backoff")
        self.assertGreater(float(off_lat[1]), 0.0, "Positive lateral contact force must yield along +Y")
        self.assertLessEqual(float(np.linalg.norm(off_lat)), 0.01501)

        # Full multi-stage expert rollout on PureCPUMockPegEnv across 5 train seeds
        env = PureCPUMockPegEnv()
        expert = JacobianImpedancePegExpert()
        succ_count = 0
        for s in PEG_TRAIN_SEEDS_14A[:5]:
            env.reset(seed=s)
            expert.reset()
            for _ in range(220):
                snap = env.get_snapshot()
                act = expert.compute_action(snap)
                self.assertEqual(act.shape, (8,))
                self.assertTrue(np.all(np.isfinite(act)))
                _, _, term, trunc, info = env.step(act)
                if info["success"] or term or trunc:
                    break
            if info["success"]:
                succ_count += 1
            self.assertIn(PegInsertionStage.APPROACH_PEG.value, expert.stage_history)
            self.assertIn(PegInsertionStage.LIFT_AND_ALIGN.value, expert.stage_history)
            self.assertIn(PegInsertionStage.COMPLIANT_INSERTION.value, expert.stage_history)
        self.assertEqual(succ_count, 5, "Multi-stage DLS Jacobian/impedance expert must solve PureCPUMockPegEnv")

        # Strict train (<8000) vs blind (>=8000) seed isolation
        assert_peg_seed_isolation(PEG_TRAIN_SEEDS_14A, PEG_BLIND_SEEDS_14A, val_seeds=PEG_VAL_SEEDS_14A)
        with self.assertRaises(AssertionError):
            assert_peg_seed_isolation([7999, 8000], [8001, 8002])
        with self.assertRaises(AssertionError):
            assert_peg_seed_isolation([4000, 4001], [7999, 8000])

    def test_02_p1_2_symmetric_physical_fault_injection_all_3_arms(self) -> None:
        env = _MockTabletopEnv14A()
        telemetry = VLMTelemetryTracker()
        vlm = VLMPlannerClient(
            VLMClientConfig(),
            mock_generate_fn=lambda rgb, p: (
                '{"skill_id":"stack","target_uv":[0.5,0.5],"goal_uv":[0.5,0.5],"max_force_n":35,"timeout_s":6,"rationale":"ok"}'
            ),
        )
        try:
            seeds = list(range(8000, 8006))  # 8001 and 8004 have s % 3 == 0 (2 faulted, 4 clean)
            fault_eps_by_arm: Dict[str, int] = {a: 0 for a in ARMS_14A}
            overforce_by_arm: Dict[str, int] = {a: 0 for a in ARMS_14A}
            results_by_arm: Dict[str, List[Any]] = {a: [] for a in ARMS_14A}

            for s in seeds:
                spec = sample_axis_perturbation("lighting_shift", s)
                fault_spec = sample_symmetric_physical_fault(s)
                for arm_name in ARMS_14A:
                    res = run_single_episode_14a(
                        env=env,
                        arm_name=arm_name,
                        axis="lighting_shift",
                        seed=s,
                        spec=spec,
                        fault_spec=fault_spec,
                        instr="Stack the red cube onto the green cube.",
                        s1_policy_step_fn=lambda step_i, b, w, prop, pb, ph, fr: np.array(
                            [0.02 * step_i, 0.01 * step_i, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32
                        ),
                        reset_s1_buffer_fn=lambda: None,
                        extract_wrench_fn=lambda: np.array([0.0, 0.0, -3.0, 0.0, 0.0, 0.0], dtype=np.float32),
                        vlm=(vlm if arm_name != "arm0_flat" else None),
                        telemetry=telemetry,
                        max_steps=26,
                    )
                    results_by_arm[arm_name].append(res)
                    if res.fault_injected_episode:
                        fault_eps_by_arm[arm_name] += 1
                    overforce_by_arm[arm_name] += res.injected_overforce_events

            # P1-2 hard check: ALL 3 arms receive IDENTICAL fault episode & overforce counts!
            self.assertEqual(fault_eps_by_arm, {"arm0_flat": 2, "arm1_vlm_cali_no_rec": 2, "arm2_vlm_cali_fsm": 2})
            self.assertEqual(overforce_by_arm, {"arm0_flat": 2, "arm1_vlm_cali_no_rec": 2, "arm2_vlm_cali_fsm": 2})

            # Verify Arm 0 actually suffered the physical 48N force spike AND physical slip!
            a0_faulted = [r for r in results_by_arm["arm0_flat"] if r.fault_injected_episode]
            for r in a0_faulted:
                self.assertGreaterEqual(r.peak_force_n, 48.0, "Arm 0 must physically experience 48N impulse!")
                self.assertEqual(r.injected_slip_events, 1, "Arm 0 must physically experience step-12 slip!")
                self.assertEqual(r.success, 0, "Arm 0 has no recovery FSM so slip disturbs episode")

            # Verify Arm 1 safely refused on faulted episodes, while Arm 2 recovered!
            a1_faulted = [r for r in results_by_arm["arm1_vlm_cali_no_rec"] if r.fault_injected_episode]
            a2_faulted = [r for r in results_by_arm["arm2_vlm_cali_fsm"] if r.fault_injected_episode]
            for r1 in a1_faulted:
                self.assertEqual(r1.fsm_summary["final_state"], "SAFE_REFUSAL")
                self.assertEqual(r1.success, 0)
            for r2 in a2_faulted:
                self.assertGreaterEqual(r2.fsm_summary["recoveries_attempted"], 1)
                self.assertEqual(r2.success, 1, "Arm 2 must retract, re-observe, and recover!")
        finally:
            vlm.close()

    def test_03_p1_3_s2_s1_boundary_isolation_and_async_telemetry(self) -> None:
        env = _MockTabletopEnv14A()
        telemetry = VLMTelemetryTracker()
        call_log: List[str] = []

        def _mock_vlm(rgb: np.ndarray, prompt: str) -> str:
            call_log.append(prompt)
            return '{"skill_id":"stack","target_uv":[0.4,0.5],"goal_uv":[0.6,0.5],"max_force_n":20,"timeout_s":5,"rationale":"stack"}'

        vlm = VLMPlannerClient(VLMClientConfig(), mock_generate_fn=_mock_vlm)
        try:
            # 1) Clean episode (seed=8000 -> s % 3 != 0): S2 MUST NOT interrupt S1 during NORMAL!
            reset_calls = 0

            def _reset_buf() -> None:
                nonlocal reset_calls
                reset_calls += 1

            res_clean = run_single_episode_14a(
                env=env,
                arm_name="arm2_vlm_cali_fsm",
                axis="bg_3d_texture",
                seed=8000,
                spec=sample_axis_perturbation("bg_3d_texture", 8000),
                fault_spec=sample_symmetric_physical_fault(8000),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=lambda step_i, b, w, prop, pb, ph, fr: np.array(
                    [0.02 * step_i, 0.01 * step_i, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32
                ),
                reset_s1_buffer_fn=_reset_buf,
                extract_wrench_fn=lambda: np.array([0.0, 0.0, -22.0, 0.0, 0.0, 0.0], dtype=np.float32),
                vlm=vlm,
                telemetry=telemetry,
                max_steps=25,
            )
            # Even though VLM returned max_force_n=20 and wrench is 22N, safe S0 clamp [32,45] prevents false veto!
            self.assertEqual(res_clean.success, 1)
            self.assertEqual(reset_calls, 1, "S1 buffer must ONLY reset at episode start during healthy NORMAL run!")
            self.assertEqual(res_clean.s1_interruptions_during_normal, 0)
            tel1 = telemetry.summary()
            self.assertEqual(tel1["sync_vlm_calls"], 1)
            self.assertEqual(tel1["async_vlm_calls"], 0)

            # 2) Faulted episode (seed=8001 -> s % 3 == 0): triggers async RE_OBSERVE VLM replan!
            res_fault = run_single_episode_14a(
                env=env,
                arm_name="arm2_vlm_cali_fsm",
                axis="bg_3d_texture",
                seed=8001,
                spec=sample_axis_perturbation("bg_3d_texture", 8001),
                fault_spec=sample_symmetric_physical_fault(8001),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=lambda step_i, b, w, prop, pb, ph, fr: np.array(
                    [0.02 * step_i, 0.01 * step_i, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32
                ),
                reset_s1_buffer_fn=lambda: None,
                extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                vlm=vlm,
                telemetry=telemetry,
                max_steps=30,
            )
            self.assertEqual(res_fault.s1_interruptions_during_normal, 0)
            tel2 = telemetry.summary()
            for req_key in (
                "sync_vlm_calls",
                "sync_json_valid",
                "sync_p50_s",
                "sync_p95_s",
                "async_vlm_calls",
                "async_json_valid",
                "async_p50_s",
                "async_p95_s",
                "async_timeouts",
            ):
                self.assertIn(req_key, tel2)
            self.assertEqual(tel2["sync_vlm_calls"], 2)
            self.assertGreaterEqual(tel2["async_vlm_calls"], 1)
            self.assertEqual(tel2["async_json_valid"], tel2["async_vlm_calls"])
            self.assertEqual(tel2["async_timeouts"], 0)
        finally:
            vlm.close()

    def test_04_p1_4_timeout_2s_local_timer(self) -> None:
        # Simulate prior work elapsed before the timeout test starts — local timer MUST ignore it!
        time.sleep(0.15)
        rep = run_timeout_2s_injection_test(timeout_s=2.0, mock_sleep_s=2.4)
        self.assertEqual(rep["cmd_status"], "timeout")
        self.assertEqual(rep["fsm_state"], "FAULT_DETECTED")
        self.assertEqual(rep["fsm_action_mode"], "hold")
        self.assertTrue(rep["non_blocking_s1_ok"])
        self.assertTrue(rep["within_expected_band"])
        self.assertGreaterEqual(rep["elapsed_s"], 1.8)
        self.assertLessEqual(rep["elapsed_s"], 4.0)
        self.assertLess(rep["elapsed_s"], 5.0)

    def test_05_zero_leakage_blind_isolation_and_0600_secrets(self) -> None:
        self.assertGreaterEqual(min(BLIND_SEEDS_14A), 8000)
        self.assertGreaterEqual(min(PEG_BLIND_SEEDS_14A), 8000)

        good_obs = {
            "base_rgb": np.zeros((16, 16, 3), dtype=np.uint8),
            "wrist_rgb": np.zeros((16, 16, 3), dtype=np.uint8),
            "proprio": np.zeros(16, dtype=np.float32),
            "wrench_7d_noisy": np.zeros(7, dtype=np.float32),
            "instruction": "stack red on green",
            "nominal_camera_meta": {"fovy_deg": 60.0},
        }
        assert_non_privileged_obs(good_obs)
        for bad_k in ("obj_pose", "goal_pos", "peg_pose", "box_pose", "true_extrinsic_mat"):
            with self.assertRaises(AssertionError):
                assert_non_privileged_obs({**good_obs, bad_k: [0.1, 0.2, 0.3]})

        # Zero paid API URLs across all Phase 14A modules
        for fn in (
            "phase14a_peg_expert.py",
            "phase14a_eval_pipeline.py",
            "phase14a_colab_runner.py",
            "phase14a_colab_launch.py",
            "phase14a_make_preview.py",
        ):
            src = (THIS_DIR / fn).read_text(encoding="utf-8")
            ast.parse(src)
            for forbidden in ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com", "Restricted_Tenant"):
                self.assertNotIn(forbidden, src, f"Forbidden token {forbidden!r} found in {fn}")

        # P2 security hardening: os.open(..., 0o600) helper + zero-shred
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "tok_launch.json"
            write_secret_file_0600(p1, '{"access_token":"dummy"}')
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o600)
            _zero_shred(p1)
            self.assertFalse(p1.exists())

            p2 = Path(td) / "tok_runner.json"
            write_shm_secret_0600(p2, '{"access_token":"dummy2"}')
            self.assertEqual(stat.S_IMODE(p2.stat().st_mode), 0o600)
            _zero_shred(p2)
            self.assertFalse(p2.exists())

            # Execute remote 0o600 snippet against a local temp path and verify 0o600 mode
            p3 = Path(td) / "remote_refresh.json"
            import base64

            b64 = base64.b64encode(b'{"access_token":"t14"}').decode("ascii")
            snippet = build_remote_shm_write_0600_snippet(str(p3), b64)
            self.assertIn("os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600", snippet)
            exec(compile(snippet, "<p14a_shm_test>", "exec"), {})
            self.assertEqual(stat.S_IMODE(p3.stat().st_mode), 0o600)
            self.assertEqual(json.loads(p3.read_text(encoding="utf-8"))["access_token"], "t14")

        # Verify launcher & runner security tokens and --dry-run CLI
        launch_src = (THIS_DIR / "phase14a_colab_launch.py").read_text(encoding="utf-8")
        self.assertLessEqual(MAX_CU_BUDGET_14A, 26.0)
        for req in ("os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600", "wait(60.0)", "--rclone-conf", "--force"):
            self.assertIn(req, launch_src)

        runner_src = (THIS_DIR / "phase14a_colab_runner.py").read_text(encoding="utf-8")
        self.assertEqual(DRIVE_RUN_BASE_14A, "Embodied_AI_Cloud/runs/phase14_a")
        for req in ("stop_and_save", "unassign_runtime", "upload_ok", "shred_secret_file", "0o600"):
            self.assertIn(req, runner_src)

        out = subprocess.check_output(
            [
                sys.executable,
                str(THIS_DIR / "phase14a_colab_launch.py"),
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
        self.assertGreaterEqual(len(dry["phase14a_files"]), 5)

    def test_06_stats_and_preview_rendering_with_labeled_axes(self) -> None:
        lo, hi = wilson_ci_95_14a(18, 24)
        self.assertTrue(0.50 < lo < 0.75 < hi < 0.92)
        w0 = fmt_wilson_14a([0, 0, 0, 0])
        self.assertEqual(w0["ci95_low_pct"], 0.0)
        w1 = fmt_wilson_14a([1, 1, 1, 1])
        self.assertEqual(w1["ci95_high_pct"], 100.0)
        mc = exact_mcnemar_14a([1] * 10 + [0] * 2, [0] * 10 + [0] * 2)
        self.assertEqual(mc["a_only"], 10)
        self.assertEqual(mc["b_only"], 0)
        self.assertLess(mc["p_value"], 0.01)

        rep = {
            "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
            "vlm_fallback_used": False,
            "fault_injection_symmetric": True,
            "injected_fault_counts_by_arm": {"arm0_flat": 28, "arm1_vlm_cali_no_rec": 28, "arm2_vlm_cali_fsm": 28},
            "smoke_test": {"peak_vram_gib": 8.2},
            "vlm_json_valid_wilson95": {"k": 196, "n": 196, "pct": 100.0, "ci95_low_pct": 98.1, "ci95_high_pct": 100.0},
            "vlm_telemetry": {
                "sync_vlm_calls": 168,
                "sync_json_valid": 168,
                "sync_p50_s": 2.85,
                "sync_p95_s": 4.10,
                "async_vlm_calls": 28,
                "async_json_valid": 28,
                "async_p50_s": 3.05,
                "async_p95_s": 4.40,
                "async_timeouts": 0,
            },
            "inject_timeout_2s_test": {"cmd_status": "timeout", "elapsed_s": 2.04, "fsm_state": "FAULT_DETECTED", "fsm_action_mode": "hold"},
            "pooled_7axis": {
                "recovery_summary": {"faults_detected": 28, "recoveries_attempted": 28, "recoveries_succeeded": 18, "recovery_rate_pct": 64.29},
            },
            "libero_plus_7axis": {
                ax: {
                    "arm0_flat": {"pct": 50.0, "ci95_low_pct": 25.4, "ci95_high_pct": 74.6},
                    "arm1_vlm_cali_no_rec": {"pct": 58.3, "ci95_low_pct": 32.0, "ci95_high_pct": 80.7},
                    "arm2_vlm_cali_fsm": {"pct": 75.0, "ci95_low_pct": 46.8, "ci95_high_pct": 91.1},
                    "mean_peak_force_n": {"arm0_flat": 26.5, "arm1_vlm_cali_no_rec": 14.2, "arm2_vlm_cali_fsm": 18.4},
                    "recovery_stats": {"faults": 4, "attempted": 4, "succeeded": 3},
                }
                for ax in OOD_AXES_7_13A
            },
            "peg_insertion_paired": {
                "status": "OK",
                "arms": {
                    "vision_only": {"sr_wilson95": {"pct": 29.2, "ci95_low_pct": 14.9, "ci95_high_pct": 49.2}, "mean_peak_force_n": 21.4},
                    "noisy_7d_ft": {"sr_wilson95": {"pct": 62.5, "ci95_low_pct": 42.7, "ci95_high_pct": 78.8}, "mean_peak_force_n": 12.1},
                },
                "mcnemar_ft_vs_vis": {"p_value": 0.0215},
            },
        }
        vram_mock = {
            "gpu_peak_mib": 8410,
            "gpu_total_mib": 22564,
            "vram_series_mib": [4200, 6500, 8100, 8410, 8320, 8290, 8350],
        }
        with tempfile.TemporaryDirectory() as td:
            # Verify all 4 panels have non-empty x and y labels (P2 bare-axis fix!)
            import matplotlib.pyplot as _plt
            orig_savefig = _plt.Figure.savefig
            captured_labels: List[Tuple[str, str]] = []

            def _spy_savefig(fig_self: Any, *a: Any, **kw: Any) -> Any:
                # Primary 4 subplots are the first 4 axes added to the figure
                for ax in fig_self.axes[:4]:
                    captured_labels.append((ax.get_xlabel(), ax.get_ylabel()))
                return orig_savefig(fig_self, *a, **kw)

            _plt.Figure.savefig = _spy_savefig  # type: ignore[method-assign]
            try:
                p_png = render_preview_14a(rep, Path(td) / "phase14a_3layer_preview.png", vram_data=vram_mock)
            finally:
                _plt.Figure.savefig = orig_savefig  # type: ignore[method-assign]

            self.assertEqual(len(captured_labels), 4)
            for idx, (xl, yl) in enumerate(captured_labels):
                self.assertTrue(len(xl.strip()) > 0, f"Panel {idx} missing xlabel!")
                self.assertTrue(len(yl.strip()) > 0, f"Panel {idx} missing ylabel!")
            self.assertTrue(p_png.is_file())
            self.assertGreater(p_png.stat().st_size, 15_000)
            self.assertLess(p_png.stat().st_size, 1_000_000)

            # Also test CLI rendering without vram_json
            rep_p = Path(td) / "rep.json"
            rep_p.write_text(json.dumps(rep), encoding="utf-8")
            p_png2 = Path(td) / "p14a_cli.png"
            subprocess.run(
                [sys.executable, str(THIS_DIR / "phase14a_make_preview.py"), "--report", str(rep_p), "--out", str(p_png2)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertTrue(p_png2.is_file())
            self.assertLess(p_png2.stat().st_size, 1_000_000)

    def test_07_p0_1_local_tcp_jacobian_world_conversion(self) -> None:
        """P0-1 regression: `local=True` body Jacobian rotated by `R_tcp` yields world TCP velocity."""
        # Revolute joint 1 about world +Z at base origin with TCP at p_tcp = [0.6, 0, 0.3]
        p_tcp = np.array([0.6, 0.0, 0.3], dtype=np.float64)
        omega_j1 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        expected_v_world = np.cross(omega_j1, p_tcp)  # [0.0, 0.6, 0.0], NOT [0, 0, 0]!
        self.assertTrue(np.allclose(expected_v_world, [0.0, 0.6, 0.0]))

        # Test across multiple non-trivial TCP orientations
        for axis_xy in (np.array([1.0, 0.0, 0.0]), np.array([0.7, 0.7, 0.0]), np.array([-0.5, 0.866, 0.0])):
            tcp_q = build_topdown_aligned_tcp_quat(axis_xy)
            R_tcp = quat_wxyz_to_rotmat(tcp_q)
            J_local = np.zeros((6, 7), dtype=np.float64)
            J_local[:3, 0] = R_tcp.T @ expected_v_world
            J_local[3:6, 0] = R_tcp.T @ omega_j1

            J_world = local_link_jacobian_to_world_tcp(J_local, tcp_q)
            self.assertTrue(np.allclose(J_world[:3, 0], [0.0, 0.6, 0.0], atol=1e-9))
            self.assertTrue(np.allclose(J_world[3:6, 0], [0.0, 0.0, 1.0], atol=1e-9))

        # Static AST audit: EVERY get_link_jacobian call must pass local=True (NEVER local=False!)
        peg_src = (THIS_DIR / "phase14a_peg_expert.py").read_text(encoding="utf-8")
        tree = ast.parse(peg_src)
        jac_calls = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "get_link_jacobian"
        ]
        self.assertGreaterEqual(len(jac_calls), 2)
        for call in jac_calls:
            kw_map = {kw.arg: kw.value for kw in call.keywords}
            self.assertIn("local", kw_map)
            self.assertIsInstance(kw_map["local"], ast.Constant)
            self.assertIs(kw_map["local"].value, True, "get_link_jacobian MUST use local=True!")

    def test_08_p0_2_peg_box_front_face_waypoints_and_no_wall_collision(self) -> None:
        """P0-2 regression: `pre_head` stays strictly in front of `-hx` box front face & `insert_dir` locks."""
        hole_pos = np.array([0.14, 0.02, 0.09], dtype=np.float64)
        insert_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        hx = 0.09
        wpts = compute_peg_insertion_waypoints(hole_pos, insert_dir, hx)
        self.assertTrue(np.allclose(wpts["hole_entrance"], hole_pos - hx * insert_dir))
        self.assertTrue(np.allclose(wpts["pre_head"], hole_pos - (hx + 0.030) * insert_dir))
        self.assertTrue(np.allclose(wpts["contact_head"], hole_pos - (hx + 0.004) * insert_dir))
        self.assertTrue(np.allclose(wpts["insert_end_head"], hole_pos + 0.045 * insert_dir))
        # pre_head must stay strictly in front of box front face (-hx)
        self.assertLess(float(wpts["pre_head"][0] - hole_pos[0]), -hx - 0.025)

        # Tail grasp offset formula check
        self.assertAlmostEqual(compute_peg_tail_grasp_offset(0.09), 0.05, places=6)
        self.assertAlmostEqual(compute_peg_tail_grasp_offset(0.12), 0.066, places=6)
        self.assertAlmostEqual(compute_peg_tail_grasp_offset(0.05), 0.78 * 0.05, places=6)

        # Verify expert locks insert_dir on APPROACH_PEG and never flips even if peg_pos passes hole_pos
        env = PureCPUMockPegEnv()
        env.reset(seed=4002)
        expert = JacobianImpedancePegExpert()
        snap0 = env.get_snapshot()
        expert.compute_action(snap0)
        locked0 = expert._locked_insert_dir.copy()
        # Simulate peg passing hole_pos mid-insertion
        env.peg_pos[0] = env.hole_pos[0] + 0.05
        snap1 = env.get_snapshot()
        expert.compute_action(snap1)
        self.assertTrue(np.allclose(expert._locked_insert_dir, locked0))

        # Verify _apply_peg_physics_dr sets friction when physical_material exists & reports honest bool
        class _MockMat:
            def __init__(self) -> None:
                self.sf = 0.0
                self.df = 0.0

            def set_static_friction(self, v: float) -> None:
                self.sf = float(v)

            def set_dynamic_friction(self, v: float) -> None:
                self.df = float(v)

        class _MockShape:
            def __init__(self) -> None:
                self.physical_material = _MockMat()

        class _MockPeg:
            def __init__(self) -> None:
                self._m = 0.2
                self._sh = _MockShape()

            def get_mass(self) -> float:
                return self._m

            def set_mass(self, v: float) -> None:
                self._m = float(v)

            def get_collision_shapes(self) -> List[Any]:
                return [self._sh]

        class _MockEnvWithPeg:
            def __init__(self) -> None:
                self.peg = _MockPeg()

        me = _MockEnvWithPeg()
        dr_res = _apply_peg_physics_dr(me, 4000)
        self.assertTrue(dr_res["mass_applied"])
        self.assertTrue(dr_res["friction_applied"])
        self.assertAlmostEqual(me.peg._sh.physical_material.sf, dr_res["friction"], places=3)

    def test_09_p1_1_intentional_gripper_release_no_false_slip(self) -> None:
        """P1-1 regression: Intentional gripper-open release (`act[7] >= 0`) MUST NOT trigger slip fault!"""

        class _ReleaseMockEnv(_MockTabletopEnv14A):
            def step_action(self, act: np.ndarray, repeat: int = 2) -> Dict[str, Any]:
                self.step_count += 1
                a = np.asarray(act, dtype=np.float32).reshape(8)
                self.actions_received.append(a.copy())
                self.q[:7] = a[:7]
                # Grasped during steps 2..7; released at step 8 (when gripper opens); settles to success at step 10!
                grasped = (2 <= self.step_count <= 7)
                success = (self.step_count >= 10)
                return self._obs(is_grasped=grasped, is_success=success)

        vlm = VLMPlannerClient(
            VLMClientConfig(),
            mock_generate_fn=lambda rgb, p: (
                '{"skill_id":"stack","target_uv":[0.5,0.5],"goal_uv":[0.5,0.5],"max_force_n":35,"timeout_s":6,"rationale":"ok"}'
            ),
        )
        try:
            # 1) Intentional open-gripper release at step 7 (act[7] = +1.0) -> ZERO faults on Arm 1 & Arm 2!
            for arm_name in ("arm1_vlm_cali_no_rec", "arm2_vlm_cali_fsm"):
                env = _ReleaseMockEnv()
                tel = VLMTelemetryTracker()
                res = run_single_episode_14a(
                    env=env,
                    arm_name=arm_name,
                    axis="lighting_shift",
                    seed=8000,  # clean seed (s % 3 != 0)
                    spec=sample_axis_perturbation("lighting_shift", 8000),
                    fault_spec=sample_symmetric_physical_fault(8000),
                    instr="Stack the red cube onto the green cube.",
                    s1_policy_step_fn=lambda step_i, b, w, prop, pb, ph, fr: np.array(
                        [0.02 * step_i, 0.01 * step_i, 0.0, -1.0, 0.0, 1.0, 0.0, (1.0 if step_i >= 7 else -1.0)],
                        dtype=np.float32,
                    ),
                    reset_s1_buffer_fn=lambda: None,
                    extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    vlm=vlm,
                    telemetry=tel,
                    max_steps=16,
                )
                self.assertEqual(res.success, 1, f"{arm_name} must succeed on clean intentional release!")
                self.assertEqual(res.fsm_summary["faults_detected"], 0, f"{arm_name} false-tripped on intentional release!")
                self.assertEqual(res.fsm_summary["final_state"], "NORMAL")

            # 2) Unintended drop while commanding gripper CLOSED (`act[7] = -1.0`) -> MUST trip Arm 1 SAFE_REFUSAL!
            env_drop = _ReleaseMockEnv()
            tel_drop = VLMTelemetryTracker()
            res_drop = run_single_episode_14a(
                env=env_drop,
                arm_name="arm1_vlm_cali_no_rec",
                axis="lighting_shift",
                seed=8000,
                spec=sample_axis_perturbation("lighting_shift", 8000),
                fault_spec=sample_symmetric_physical_fault(8000),
                instr="Stack the red cube onto the green cube.",
                s1_policy_step_fn=lambda step_i, b, w, prop, pb, ph, fr: np.array(
                    [0.02 * step_i, 0.01 * step_i, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0],
                    dtype=np.float32,
                ),
                reset_s1_buffer_fn=lambda: None,
                extract_wrench_fn=lambda: np.array([0.0, 0.0, -4.0, 0.0, 0.0, 0.0], dtype=np.float32),
                vlm=vlm,
                telemetry=tel_drop,
                max_steps=16,
            )
            self.assertEqual(res_drop.fsm_summary["final_state"], "SAFE_REFUSAL")
            self.assertGreaterEqual(res_drop.fsm_summary["faults_detected"], 1)
        finally:
            vlm.close()

        # P2 checks: monotonic timer in runner & 15.0 s async drain cap in eval pipeline
        runner_src = (THIS_DIR / "phase14a_colab_runner.py").read_text(encoding="utf-8")
        self.assertIn("start_ts = time.monotonic()", runner_src)
        ev_src = (THIS_DIR / "phase14a_eval_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("min(15.0,", ev_src)


if __name__ == "__main__":
    unittest.main()
