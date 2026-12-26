#!/usr/bin/env python3
"""Mac CPU Unit Tests for Phase 13A (Route A VLM Client, 7-Axis Tier-1, Non-Privileged Guard, FSM, Peg)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13a_eval_pipeline import (  # noqa: E402
    BLIND_SEEDS_13A,
    PEG_TRAIN_SEEDS_13A,
    PEG_VAL_SEEDS_13A,
    compute_2d_uv_subgoal_action,
    exact_mcnemar_13a,
    wilson_ci_95_13a,
)
from phase13a_vlm_client import SubgoalCommand  # noqa: E402
from phase13a_make_preview import render_preview_13a  # noqa: E402
from phase13a_recoverable_fsm import (  # noqa: E402
    DesktopFSMState,
    DesktopRecoverableSafetyFSM,
    RecoverableFSMConfig,
)
from phase13a_tier1_env import (  # noqa: E402
    OOD_AXES_7_13A,
    NoisyWristFTSensor,
    apply_visual_occlusion_and_noise,
    assert_non_privileged_obs,
    sample_axis_perturbation,
)
from phase13a_vlm_client import (  # noqa: E402
    VLMClientConfig,
    VLMPlannerClient,
    strip_thinking_tags,
    validate_subgoal_json,
)


class TestPhase13A(unittest.TestCase):
    def test_01_vlm_schema_non_thinking_and_fault_timeout(self) -> None:
        cfg = VLMClientConfig()
        self.assertFalse(cfg.enable_thinking, "Qwen3 thinking MUST be disabled!")
        self.assertGreaterEqual(cfg.normal_timeout_s, 12.0, "Normal T4/L4 budget must be >=12s")
        self.assertLessEqual(cfg.max_new_tokens, 96)

        raw = '<think>long thought</think>{"skill_id":"clear_distractor","target_uv":[0.3,0.4],"goal_uv":[0.8,0.5],"max_force_n":20,"timeout_s":5,"rationale":"move block"}'
        self.assertTrue(strip_thinking_tags(raw).startswith("{"))
        cmd = validate_subgoal_json(raw)
        self.assertEqual(cmd.status, "ok")
        self.assertEqual(cmd.skill_id, "clear_distractor")
        self.assertEqual(cmd.target_uv, (0.3, 0.4))

        bad = validate_subgoal_json('{"skill_id":"teleport","target_uv":[0.5,0.5],"goal_uv":[0.5,0.5]}')
        self.assertEqual(bad.status, "parse_error")

        # Dedicated 2.0 s fault-injection timeout test (non-blocking)
        slow_cli = VLMPlannerClient(cfg, mock_generate_fn=lambda rgb, p: (time.sleep(2.4) or "{}"))
        try:
            t0 = time.perf_counter()
            t_cmd = slow_cli.plan_subgoal_sync(np.zeros((224, 224, 3), dtype=np.uint8), "stack cubes", timeout_s=0.35)
            dt = time.perf_counter() - t0
            self.assertEqual(t_cmd.status, "timeout")
            self.assertLess(dt, 1.5)
        finally:
            slow_cli.close()

    def test_02_seven_axes_non_privileged_and_static_ast(self) -> None:
        self.assertEqual(len(OOD_AXES_7_13A), 7)
        cam = sample_axis_perturbation("camera_extrinsic", 8001)
        self.assertLessEqual(max(abs(x) for x in cam.cam_pos_offset_m), 0.03)
        self.assertLessEqual(max(abs(x) for x in cam.cam_rot_offset_deg), 4.0)
        qp = sample_axis_perturbation("init_qpos_shift", 8002)
        self.assertLessEqual(abs(qp.qpos_offset_rad), 0.05)

        good_obs = {
            "base_rgb": np.zeros((16, 16, 3), dtype=np.uint8),
            "wrist_rgb": np.zeros((16, 16, 3), dtype=np.uint8),
            "proprio": np.zeros(16, dtype=np.float32),
            "wrench_7d_noisy": np.zeros(7, dtype=np.float32),
            "instruction": "stack red on green",
            "nominal_camera_meta": {"fovy_deg": 60.0},
        }
        assert_non_privileged_obs(good_obs)
        for bad_k in ("obj_pose_3d", "true_extrinsic_mat", "goal_pos", "perturbed_cam_matrix"):
            with self.assertRaises(AssertionError):
                assert_non_privileged_obs({**good_obs, bad_k: [1, 2, 3]})

        # Static anti-cheat & zero-paid-API audit
        for fn in ("phase13a_vlm_client.py", "phase13a_recoverable_fsm.py"):
            src = (THIS_DIR / fn).read_text(encoding="utf-8")
            ast.parse(src)
            for forbidden in ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com", "obj.pose.p", "true_extrinsic"):
                self.assertNotIn(forbidden, src, f"Forbidden token {forbidden!r} found in {fn}")

        occ = apply_visual_occlusion_and_noise(np.full((64, 64, 3), 200, dtype=np.uint8), occlusion_frac=0.18, noise_std=4.0, lighting_scale=0.7, seed=3)
        self.assertEqual(occ.shape, (64, 64, 3))

    def test_03_noisy_wrist_ft_sensor(self) -> None:
        ft = NoisyWristFTSensor(force_bias_std_n=0.3, force_noise_std_n=0.4, lpf_alpha=0.4, seed=9)
        y1 = ft.measure(np.array([0, 0, 0, 0, 0, 0], dtype=np.float32))
        y2 = ft.measure(np.array([20, 0, 0, 0, 0, 0], dtype=np.float32))
        # First-order LPF must damp sudden step change (< 20 N on first sample!)
        self.assertGreater(y2[0], y1[0] + 4.0)
        self.assertLess(y2[0], 14.0)

    def test_04_recoverable_fsm_transitions_and_and_interlock(self) -> None:
        # Arm 1: recovery disabled -> immediate SAFE_REFUSAL
        f1 = DesktopRecoverableSafetyFSM(RecoverableFSMConfig(enable_recovery=False))
        o1 = f1.tick(force_norm_n=45.0, delta_q_rad=0.01, slip_detected=False)
        self.assertEqual(o1.state, DesktopFSMState.SAFE_REFUSAL)
        self.assertEqual(o1.action_mode, "refuse")

        # Arm 2: fault -> retract (2 ticks) -> re-observe -> retry -> recover -> NORMAL
        f2 = DesktopRecoverableSafetyFSM(RecoverableFSMConfig(retract_steps=2, max_retries=2, enable_recovery=True))
        self.assertEqual(f2.tick(force_norm_n=45.0, delta_q_rad=0.01, slip_detected=False).state, DesktopFSMState.FAULT_DETECTED)
        self.assertEqual(f2.tick(force_norm_n=5.0, delta_q_rad=0.02, slip_detected=False).state, DesktopFSMState.RETRACT)
        self.assertEqual(f2.tick(force_norm_n=5.0, delta_q_rad=0.02, slip_detected=False).state, DesktopFSMState.RETRACT)
        self.assertEqual(f2.tick(force_norm_n=5.0, delta_q_rad=0.02, slip_detected=False).state, DesktopFSMState.RE_OBSERVE)
        o_ret = f2.tick(force_norm_n=5.0, delta_q_rad=0.02, slip_detected=False, phys_safe=True, vlm_ok=True)
        self.assertEqual(o_ret.state, DesktopFSMState.RETRY)
        f2.tick(force_norm_n=5.0, delta_q_rad=0.02, slip_detected=False)  # REJOIN -> NORMAL
        f2.tick(force_norm_n=5.0, delta_q_rad=0.02, slip_detected=False, subgoal_progress=True)
        sm = f2.summary()
        self.assertEqual(sm["recoveries_attempted"], 1)
        self.assertEqual(sm["recoveries_succeeded"], 1)

        # Veto inside RE_OBSERVE forces SAFE_REFUSAL
        f3 = DesktopRecoverableSafetyFSM(RecoverableFSMConfig(retract_steps=1, enable_recovery=True))
        self.assertEqual(f3.tick(force_norm_n=5.0, delta_q_rad=0.01, slip_detected=True).state, DesktopFSMState.FAULT_DETECTED)
        self.assertEqual(f3.tick(force_norm_n=5.0, delta_q_rad=0.01, slip_detected=False).state, DesktopFSMState.RETRACT)
        self.assertEqual(f3.tick(force_norm_n=5.0, delta_q_rad=0.01, slip_detected=False).state, DesktopFSMState.RE_OBSERVE)
        o_v = f3.tick(force_norm_n=5.0, delta_q_rad=0.01, slip_detected=False, phys_safe=False, vlm_ok=True)
        self.assertEqual(o_v.state, DesktopFSMState.SAFE_REFUSAL)

    def test_05_seed_disjointness_stats_preview_and_tarball(self) -> None:
        self.assertLess(max(PEG_TRAIN_SEEDS_13A), 8000)
        self.assertLess(max(PEG_VAL_SEEDS_13A), 8000)
        self.assertGreaterEqual(min(BLIND_SEEDS_13A), 8000)
        lo, hi = wilson_ci_95_13a(18, 24)
        self.assertTrue(0.50 < lo < 0.75 < hi < 0.92)
        mc = exact_mcnemar_13a([1] * 10 + [0] * 2, [0] * 10 + [0] * 2)
        self.assertLess(mc["p_value"], 0.01)

        rep = {
            "vlm_model_loaded": "mock_qwen3",
            "vlm_fallback_used": False,
            "frozen_p10a_base_sha256": "fdd49b3600000000",
            "smoke_test": {"peak_vram_gib": 7.8},
            "vlm_json_valid_wilson95": {"k": 84, "n": 84, "pct": 100.0, "ci95_low_pct": 95.6, "ci95_high_pct": 100.0},
            "vlm_latency_p50_s": 3.4,
            "vlm_latency_p95_s": 5.9,
            "inject_timeout_2s_test": {"cmd_status": "timeout", "fsm_state": "FAULT_DETECTED", "fsm_action_mode": "hold"},
            "libero_plus_7axis": {
                ax: {
                    "arm0_flat": {"pct": 50.0},
                    "arm1_vlm_cali_no_rec": {"pct": 66.7},
                    "arm2_vlm_cali_fsm": {"pct": 83.3},
                    "mean_peak_force_n": {"arm0_flat": 18.0, "arm2_vlm_cali_fsm": 10.5},
                }
                for ax in OOD_AXES_7_13A
            },
            "peg_insertion_paired": {
                "arms": {
                    "vision_only": {"sr_wilson95": {"pct": 25.0, "ci95_low_pct": 12.0, "ci95_high_pct": 44.9}},
                    "noisy_7d_ft": {"sr_wilson95": {"pct": 58.3, "ci95_low_pct": 38.8, "ci95_high_pct": 75.5}},
                },
                "mcnemar_ft_vs_vis": {"p_value": 0.0215},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            png = render_preview_13a(rep, Path(td) / "p13a.png")
            self.assertTrue(png.is_file())
            self.assertLess(png.stat().st_size, 1_000_000)

        out = subprocess.check_output([sys.executable, str(THIS_DIR / "phase13a_colab_launch.py"), "--dry-run-tarball"], text=True)
        self.assertTrue(json.loads(out)["tarball_ok"])

    def test_06_launcher_runner_dynamic_distractor_and_vlm_wiring(self) -> None:
        launch_src = (THIS_DIR / "phase13a_colab_launch.py").read_text(encoding="utf-8")
        for req in ("--rclone-conf", "_refresh_loop", 'tag="p13a_runner"', '"--force"', '"up"', '"stop"'):
            self.assertIn(req, launch_src)
        for bad in ("ensure_session", "stop_session", "runner_script="):
            self.assertNotIn(bad, launch_src)

        runner_src = (THIS_DIR / "phase13a_colab_runner.py").read_text(encoding="utf-8")
        for req in ("stop_and_save", "unassign_runtime", "RCLONE_REFRESH_CONF", "PARTIAL_FAILURE_UPLOAD"):
            self.assertIn(req, runner_src)

        ev_src = (THIS_DIR / "phase13a_eval_pipeline.py").read_text(encoding="utf-8")
        ev_code_only = "\n".join(ln for ln in ev_src.splitlines() if not ln.lstrip().startswith("#"))
        ev_doc = ast.get_docstring(ast.parse(ev_src)) or ""
        ev_code_only = ev_code_only.replace(ev_doc, "", 1)
        self.assertNotIn("build_kinematic", ev_code_only)
        ev_tree = ast.parse(ev_src)
        has_tanh_call = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "Tanh"
            for n in ast.walk(ev_tree)
        )
        self.assertFalse(has_tanh_call, "nn.Tanh() must NOT clip pd_joint_pos [-2.9, 2.9] rad targets!")
        for req in (
            "b.build(",
            "solvePegInsertionSide",
            "_ActionRecorderWrapper",
            'obs_mode="rgbd"',
            'control_mode="pd_joint_pos"',
            "sensor_configs=dict(width=224, height=224)",
            'use_fsm = (arm_name != "arm0_flat")',
            "fsm.cfg.max_force_n",
            '"dinov2_small", dinov2_dir=',
            "randomize_ms3_bg_materials(",
            "AbsoluteChunkEnsembleBuffer",
            "push_relative_chunk",
            "restore_ms3_bg_materials",
            "refresh_wrapper_obs_after_bg_change",
            "MAX_MACRO_STEPS_12A",
            "STACK_EVAL_INSTRUCTIONS",
            "--merge-from",
        ):
            self.assertIn(req, ev_src)

        # Verify VLM 2D UV steering directions
        q0 = np.zeros(7, dtype=np.float32)
        a_right = compute_2d_uv_subgoal_action(SubgoalCommand("clear_distractor", (0.3, 0.5), (0.8, 0.5), 20.0, 5.0), q0, step_idx=0)
        a_left = compute_2d_uv_subgoal_action(SubgoalCommand("clear_distractor", (0.8, 0.5), (0.3, 0.5), 20.0, 5.0), q0, step_idx=0)
        self.assertGreater(float(a_right[0]), 0.05)
        self.assertLess(float(a_left[0]), -0.05)
        a_ret = compute_2d_uv_subgoal_action(SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 20.0, 5.0), np.zeros(7, dtype=np.float32), step_idx=0)
        self.assertLess(float(a_ret[1]), -0.05)


if __name__ == "__main__":
    unittest.main()
