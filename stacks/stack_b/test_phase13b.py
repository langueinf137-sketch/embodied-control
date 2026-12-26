#!/usr/bin/env python3
"""Mac CPU Unit Tests for Phase 13B (Biomech HIC-15, Stereo AND Interlock, RL Stand-Up, Safety FSM SHA)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13b_biomech_metrics import (  # noqa: E402
    analytical_half_sine_hic15,
    compute_head_specific_force_local,
    compute_hic15,
    extract_hip_knee_peak_torques,
    make_half_sine_accel_pulse_g,
    verify_safety_fsm_unchanged_13b,
    wilson_ci_95,
)
from phase13b_interlock import (  # noqa: E402
    DualGateClearanceInterlockV13,
    StereoPhysSafeConfig,
    VLMClearanceResult,
    evaluate_phys_safe,
    parse_vlm_clearance_json,
)
from phase13b_make_preview import render_preview_13b  # noqa: E402
from phase13b_standup_rl import (  # noqa: E402
    build_default_g1_standup_gains,
    build_nonprivileged_standup_obs,
    compute_gae_advantages,
    compute_pd_position_target_torques,
    compute_standup_step_reward,
    count_foot_floor_contacts,
    sample_physics_dr,
    should_abort_standup_ppo,
)


def _textured_stereo(disp_px: int, h: int = 224, w: int = 224, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    canvas = rng.integers(30, 230, size=(h, w + disp_px + 20, 3), dtype=np.uint8)
    # 4x4 block texture so downsampled SAD matches unambiguously
    small = rng.integers(30, 230, size=(h // 4, (w + disp_px + 20) // 4, 3), dtype=np.uint8)
    canvas = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)
    left = canvas[:, disp_px : disp_px + w, :].copy()
    right = canvas[:, 0:w, :].copy()
    return left, right


class TestPhase13B(unittest.TestCase):
    def test_01_safety_fsm_immutable_sha(self) -> None:
        sha = verify_safety_fsm_unchanged_13b()
        self.assertEqual(sha, "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1")

    def test_02_wilson_ci_95(self) -> None:
        lo0, hi0 = wilson_ci_95(0, 12)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.20)
        self.assertLess(hi0, 0.30)
        lo12, hi12 = wilson_ci_95(12, 12)
        self.assertGreater(lo12, 0.72)
        self.assertEqual(hi12, 1.0)
        lo6, hi6 = wilson_ci_95(6, 12)
        self.assertAlmostEqual(0.5 * (lo6 + hi6), 0.5, places=3)

    def test_03_hic15_analytical_half_sine_and_rate_guard(self) -> None:
        dt = 0.0005  # 2 kHz physics substep
        pulse_g = make_half_sine_accel_pulse_g(peak_g=80.0, pulse_duration_s=0.012, dt_s=dt)
        got = compute_hic15(pulse_g, dt_s=dt, input_in_g=True, require_high_rate=True)["hic15"]
        exp = analytical_half_sine_hic15(peak_g=80.0, pulse_duration_s=0.012)
        rel_err = abs(got - exp) / exp
        self.assertLess(rel_err, 0.01, f"HIC-15 error {rel_err:.4%} >= 1% (got={got}, exp={exp})")
        # Guardrail #4: reject coarse 50 Hz sampling
        with self.assertRaises(ValueError):
            compute_hic15(pulse_g, dt_s=0.02, input_in_g=True, require_high_rate=True)

    def test_04_stereo_phsy_safe_specificity_and_2x2_truth_table(self) -> None:
        cfg = StereoPhysSafeConfig(min_valid_ratio=0.18, clearance_m=1.25)
        # (a) Blackout refused
        blk = np.zeros((224, 224, 3), dtype=np.uint8)
        r_blk = evaluate_phys_safe(blk, blk, cfg=cfg)
        self.assertFalse(r_blk.phys_safe)
        self.assertTrue(r_blk.blackout_triggered)
        # (b) Textureless solid matte wall with gentle shading -> FAIL-CLOSED!
        gx = np.linspace(-8.0, 8.0, 224, dtype=np.float32)[None, :]
        gy = np.linspace(-5.0, 5.0, 224, dtype=np.float32)[:, None]
        wall = np.repeat(np.clip(132.0 + gx + gy, 0.0, 255.0).astype(np.uint8)[..., None], 3, axis=2)
        r_wall = evaluate_phys_safe(wall, wall, cfg=cfg)
        self.assertFalse(r_wall.phys_safe)
        self.assertTrue(r_wall.low_texture_fail_closed, f"Expected low_texture_fail_closed, got {r_wall}")
        # (c) Textured close obstacle (high disparity -> short depth) -> refused
        tl_close, tr_close = _textured_stereo(disp_px=20, seed=11)
        r_close = evaluate_phys_safe(tl_close, tr_close, cfg=cfg)
        self.assertFalse(r_close.phys_safe)
        self.assertTrue(r_close.close_obstacle_triggered)
        # (d) Textured clear far scene (disparity 0 -> >12m) -> accepted!
        tl_far, tr_far = _textured_stereo(disp_px=0, seed=22)
        r_far = evaluate_phys_safe(tl_far, tr_far, cfg=cfg)
        self.assertTrue(r_far.phys_safe, f"Expected clear far scene accepted, got {r_far}")

        # Full 2x2 PhysSafe x VLM_OK AND truth table
        interlock = DualGateClearanceInterlockV13(phys_cfg=cfg)
        v_ok = VLMClearanceResult(True, "ok", "none", 0.92, 0.1)
        v_no = VLMClearanceResult(False, "unsafe", "wall", 0.95, 0.1)
        self.assertTrue(interlock.evaluate(tl_far, tr_far, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(tl_far, tr_far, vlm_override=v_no).allow_recovery)
        self.assertFalse(interlock.evaluate(wall, wall, vlm_override=v_ok).allow_recovery)
        self.assertFalse(interlock.evaluate(wall, wall, vlm_override=v_no).allow_recovery)

        # VLM JSON parser strips <think> tags and rejects bad JSON
        ok, st, conf, bt = parse_vlm_clearance_json('<think>checking</think>{"clear":true,"confidence":0.88,"blocker_type":"none"}')
        self.assertTrue(ok)
        self.assertEqual((st, bt), ("ok", "none"))
        self.assertAlmostEqual(conf, 0.88, places=2)
        ok2, st2, _, _ = parse_vlm_clearance_json("not json")
        self.assertFalse(ok2)
        self.assertEqual(st2, "parse_error")

    def test_05_standup_rl_proprio_pd_dr_and_failfast(self) -> None:
        jmap = {f"joint_{i}": i for i in range(29)}
        del jmap["joint_0"]
        del jmap["joint_1"]
        jmap["left_hip_pitch_joint"] = 0
        jmap["left_knee_joint"] = 1
        kp, kd, tlim = build_default_g1_standup_gains(jmap)
        q = np.zeros(29, dtype=np.float32)
        qd = np.zeros(29, dtype=np.float32)
        pa = np.zeros(29, dtype=np.float32)
        obs = build_nonprivileged_standup_obs(q, qd, q, np.array([1, 0, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32), pa)
        self.assertEqual(obs.shape, (3 * 29 + 6,))
        tau = compute_pd_position_target_torques(np.ones(29, dtype=np.float32) * 5.0, q, qd, q, kp, kd, tlim)
        self.assertTrue(np.all(np.abs(tau) <= tlim + 1e-5))
        rew = compute_standup_step_reward(0.75, -0.98, 2, np.zeros(29, dtype=np.float32), pa, tau)
        self.assertGreater(rew["r_stand_bonus"], 0.0)
        rng = np.random.default_rng(42)
        dr = sample_physics_dr(rng)
        self.assertTrue(0.35 <= dr.floor_friction <= 1.0)
        self.assertTrue(0.90 <= dr.torso_mass_scale <= 1.10)
        ab, _ = should_abort_standup_ppo(900_000, 0.32, 0.30)
        self.assertTrue(ab)
        ab2, _ = should_abort_standup_ppo(900_000, 0.55, 0.30)
        self.assertFalse(ab2)
        jmap2 = {f"j{i}": i for i in range(29)}
        del jmap2["j3"], jmap2["j12"]
        jmap2["left_hip_pitch"] = 3
        jmap2["right_knee"] = 12
        tq = extract_hip_knee_peak_torques(np.linspace(1, 29, 29), jmap2)
        self.assertEqual(tq["hip_peak_torque_nm"], 4.0)
        self.assertEqual(tq["knee_peak_torque_nm"], 13.0)
        with self.assertRaises(ValueError):
            extract_hip_knee_peak_torques(np.zeros(35), jmap2)

    def test_07_launcher_runner_and_physics_contracts(self) -> None:
        import inspect

        bin_dir = THIS_DIR.parent.parent / "bin"
        sys.path.insert(0, str(bin_dir))
        import colab_detached_exec as cde  # noqa: E402

        sig = inspect.signature(cde.run_detached_colab_runner)
        self.assertIn("tag", sig.parameters)
        self.assertNotIn("runner_script", sig.parameters)

        launch_src = (THIS_DIR / "phase13b_colab_launch.py").read_text(encoding="utf-8")
        for req in ("--rclone-conf", "_refresh_loop", 'tag="p13b_runner"', '"--force"', '"up"', '"stop"'):
            self.assertIn(req, launch_src)
        for bad in ("ensure_session", "stop_session", "runner_script="):
            self.assertNotIn(bad, launch_src)

        runner_src = (THIS_DIR / "phase13b_colab_runner.py").read_text(encoding="utf-8")
        for req in ("pull_inputs_and_dinov2_10b", "stop_and_save", "unassign_runtime", "RCLONE_REFRESH_CONF"):
            self.assertIn(req, runner_src)

        import ast

        eval_src = (THIS_DIR / "phase13b_eval.py").read_text(encoding="utf-8")
        # Strip module docstring before negative substring checks
        mod_ast = ast.parse(eval_src)
        doc = ast.get_docstring(mod_ast) or ""
        eval_code_only = eval_src.replace(doc, "", 1)
        for bad in ("MjSpec.from_file", "build_g1_phase7b_mjb", "inject_symmetric_sensor_faults_v11", "data.ctrl[:"):
            self.assertNotIn(bad, eval_code_only)
        for req in ("env.contract.", "env.act_ids", "env.qvel_ids", "render_real_stereo_pair_mujoco", "count_foot_floor_contacts", "mujoco.mj_forward(env.model, env.data)", "lr_diff > 0.5", "max_abs_az_post_sto"):
            self.assertIn(req, eval_src)

    def test_08_gae_done_mask_foot_contact_and_head_transfer(self) -> None:
        adv, ret = compute_gae_advantages([1.0, 2.0, 100.0], [0.5, 0.5, 0.5], [False, True, False], last_value=0.0, gamma=0.99, lam=0.95)
        self.assertAlmostEqual(float(adv[1]), 2.0 - 0.5, places=5)
        self.assertAlmostEqual(float(ret[1]), 2.0, places=5)
        self.assertLess(float(adv[0]), 5.0)

        class _Con:
            def __init__(self, g1: int, g2: int) -> None:
                self.geom1, self.geom2 = g1, g2

        class _Model:
            geom_bodyid = np.array([0, 10, 11, 5], dtype=np.int32)

        class _Data:
            ncon = 2
            contact = [_Con(0, 3), _Con(0, 1)]  # pelvis (idx 3) + left foot (idx 1)

        self.assertEqual(count_foot_floor_contacts(_Model(), _Data(), 10, 11), 1)
        _Data.contact = [_Con(0, 1), _Con(0, 2)]  # left + right foot
        self.assertEqual(count_foot_floor_contacts(_Model(), _Data(), 10, 11), 2)

        sp0 = compute_head_specific_force_local(np.zeros(6), np.zeros(3), np.array([0.14, 0.0, 0.42]), np.eye(3))
        self.assertAlmostEqual(float(sp0[2]), 9.80665, places=5)
        sp1 = compute_head_specific_force_local(np.zeros(6), np.array([0.0, 0.0, 2.0]), np.array([0.14, 0.0, 0.42]), np.eye(3))
        self.assertAlmostEqual(float(sp1[0]), -0.56, places=5)

    def test_06_preview_and_tarball_dry_run(self) -> None:
        rep = {
            "vlm_model_loaded": "mock_qwen3",
            "wilcoxon_hic15_qdd_vs_baseline_p": 0.0005,
            "suite_b_hard_summary": {
                "qdd_seated_mrc_v13": {"hp_wilson95": {"pct": 91.7, "ci95_low_pct": 64.6, "ci95_high_pct": 98.5}, "mean_hic15": 110.0},
                "qdd_unbraked_baseline": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 820.0},
            },
            "stage4_specificity": {
                "blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
                "matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
                "textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
                "clear_free_space_accepted": {"k": 12, "n": 12, "pct": 100.0},
                "cleared_recovered_rl_standup": {"k": 9, "n": 12, "pct": 75.0},
            },
            "standup_ppo": {"history": [{"env_steps": 10000, "mean_max_pelvis_z_m": 0.35}, {"env_steps": 500000, "mean_max_pelvis_z_m": 0.74}]},
        }
        with tempfile.TemporaryDirectory() as td:
            png = render_preview_13b(rep, Path(td) / "p13b.png")
            self.assertTrue(png.is_file())
            self.assertLess(png.stat().st_size, 1_000_000)
        out = subprocess.check_output([sys.executable, str(THIS_DIR / "phase13b_colab_launch.py"), "--dry-run-tarball"], text=True)
        self.assertTrue(json.loads(out)["tarball_ok"])


if __name__ == "__main__":
    unittest.main()
