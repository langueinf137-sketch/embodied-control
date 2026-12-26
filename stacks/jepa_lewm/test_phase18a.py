#!/usr/bin/env python3
"""Mac CPU Unit Tests for Phase 18A (`0.00 CU`, ZERO Torch/GPU required!).

Verifies every Phase 18A invariant before Wave 1 Cloud Smoke:
  1. Seed firewall: demo (`4000..4499`), RL (`5000..6999`), val (`7800..7815`) all `< 8000`, blind `>= 8000`, disjoint.
  2. `spatial_softmax_2d_np_18a` exact sub-pixel 2D keypoint expectation recovery.
  3. `build_ibvs_residual_rl_obs_18a` produces `173D` strictly non-privileged vector passing `assert_non_privileged_obs`.
  4. `RecoverableIBVSSpiralController18A`:
       - Deterministic end-to-end insertion on `PureCPUSub3mmSpiralPegEnv17A` from `5.5 mm` (`> 2.5 mm` & `> P17 4.5 mm`!)
         off-axis bias + cocked tilt -> reaches `info["success"] == True` via `8.0 mm` Virtual-RCC spiral!
       - False-positive edge-slip detection triggers `RETRACT_RETRY` self-recovery and re-enters `LIFT_ALIGN_IBVS`!
  5. `RunningReturnNorm18A` cures large-return scale (`~500` -> `mean ~0, std ~1`).
  6. P2-1 Fix: `format_panel_d_title_18a` pairs `mcnemar_d_vs_a` & `wilcoxon_pf_d_vs_a` consistently + PNG `< 1 MB`.
  7. P2-2 Fix (`PRE_UNASSIGN_DRAIN_S_18A >= 35.0 s`) + `phase18a_colab_launch.py --dry-run` & orchestrator `--dry-run`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

JEPA_DIR = Path(__file__).resolve().parent
ROOT = JEPA_DIR.parent.parent
if str(JEPA_DIR) not in sys.path:
    sys.path.insert(0, str(JEPA_DIR))

from phase16a_peg_residual_rl import assert_peg_16a_seed_isolation
from phase17a_peg_spiral_impedance_rl import PureCPUSub3mmSpiralPegEnv17A
from phase18_wave_orchestrator import build_wave_commands_18
from phase18a_colab_runner import PRE_UNASSIGN_DRAIN_S_18A
from phase18a_make_preview import format_panel_d_title_18a, render_preview_18a
from phase18a_peg_ibvs_spiral_rl import (
    IBVS_RL_OBS_DIM_18A,
    PEG_BLIND_SEEDS_18A,
    PEG_DEMO_SEEDS_18A,
    PEG_RL_TRAIN_SEEDS_18A,
    PEG_VAL_SEEDS_18A,
    IBVSForceFSMState18A,
    RecoverableIBVSSpiralController18A,
    RunningReturnNorm18A,
    build_ibvs_residual_rl_obs_18a,
    build_non_privileged_fk_proprio_27d_18a,
    resize_rgb_hwc_uint8_18a,
    spatial_softmax_2d_np_18a,
)


def test_18a_seed_firewall_strict_disjoint() -> None:
    assert_peg_16a_seed_isolation(
        PEG_DEMO_SEEDS_18A, PEG_RL_TRAIN_SEEDS_18A, PEG_BLIND_SEEDS_18A[:24], val_seeds=PEG_VAL_SEEDS_18A
    )
    assert max(PEG_DEMO_SEEDS_18A) < 8000
    assert max(PEG_VAL_SEEDS_18A) < 8000
    assert min(PEG_BLIND_SEEDS_18A) >= 8000


def test_18a_spatial_softmax_subpixel_precision_and_obs_nonprivileged() -> None:
    # Single sharp peak at pixel (row=12, col=4) in 16x16 grid
    fmap = np.full((1, 2, 16, 16), -20.0, dtype=np.float32)
    fmap[0, 0, 12, 4] = 20.0
    fmap[0, 1, 0, 15] = 20.0
    coords = spatial_softmax_2d_np_18a(fmap)
    assert coords.shape == (1, 4)
    # Expected x in [-1, 1]: col 4 -> -1 + 2*(4/15) = -0.4667; col 15 -> +1.0
    assert abs(float(coords[0, 0]) - (-1.0 + 2.0 * 4.0 / 15.0)) < 1e-4
    assert abs(float(coords[0, 1]) - 1.0) < 1e-4
    # Expected y in [-1, 1]: row 12 -> -1 + 2*(12/15) = +0.6; row 0 -> -1.0
    assert abs(float(coords[0, 2]) - (-1.0 + 2.0 * 12.0 / 15.0)) < 1e-4
    assert abs(float(coords[0, 3]) - (-1.0)) < 1e-4

    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    r128 = resize_rgb_hwc_uint8_18a(rgb, 128)
    assert r128.shape == (128, 128, 3)

    p27 = build_non_privileged_fk_proprio_27d_18a(
        np.zeros(18, dtype=np.float32), np.array([0.1, 0.2, 0.3]), np.array([1.0, 0.0, 0.0, 0.0])
    )
    assert p27.shape == (27,)

    obs173 = build_ibvs_residual_rl_obs_18a(
        np.zeros(128, dtype=np.float32),
        np.zeros(6, dtype=np.float32),
        np.zeros(18, dtype=np.float32),
        np.zeros(6, dtype=np.float32),
        np.zeros(7, dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        base_rgb=rgb,
        wrist_rgb=rgb,
    )
    assert obs173.shape == (IBVS_RL_OBS_DIM_18A,) == (173,)


def test_18a_recoverable_spiral_solves_5p5mm_bias_and_edge_slip_triggers_retract() -> None:
    # 1. Verify expanded 8.0 mm Virtual-RCC spiral inserts from 5.5 mm offset (> Phase 17's 4.5 mm ceiling!)
    env = PureCPUSub3mmSpiralPegEnv17A(hole_clearance_radius_m=0.0025, hole_ang_tol_rad=0.080)
    env.reset(seed=5010)
    env.place_grasped_at_biased_hole_contact(
        lat_offset_yz_m=(0.0055, -0.0015), standoff_m=0.003, tilt_pitch_yaw_rad=(0.045, 0.055)
    )
    ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    ctrl.grasp_latch.grasped_latched = True
    ctrl._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)

    succ = False
    for _ in range(180):
        dx_w, _ = ctrl.update_kinematic_displacement_history(env.tcp_pos, env.tcp_quat)
        prop18 = np.concatenate([env.qpos, env.qvel]).astype(np.float32)
        # Deliberately feed a noisy biased IBVS estimate (~5.5 mm error) so spiral MUST close the gap!
        act, _ = ctrl.compute_joint_command(
            pred_grasp_4d=np.zeros(4),
            pred_hole_6d=np.array([0.002, 0.0, 0.0, 0.0, 0.0, 0.0]),
            proprio_18d=prop18,
            qpos_7=env.qpos[:7],
            tcp_pos=env.tcp_pos,
            tcp_quat_wxyz=env.tcp_quat,
            jacobian_world_6x7=env._J,
            dx_tcp_realized_world=dx_w,
            noisy_w6=env.wrench_6d,
            act_low=env.act_low,
            act_high=env.act_high,
        )
        _, _, term, _, info = env.step(act)
        if info["success"]:
            succ = True
            break
    assert succ, f"8mm spiral should insert from 5.5mm bias! spiral={ctrl.spiral.total_spiral_triggers}, latches={ctrl.spiral.total_drop_in_latches}"
    assert ctrl.spiral.total_spiral_triggers >= 1 and ctrl.spiral.total_drop_in_latches >= 1

    # 2. Verify false-positive edge-slip detection triggers deterministic RETRACT_RETRY!
    ctrl2 = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    ctrl2.grasp_latch.grasped_latched = True
    ctrl2.spiral.drop_in_latched = True
    ctrl2.spiral._drop_in_anchor_pos = np.array([0.0, 0.0, 0.1])
    ctrl2.spiral._insert_progress_m = 0.032  # > 25 mm travel in free air
    ctrl2._set_state(IBVSForceFSMState18A.DROP_IN_INSERT)
    _, meta = ctrl2.compute_joint_command(
        pred_grasp_4d=np.zeros(4),
        pred_hole_6d=np.array([-0.03, 0.022, 0.015, 0.0, 0.0, 0.0]),  # 26 mm visual YZ error -> clearly missed box!
        proprio_18d=np.zeros(18, dtype=np.float32),
        qpos_7=np.zeros(7),
        tcp_pos=np.array([0.032, 0.0, 0.1]),
        tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        jacobian_world_6x7=np.eye(6, 7),
        dx_tcp_realized_world=np.array([0.008, 0.0, 0.0]),
        noisy_w6=np.zeros(6),  # 0 N lateral bore guidance!
        act_low=np.full(8, -3.0, dtype=np.float32),
        act_high=np.full(8, 3.0, dtype=np.float32),
    )
    assert meta["fsm_state"] == IBVSForceFSMState18A.RETRACT_RETRY.value
    assert meta["edge_slips_detected"] == 1 and meta["retract_retries_total"] == 1


def test_18a_return_norm_and_p2_1_p2_2_fixes(tmp_path: Path) -> None:
    rn = RunningReturnNorm18A()
    big_rets = np.linspace(380.0, 540.0, 64, dtype=np.float32)
    rn.update(big_rets)
    normed = rn.normalize(big_rets)
    assert abs(float(np.mean(normed))) < 0.2 and float(np.max(np.abs(normed))) < 3.0

    # P2-1 exact label pairing test
    peg_mock = {
        "mcnemar_d_vs_a": {"p_value": 0.0039},
        "wilcoxon_pf_d_vs_a": {"p_value": 0.0123},
        "wilcoxon_pf_c_vs_b": {"p_value": 0.8888},
        "ibvs_val_metrics": {"val_hole_yz_err_mm": 2.4, "val_hole_ang_err_deg": 2.1},
        "arms": {
            "dexprism_cowm_vision_p17_anchor": {"sr_wilson95": {"k": 0, "n": 24, "pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 13.8}, "mean_peak_force_n": 89.7},
            "spatial_softmax_ibvs_vision": {"sr_wilson95": {"k": 6, "n": 24, "pct": 25.0, "ci95_low_pct": 12.0, "ci95_high_pct": 44.9}, "mean_peak_force_n": 74.2},
            "spatial_softmax_ibvs_ft_spiral": {"sr_wilson95": {"k": 14, "n": 24, "pct": 58.3, "ci95_low_pct": 38.8, "ci95_high_pct": 75.5}, "mean_peak_force_n": 58.1, "spiral_triggers_total": 18, "drop_in_latches_total": 14, "retract_retries_total": 2},
            "spatial_softmax_ibvs_ft_spiral_rl": {"sr_wilson95": {"k": 15, "n": 24, "pct": 62.5, "ci95_low_pct": 42.7, "ci95_high_pct": 78.8}, "mean_peak_force_n": 54.8, "spiral_triggers_total": 17, "drop_in_latches_total": 15, "retract_retries_total": 1},
        },
    }
    title = format_panel_d_title_18a(peg_mock)
    assert "D vs A" in title and "0.0039" in title and "0.0123" in title and "0.8888" not in title

    png_p = tmp_path / "p18a_test.png"
    render_preview_18a({"vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct", "peg_insertion_paired": peg_mock}, png_p)
    assert png_p.is_file() and 10_000 < png_p.stat().st_size < 1_000_000

    # P2-2 drain guard & Wave 1/2 orchestrator dry-run checks
    assert PRE_UNASSIGN_DRAIN_S_18A >= 35.0
    cmd_a1, _, cmd_b1, _ = build_wave_commands_18(1, sys.executable)
    assert "--n-per-axis" in cmd_a1 and cmd_a1[cmd_a1.index("--n-per-axis") + 1] == "2"
    assert "--ppo-steps" in cmd_b1

    r = subprocess.run(
        [sys.executable, str(JEPA_DIR / "phase18a_colab_launch.py"), "--dry-run"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    info = json.loads(r.stdout.strip().splitlines()[-1])
    assert info["dry_run"] is True and info["tarball_ok"] is True


def test_18a_runner_aligns_base_ckpt_dinov2_and_vlm_deps() -> None:
    """Regression test: runner paths must match phase17a_colab_runner.py & phase16a_eval_pipeline.py."""
    r18_txt = (JEPA_DIR / "phase18a_colab_runner.py").read_text(encoding="utf-8")
    assert 'SCRATCH_ROOT / "p12a_base" / "flow_p10a_spatial_3dbg_ortho_v10.safetensors"' in r18_txt
    assert "p10a_s1_policy.pt" not in r18_txt
    assert 'SCRATCH_ROOT / "hf_cache" / "dinov2-small"' in r18_txt
    assert "Embodied_AI_Cloud/weights/dinov2-small/" in r18_txt
    assert "Embodied_AI_Cloud/models/dinov2-small/" not in r18_txt
    assert "pip_vlm_deps_18a" in r18_txt and "torchvision==0.21.0" in r18_txt
    peg_txt = (JEPA_DIR / "phase18a_peg_ibvs_spiral_rl.py").read_text(encoding="utf-8")
    assert "\nimport json\n" in peg_txt


def test_18a_wave15_dinov2_fusion_grasp_retry_and_dynamic_panel_b() -> None:
    """Wave 1.5 A1/A2/A3/A4: DINOv2-16x16 fusion, RETRACT_GRASP_RETRY, grasped-gated RL, dynamic Panel B."""
    assert hasattr(IBVSForceFSMState18A, "RETRACT_GRASP_RETRY")
    ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    ctrl.reset()
    ctrl._set_state(IBVSForceFSMState18A.DESCEND_CLAMP)
    ctrl._clamping_started = True
    ctrl._clamp_hold_ticks = int(ctrl.cfg.clamp_ticks) - 1
    _, meta = ctrl.compute_joint_command(
        pred_grasp_4d=np.zeros(4),
        pred_hole_6d=np.zeros(6),
        proprio_18d=np.zeros(18, dtype=np.float32),  # empty grasp!
        qpos_7=np.zeros(7),
        tcp_pos=np.array([0.0, 0.0, 0.05]),
        tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        jacobian_world_6x7=np.eye(6, 7),
        dx_tcp_realized_world=np.zeros(3),
        noisy_w6=np.zeros(6),
        act_low=np.full(8, -3.0, dtype=np.float32),
        act_high=np.full(8, 3.0, dtype=np.float32),
        rl_action_8=np.ones(8, dtype=np.float32),
    )
    assert meta["fsm_state"] == IBVSForceFSMState18A.RETRACT_GRASP_RETRY.value
    assert ctrl.grasp_retries_total == 1

    peg_txt = (JEPA_DIR / "phase18a_peg_ibvs_spiral_rl.py").read_text(encoding="utf-8")
    for req in (
        "_extract_dinov2_patch_grid_16_18a",
        "gt_roundtrip_metrics",
        "val_grasp_near_mm",
        "val_hole_yz_near_mm",
        "if rl_action_8 is not None and grasped:",
        "rl_grasp_rate",
        "rl_spiral_rate",
    ):
        assert req in peg_txt, f"Missing Wave 1.5 A-fix marker: {req}"

    pv_txt = (JEPA_DIR / "phase18a_make_preview.py").read_text(encoding="utf-8")
    assert "Faulted (n={n_f})" in pv_txt and "val_hole_yz_near_mm" in pv_txt


def test_18a_wave16_gt_roundtrip_lift_dagger_and_diag_mode() -> None:
    """Wave 1.6 fixes: lift_delta_z_m=0.090, live grasp_rel+R_hole[:,0] in gt_roundtrip, 3-step DAgger, w16_diag mode."""
    from phase18a_peg_ibvs_spiral_rl import RecoverableIBVSSpiralConfig18A

    cfg = RecoverableIBVSSpiralConfig18A()
    assert abs(float(cfg.lift_delta_z_m) - 0.090) < 1e-6

    peg_txt = (JEPA_DIR / "phase18a_peg_ibvs_spiral_rl.py").read_text(encoding="utf-8")
    for req in (
        "g_locked_insert_dir",
        "g_grasp_rel_p",
        "g_grasp_rel_refined",
        "for _jb in range(3):",
        "diag_only: bool = False",
        "per_seed_diagnostics",
        "finger_w_at_clamp_mm",
        "peak_force_stage",
        "seeds_with_grasp_lock",
    ):
        assert req in peg_txt, f"Missing Wave 1.6 fix marker: {req}"

    ev_txt = (JEPA_DIR / "phase18a_eval_pipeline.py").read_text(encoding="utf-8")
    rn_txt = (JEPA_DIR / "phase18a_colab_runner.py").read_text(encoding="utf-8")
    assert '"w16_diag"' in ev_txt and "phase18a_w16_diag_report.json" in ev_txt
    assert 'run_mode not in ("w16_diag", "w17_diag")' in rn_txt

    r = subprocess.run(
        [sys.executable, str(JEPA_DIR / "phase18a_colab_launch.py"), "--mode", "w16_diag", "--dry-run"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    info = json.loads(r.stdout.strip().splitlines()[-1])
    assert info["dry_run"] is True and info["mode"] == "w16_diag"


def test_18a_wave17_pure_vision_zero_shortcut_and_controller_fixes() -> None:
    """W1.7 invariants: ZERO qpos/qvel/tcp_pos in vision nets, coarse-to-fine handoff, tighter grasp & 2.5N spiral."""
    import ast
    from phase18a_peg_ibvs_spiral_rl import RecoverableIBVSSpiralConfig18A
    from phase18a_pure_vision_w17 import (
        BASE_WORLD_TARGET_DIM_18A,
        compose_c2f_targets_from_pure_vision_18a,
    )

    # 1. Controller fixes verified
    cfg = RecoverableIBVSSpiralConfig18A()
    assert abs(float(cfg.grasp_descend_tol_m) - 0.008) < 1e-6
    assert abs(float(cfg.grasp_rot_ready_tol_rad) - 0.060) < 1e-6
    assert int(cfg.lift_ticks) == 18
    assert abs(float(cfg.spiral_f_contact_thresh_n) - 2.5) < 1e-6
    ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    assert abs(float(ctrl.spiral.cfg.f_contact_thresh_n) - 2.5) < 1e-6

    # 2. Structural zero-shortcut proof: neither pure-vision class accepts proprio/qvel/tcp_pos!
    w17_src = (JEPA_DIR / "phase18a_pure_vision_w17.py").read_text(encoding="utf-8")
    tree = ast.parse(w17_src)
    found_classes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in ("BaseCamWorldLocalizer18A", "WristCamIBVSRefiner18A"):
            found_classes[node.name] = node
    assert set(found_classes.keys()) == {"BaseCamWorldLocalizer18A", "WristCamIBVSRefiner18A"}
    for cname, cnode in found_classes.items():
        body_src = ast.get_source_segment(w17_src, cnode) or ""
        assert "USES_PROPRIO = False" in body_src, f"{cname} missing USES_PROPRIO = False"
        assert "USES_QVEL = False" in body_src, f"{cname} missing USES_QVEL = False"
        assert "USES_TCP_POS = False" in body_src, f"{cname} missing USES_TCP_POS = False"
        for sub in cnode.body:
            if isinstance(sub, ast.FunctionDef) and sub.name == "forward":
                arg_names = [a.arg for a in sub.args.args]
                for forbidden in ("prop", "proprio", "qpos", "qvel", "tcp_pos"):
                    assert not any(forbidden in a for a in arg_names), f"{cname}.forward leaks {forbidden}: {arg_names}"

    # 3. Coarse-to-fine FK handoff & wild wrist-outlier rejection
    base_pred = np.array([0.0, 0.0, 0.02, 1.0, 0.0, 0.20, 0.0, 0.12, 1.0, 0.0, 0.16], dtype=np.float64)
    assert base_pred.shape == (BASE_WORLD_TARGET_DIM_18A,)
    far_tcp = np.array([0.0, 0.0, 0.25], dtype=np.float64)
    topdown_q = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)  # 180 deg around Y -> Z down, X flipped
    out_far = compose_c2f_targets_from_pure_vision_18a(
        base_pred, far_tcp, topdown_q, wrist_grasp_6d=np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
    )
    # Far range MUST ignore wrist prediction entirely and point straight down (-0.23m world Z)
    assert abs(float(np.linalg.norm(out_far["grasp_4d"][:3])) - 0.23) < 1e-4

    near_tcp = np.array([0.0, 0.0, 0.055], dtype=np.float64)  # 35 mm above grasp
    # Wild outlier (> 50 mm diff from base) MUST be rejected!
    out_outlier = compose_c2f_targets_from_pure_vision_18a(
        base_pred, near_tcp, topdown_q, wrist_grasp_6d=np.array([0.2, 0.2, 0.2, 0.0, 0.0, 0.0])
    )
    assert abs(float(np.linalg.norm(out_outlier["grasp_4d"][:3])) - 0.035) < 1e-4

    # Close-range consistent wrist refiner smoothly blends!
    out_near = compose_c2f_targets_from_pure_vision_18a(
        base_pred, near_tcp, topdown_q, wrist_grasp_6d=np.array([0.01, 0.0, 0.035, 0.0, 0.0, 0.0])
    )
    assert abs(float(out_near["grasp_4d"][0])) > 0.004

    # 4. Dry-run CLI verification for w17_diag
    r = subprocess.run(
        [sys.executable, str(JEPA_DIR / "phase18a_colab_launch.py"), "--mode", "w17_diag", "--dry-run"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    info = json.loads(r.stdout.strip().splitlines()[-1])
    assert info["dry_run"] is True and info["mode"] == "w17_diag"

    # 5. W1.8/W1.9 invariants: CoordConv 224x224, 3600 resets, 90 ep, per-axis hole RMSE, WristCam val, push_ax & 4 diag fields
    for req in (
        "nn.Conv2d(5, 32",
        "_append_coord_conv",
        "n_base_reset_seeds: int = 3600",
        "base_epochs: int = 90",
        "use_wrist_hole: bool = False",
        "val_base_hole_x_mm",
        "val_wrist_grasp_mm",
        "val_wrist_hole_yz_mm",
        "peg_half_sizes_mm",
        "final_peg_head_minus_hole_xyz_mm",
        "min_hole_yz_mm",
        "final_is_grasped",
    ):
        assert req in w17_src, f"Missing W1.8/W1.9 marker in phase18a_pure_vision_w17.py: {req}"
    peg_src = (JEPA_DIR / "phase18a_peg_ibvs_spiral_rl.py").read_text(encoding="utf-8")
    assert "dp_ax = float(np.dot(dp_hole_w, push_ax))" in peg_src


def test_18a_wave19_fk_stall_spiral_drop_in_and_no_wrist_hole_blend() -> None:
    """W1.9: 6-tick FK stall triggers 14mm spiral at 0 N FT; +8 mm advance latches DROP_IN_INSERT; wrist_hole disabled."""
    from phase18a_peg_ibvs_spiral_rl import RecoverableIBVSSpiralConfig18A
    from phase18a_pure_vision_w17 import compose_c2f_targets_from_pure_vision_18a

    cfg = RecoverableIBVSSpiralConfig18A()
    assert abs(float(cfg.spiral_r_max_m) - 0.0120) < 1e-6
    assert abs(float(cfg.spiral_axial_preload_m) - 0.0038) < 1e-6
    assert int(cfg.fk_stall_window_ticks) == 6
    assert abs(float(cfg.fk_drop_in_advance_m) - 0.0030) < 1e-6
    assert abs(float(cfg.ibvs_yz_ready_tol_m) - 0.0020) < 1e-6

    ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    ctrl.grasp_latch.grasped_latched = True
    ctrl._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)

    # 1. Six stalled ticks at 0.0 N force MUST trigger non-privileged FK stall spiral!
    push_ax = np.array([1.0, 0.0, 0.0])
    p_wall = np.array([0.10, 0.0, 0.12])
    meta_last = {}
    for _ in range(6):
        _, meta_last = ctrl.compute_joint_command(
            pred_grasp_4d=np.zeros(4),
            pred_hole_6d=np.array([0.05, 0.25, -0.25, 0.0, 0.0, 0.0]),  # huge biased vision error!
            proprio_18d=np.zeros(18, dtype=np.float32),
            qpos_7=np.zeros(7),
            tcp_pos=p_wall,
            tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            jacobian_world_6x7=np.eye(6, 7),
            dx_tcp_realized_world=np.zeros(3),
            noisy_w6=np.zeros(6),
            act_low=np.full(8, -3.0, dtype=np.float32),
            act_high=np.full(8, 3.0, dtype=np.float32),
            aligned_insert_dir_world=push_ax,
        )
    assert meta_last["spiral_active"] is True
    assert meta_last["fk_spiral_triggers_total"] == 1
    assert ctrl.spiral.total_spiral_triggers == 1

    # 2. W1.12 Progressive compliant ratchet + freeze-phi:
    #    - Blocked wall keeps ratchet=0 and phi unfrozen.
    #    - +1.5mm bore slide freezes phi (holding spiral_yz constant over the open hole mouth!).
    #    - Two consecutive stalled ticks (<0.3mm) unfreeze phi and resume spiral.
    #    - Subsequent +1.5mm slides ratchet cumulatively to >=4.0mm and latch DROP_IN_INSERT!
    assert abs(float(ctrl._fk_ratchet_total_m)) < 1e-9
    assert ctrl._fk_phi_frozen is False

    def _step_fk(x_off: float, dx_step: float) -> Dict[str, Any]:
        _, m = ctrl.compute_joint_command(
            pred_grasp_4d=np.zeros(4),
            pred_hole_6d=np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]),
            proprio_18d=np.zeros(18, dtype=np.float32),
            qpos_7=np.zeros(7),
            tcp_pos=p_wall + np.array([x_off, 0.0, 0.0]),
            tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            jacobian_world_6x7=np.eye(6, 7),
            dx_tcp_realized_world=np.array([dx_step, 0.0, 0.0]),
            noisy_w6=np.zeros(6),
            act_low=np.full(8, -3.0, dtype=np.float32),
            act_high=np.full(8, 3.0, dtype=np.float32),
            aligned_insert_dir_world=push_ax,
        )
        return m

    m_slip1 = _step_fk(0.0015, 0.0015)
    assert m_slip1["fk_spiral_phi_frozen"] is True
    phi_frozen_val = float(ctrl._fk_spiral_phi)
    r_frozen_val = float(ctrl._fk_spiral_r)
    m_pause1 = _step_fk(0.0019, 0.0004)  # inside old [0.3, 0.8) deadband: tick 1 holds frozen!
    assert m_pause1["fk_spiral_phi_frozen"] is True
    assert abs(float(ctrl._fk_spiral_phi) - phi_frozen_val) < 1e-9
    assert abs(float(ctrl._fk_spiral_r) - r_frozen_val) < 1e-9
    m_pause2 = _step_fk(0.0019, 0.0)     # tick 2 (< 0.6 mm): MUST unfreeze and resume spiral!
    assert m_pause2["fk_spiral_phi_frozen"] is False
    assert float(ctrl._fk_spiral_phi) > phi_frozen_val
    _step_fk(0.0030, 0.0011)
    meta_drop = _step_fk(0.0045, 0.0015)
    assert meta_drop["fsm_state"] == IBVSForceFSMState18A.DROP_IN_INSERT.value
    assert meta_drop["drop_in_latched"] is True
    assert meta_drop["fk_drop_in_latches_total"] == 1
    assert meta_drop["fk_spiral_phi_frozen"] is False

    # 3. use_wrist_hole=False ignores even a close-range wrist_hole_6d completely!
    base_pred = np.array([0.0, 0.0, 0.02, 1.0, 0.0, 0.20, 0.0, 0.12, 1.0, 0.0, 0.16], dtype=np.float64)
    near_hole_tcp = np.array([0.02, 0.0, 0.12], dtype=np.float64)  # 16 mm from pre-contact target
    q_td = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    out_no_wh = compose_c2f_targets_from_pure_vision_18a(
        base_pred, near_hole_tcp, q_td, wrist_hole_6d=np.array([0.0, 0.04, 0.04, 0.0, 0.0, 0.0])
    )
    out_none = compose_c2f_targets_from_pure_vision_18a(base_pred, near_hole_tcp, q_td, wrist_hole_6d=None)
    assert np.allclose(out_no_wh["hole_6d"], out_none["hole_6d"], atol=1e-9)

    # 4. W1.10: active spiral MUST hold anchor_quat rock-solid even under constant huge torque (ZERO runaway!)
    ctrl_q = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    ctrl_q.grasp_latch.grasped_latched = True
    ctrl_q._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)
    q_anc = np.array([1.0, 0.0, 0.0, 0.0])
    big_tau = np.array([0.0, 0.0, 0.0, 0.0, 2.0, -2.0])
    act_q = None
    for _ in range(8):
        act_q, _ = ctrl_q.compute_joint_command(
            pred_grasp_4d=np.zeros(4),
            pred_hole_6d=np.zeros(6),
            proprio_18d=np.zeros(18, dtype=np.float32),
            qpos_7=np.zeros(7),
            tcp_pos=p_wall,
            tcp_quat_wxyz=q_anc,
            jacobian_world_6x7=np.eye(6, 7),
            dx_tcp_realized_world=np.zeros(3),
            noisy_w6=big_tau,
            act_low=np.full(8, -3.0, dtype=np.float32),
            act_high=np.full(8, 3.0, dtype=np.float32),
            aligned_insert_dir_world=push_ax,
        )
    assert act_q is not None and float(np.max(np.abs(act_q[3:6]))) < 1e-6, f"Spiral torque runaway! rot_dq={act_q[3:6]}"


def test_18a_seven_axis_merge_audit_helper() -> None:
    """Option B helper strictly checks 28/28/28 fault_episodes and discloses early-missed events honestly."""
    from phase18a_seven_axis_merge import build_fault_injection_audit_18a

    rows = []
    for arm in ("arm0_flat", "arm1_vlm_cali_no_rec", "arm2_vlm_cali_cts_gated_fsm"):
        for idx in range(28):
            missed = arm == "arm1_vlm_cali_no_rec" and idx == 13
            rows.append(
                {
                    "axis": "language_ood",
                    "seed": 8000 + idx,
                    "arm": arm,
                    "fault_injected_episode": True,
                    "injected_overforce_events": 0 if missed else 1,
                    "injected_slip_events": 1,
                    "success": 0,
                    "peak_force_n": 49.0 if missed else 55.0,
                    "vlm_status": "ok",
                }
            )
    audit = build_fault_injection_audit_18a(rows)
    assert audit["fault_episodes_symmetric"] is True
    assert audit["raw_strict_all_events_symmetric"] is False
    assert audit["raw_fault_episodes_by_arm"] == {
        "arm0_flat": 28,
        "arm1_vlm_cali_no_rec": 28,
        "arm2_vlm_cali_cts_gated_fsm": 28,
    }
    assert audit["raw_overforce_events_by_arm"]["arm1_vlm_cali_no_rec"] == 27
    assert len(audit["early_missed_overforce_episodes"]) == 1
