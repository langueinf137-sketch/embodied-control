#!/usr/bin/env python3
"""Pure-CPU unit tests for Phase 19A (`PEG-19`) — Wave 0 Gate."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

JEPA_DIR = Path(__file__).resolve().parent
ROOT = JEPA_DIR.parent.parent
STACK_B_DIR = ROOT / "stacks" / "stack_b"
for _p in (str(JEPA_DIR), str(STACK_B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase14a_peg_expert import PegSceneSnapshot, quat_wxyz_to_rotmat, rotmat_to_quat_wxyz  # noqa: E402
from phase18a_peg_ibvs_spiral_rl import IBVSForceFSMState18A  # noqa: E402
from phase19a_colab_launch import MAX_CU_BUDGET_19A, build_phase19a_tarball  # noqa: E402
from phase19a_live_peg_ibvs import (  # noqa: E402
    BASE_CAM_SEEDS_19A,
    BLIND_SEEDS_19A,
    BORE_INSERT_STEP_M_19A,
    DEMO_IBVS_SEEDS_19A,
    RL_TRAIN_SEEDS_19A,
    SPIRAL_ARC_STEP_M_19A,
    SPIRAL_FREEZE_ADV_M_19A,
    SPIRAL_FROZEN_PRELOAD_M_19A,
    SPIRAL_LATCH_M_19A,
    SPIRAL_PRELOAD_M_19A,
    VAL_SEEDS_19A,
    FeatherSpiralConfig19A,
    FeatherSpiralIBVSController19A,
    _axis_angle_between_unit_vecs,
    _clamp_live_dp_trust_region_19a,
    _compute_spiral_dphi_constant_arc_19a,
    _decouple_lever_arm_step_19a,
    assert_phase19a_seed_firewall,
    compute_train_only_live_peg_to_hole_target_19a,
    pack_diff_base_rgb_9ch_19a,
)
from phase19a_make_preview import format_spiral_arm_label_19a  # noqa: E402


def _extract_class_ast(path: Path, class_name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise AssertionError(f"Class {class_name} not found in {path}")


def _assert_zero_proprio_ast(path: Path, class_name: str) -> None:
    cls = _extract_class_ast(path, class_name)
    flags = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name) and t.id in ("USES_PROPRIO", "USES_QVEL", "USES_TCP_POS"):
                    assert isinstance(stmt.value, ast.Constant), f"{class_name}.{t.id} must be literal False"
                    flags[t.id] = stmt.value.value
    assert flags == {"USES_PROPRIO": False, "USES_QVEL": False, "USES_TCP_POS": False}, (
        f"{class_name} missing/invalid zero-shortcut flags: {flags}"
    )

    forbidden = {"qpos", "qvel", "tcp_pos", "tcp_quat", "proprio", "proprio_18d", "joint_pos", "joint_vel"}
    for m in cls.body:
        if isinstance(m, ast.FunctionDef) and m.name in ("__init__", "forward", "predict_single", "predict_single_with_kps"):
            arg_names = {a.arg.lower() for a in m.args.args + m.args.kwonlyargs}
            hit = arg_names & forbidden
            assert not hit, f"{class_name}.{m.name} accepts forbidden shortcut args: {sorted(hit)}"
            for n in ast.walk(m):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id.lower() in forbidden:
                    raise AssertionError(f"{class_name}.{m.name} references forbidden name `{n.id}`")
                if isinstance(n, ast.Attribute) and n.attr.lower() in forbidden:
                    raise AssertionError(f"{class_name}.{m.name} accesses forbidden attr `.{n.attr}`")


def test_ast_zero_proprio_qvel_tcp_pos_in_all_19a_vision_nets() -> None:
    _assert_zero_proprio_ast(JEPA_DIR / "phase19a_live_peg_ibvs.py", "HighResBaseCamLocalizer19A")
    _assert_zero_proprio_ast(JEPA_DIR / "phase19a_live_peg_ibvs.py", "LivePegToHoleIBVS19A")
    _assert_zero_proprio_ast(JEPA_DIR / "phase18a_pure_vision_w17.py", "BaseCamWorldLocalizer18A")
    _assert_zero_proprio_ast(JEPA_DIR / "phase18a_pure_vision_w17.py", "WristCamIBVSRefiner18A")


def test_four_way_disjoint_seed_firewall() -> None:
    assert_phase19a_seed_firewall(
        BASE_CAM_SEEDS_19A, DEMO_IBVS_SEEDS_19A, RL_TRAIN_SEEDS_19A, VAL_SEEDS_19A, BLIND_SEEDS_19A
    )
    assert len(BASE_CAM_SEEDS_19A) == 4000
    assert len(RL_TRAIN_SEEDS_19A) == 1600
    assert len(VAL_SEEDS_19A) == 32
    assert len(BLIND_SEEDS_19A) == 24
    # Overlap BaseCam with RL
    with pytest.raises(AssertionError):
        assert_phase19a_seed_firewall([2000, 6000], [4000], [6000, 6001], [7800], [8000])
    # Overlap Demo with RL
    with pytest.raises(AssertionError):
        assert_phase19a_seed_firewall([2000], [4000, 6050], [6050], [7800], [8000])
    # RL out of range
    with pytest.raises(AssertionError):
        assert_phase19a_seed_firewall([2000], [4000], [5999], [7800], [8000])
    with pytest.raises(AssertionError):
        assert_phase19a_seed_firewall([2000], [4000], [7600], [7800], [8000])
    # Val out of range
    with pytest.raises(AssertionError):
        assert_phase19a_seed_firewall([2000], [4000], [6000], [7799], [8000])
    with pytest.raises(AssertionError):
        assert_phase19a_seed_firewall([2000], [4000], [6000], [8000], [8001])
    # Blind leakage
    with pytest.raises(AssertionError):
        assert_phase19a_seed_firewall([2000], [4000], [6000], [7800], [7999])


def test_live_peg_to_hole_target_cancels_cantilever_droop() -> None:
    ins_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    hx = 0.105
    hole_pos = np.array([0.20, 0.00, 0.15], dtype=np.float64)
    standoff = 0.004
    contact_head_w = hole_pos - (hx + standoff) * ins_dir

    # Synthetic -3.8 deg downward cantilever droop around +Y over 170 mm -> -11.27 mm Z droop
    droop_deg = 3.8
    droop_rad = math.radians(droop_deg)
    peg_axis = np.array([math.cos(droop_rad), 0.0, -math.sin(droop_rad)], dtype=np.float64)
    # Place peg tail such that peg_head is shifted -3 mm in Y and drooped -11.27 mm in Z relative to contact_head_w
    peg_head_pos = contact_head_w + np.array([-0.010, -0.003, -0.170 * math.sin(droop_rad)], dtype=np.float64)
    peg_pos = peg_head_pos - hx * peg_axis
    # Level identity TCP frame
    snap = PegSceneSnapshot(
        qpos_7=np.zeros(7, dtype=np.float64),
        tcp_pos=peg_pos.copy(),
        tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        jacobian_6x7=np.eye(6, 7, dtype=np.float64),
        peg_pos=peg_pos,
        peg_quat_wxyz=np.array([math.cos(droop_rad / 2.0), 0.0, math.sin(droop_rad / 2.0), 0.0], dtype=np.float64),
        peg_half_sizes=np.array([hx, 0.015, 0.015], dtype=np.float64),
        peg_head_pos=peg_head_pos,
        hole_pos=hole_pos,
        hole_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        wrench_6d=np.zeros(6, dtype=np.float32),
        act_low=-np.ones(8, dtype=np.float32),
        act_high=np.ones(8, dtype=np.float32),
        is_grasped=True,
        is_success=False,
    )
    tgt = compute_train_only_live_peg_to_hole_target_19a(
        snap, locked_insert_dir=ins_dir, contact_standoff_m=standoff
    )
    assert tgt.shape == (6,) and tgt.dtype == np.float32
    expected_dp = contact_head_w - peg_head_pos
    assert float(np.linalg.norm(tgt[:3] - expected_dp)) < 1e-4, f"dp mismatch: {tgt[:3]} vs {expected_dp}"
    # Canceling droop means nose lifts UP (+Z), corresponding to negative Y rotation vector (-3.8 deg)
    assert float(tgt[2]) > 0.011, f"Expected > +11 mm droop cancellation in Z, got {tgt[2]*1000:.2f} mm"
    assert abs(math.degrees(float(tgt[4])) + droop_deg) < 0.1, (
        f"Expected pitch correction -{droop_deg:.2f} deg around Y, got {math.degrees(float(tgt[4])):.3f} deg"
    )
    # Verify rotation error vector actually maps peg_axis -> ins_dir
    drot = _axis_angle_between_unit_vecs(peg_axis, ins_dir)
    assert abs(np.linalg.norm(drot) - droop_rad) < 1e-6
    # Anti-parallel case should give pi rad
    anti = _axis_angle_between_unit_vecs(np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
    assert abs(float(np.linalg.norm(anti)) - math.pi) < 1e-6


def test_feather_spiral_strict_1p8mm_preload_and_ratchet_latch() -> None:
    cfg = FeatherSpiralConfig19A()
    assert math.isclose(cfg.spiral_axial_preload_m, SPIRAL_PRELOAD_M_19A, abs_tol=1e-9)
    assert math.isclose(cfg.spiral_axial_preload_m, 0.0018, abs_tol=1e-9)
    assert math.isclose(cfg.fk_freeze_adv_m, SPIRAL_FREEZE_ADV_M_19A, abs_tol=1e-9)
    assert math.isclose(cfg.fk_drop_in_advance_m, SPIRAL_LATCH_M_19A, abs_tol=1e-9)
    assert math.isclose(cfg.bore_insert_step_m, BORE_INSERT_STEP_M_19A, abs_tol=1e-9)

    ctrl = FeatherSpiralIBVSController19A(cfg=cfg, use_live_ibvs=True, use_feather_spiral=True)
    assert not ctrl.should_query_live_ibvs()
    ctrl._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)
    assert not ctrl.should_query_live_ibvs()
    ctrl._coarse_done = True
    assert ctrl.should_query_live_ibvs()

    ctrl_no_live = FeatherSpiralIBVSController19A(cfg=cfg, use_live_ibvs=False, use_feather_spiral=True)
    ctrl_no_live._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)
    ctrl_no_live._coarse_done = True
    assert not ctrl_no_live.should_query_live_ibvs()

    # Drive spiral trigger and verify STRICT 1.8 mm preload (no 3.8 / 8.0 mm spike before latch!)
    ctrl._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)
    ins_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p0 = np.array([0.0, 0.0, 0.15], dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    J = np.eye(6, 7, dtype=np.float64)
    act_lo = -np.ones(8, dtype=np.float32) * 3.0
    act_hi = np.ones(8, dtype=np.float32) * 3.0
    p18 = np.zeros(18, dtype=np.float32)
    z4 = np.zeros(4, dtype=np.float32)
    z6 = np.zeros(6, dtype=np.float32)
    w6 = np.zeros(6, dtype=np.float32)

    for _ in range(cfg.fk_stall_window_ticks):
        act, info = ctrl.compute_joint_command(
            pred_grasp_4d=z4, pred_grasp_rot_3d=np.zeros(3), pred_hole_6d=z6,
            aligned_insert_dir_world=ins_dir, proprio_18d=p18,
            qpos_7=np.zeros(7), tcp_pos=p0, tcp_quat_wxyz=q_id,
            jacobian_world_6x7=J, noisy_w6=w6, act_low=act_lo, act_high=act_hi,
        )
    assert info["spiral_active"] is True
    assert ctrl.fk_spiral_triggers_total == 1
    assert info["drop_in_latched"] is False
    # Axial command step while on wall MUST stay <= 1.8 mm (strict feather preload!)
    assert abs(float(act[0])) <= cfg.spiral_axial_preload_m + 1e-5, f"Preload spike on wall: {act[0]*1000:.3f} mm"

    # Simulate +0.8 mm axial slide -> freezes phi and ratchets anchor forward by +0.8 mm
    phi_before = ctrl._fk_spiral_phi
    p1 = p0 + np.array([0.0008, 0.0, 0.0])
    _, info1 = ctrl.compute_joint_command(
        pred_grasp_4d=z4, pred_grasp_rot_3d=np.zeros(3), pred_hole_6d=z6,
        aligned_insert_dir_world=ins_dir, proprio_18d=p18,
        qpos_7=np.zeros(7), tcp_pos=p1, tcp_quat_wxyz=q_id,
        jacobian_world_6x7=J, noisy_w6=w6, act_low=act_lo, act_high=act_hi,
    )
    assert info1["fk_spiral_phi_frozen"] is True
    assert math.isclose(ctrl._fk_spiral_phi, phi_before, abs_tol=1e-9)
    assert math.isclose(ctrl._fk_ratchet_total_m, 0.0008, abs_tol=1e-6)

    # Two stalled ticks while frozen -> unfreezes phi
    for _ in range(2):
        _, info_s = ctrl.compute_joint_command(
            pred_grasp_4d=z4, pred_grasp_rot_3d=np.zeros(3), pred_hole_6d=z6,
            aligned_insert_dir_world=ins_dir, proprio_18d=p18,
            qpos_7=np.zeros(7), tcp_pos=p1, tcp_quat_wxyz=q_id,
            jacobian_world_6x7=J, noisy_w6=w6, act_low=act_lo, act_high=act_hi,
        )
    assert info_s["fk_spiral_phi_frozen"] is False

    # Advance twice more by +1.8 mm (capped per tick at 1.8 mm) -> cumulative >= 3.0 mm -> DROP_IN_INSERT!
    p_cur = p1.copy()
    for _ in range(2):
        p_cur = p_cur + np.array([0.0018, 0.0, 0.0])
        act_d, info_d = ctrl.compute_joint_command(
            pred_grasp_4d=z4, pred_grasp_rot_3d=np.zeros(3), pred_hole_6d=z6,
            aligned_insert_dir_world=ins_dir, proprio_18d=p18,
            qpos_7=np.zeros(7), tcp_pos=p_cur, tcp_quat_wxyz=q_id,
            jacobian_world_6x7=J, noisy_w6=w6, act_low=act_lo, act_high=act_hi,
        )
    assert info_d["drop_in_latched"] is True
    assert info_d["fsm_state"] == IBVSForceFSMState18A.DROP_IN_INSERT.value
    assert ctrl.fk_drop_in_latches_total == 1
    assert math.isclose(float(act_d[0]), cfg.bore_insert_step_m, abs_tol=1e-4)


def test_dynamic_spiral_label_fixes_p18a_cosmetic_p2() -> None:
    assert "12mm" in format_spiral_arm_label_19a({"spiral_r_max_mm": 12.0})
    assert "15mm" in format_spiral_arm_label_19a({"spiral_r_max_mm": 15.0})
    assert "12mm" in format_spiral_arm_label_19a({})


def test_phase19a_colab_launch_dry_run_and_uploader_contract() -> None:
    assert MAX_CU_BUDGET_19A == 15.0
    tp, rels = build_phase19a_tarball()
    try:
        assert tp.is_file() and tp.stat().st_size > 1000
        for must_have in (
            "stacks/jepa_lewm/phase19a_live_peg_ibvs.py",
            "stacks/jepa_lewm/phase19a_make_preview.py",
            "stacks/jepa_lewm/phase19a_colab_runner.py",
            "stacks/jepa_lewm/phase19a_colab_launch.py",
            "stacks/jepa_lewm/p10a_4task_norm_stats.json",
        ):
            assert must_have in rels, f"Missing {must_have} in tarball"
    finally:
        tp.unlink(missing_ok=True)

    for mode in ("w1_smoke", "full"):
        proc = subprocess.run(
            [sys.executable, str(JEPA_DIR / "phase19a_colab_launch.py"), "--mode", mode, "--dry-run"],
            capture_output=True, text=True, check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["dry_run"] is True and payload["phase"] == "19A" and payload["mode"] == mode
        assert payload["drive_target"] == "gdrive:Embodied_AI_Cloud/runs/phase19_a"

    # Confirm PacedDriveUploader18A actually supports upload_directory_verified_17a
    p19a_runner = (JEPA_DIR / "phase19a_colab_runner.py").read_text(encoding="utf-8")
    p17a_runner = (JEPA_DIR / "phase17a_colab_runner.py").read_text(encoding="utf-8")
    assert "cli.upload_directory_verified_17a(" in p19a_runner
    assert "def upload_directory_verified_17a(" in p17a_runner


_KNOWN_EXTERNAL_MODULES = {
    "numpy", "scipy", "torch", "torchvision", "mujoco", "gymnasium", "mani_skill",
    "matplotlib", "PIL", "cv2", "transformers", "accelerate", "bitsandbytes",
    "safetensors", "requests", "pytest", "warp", "mujoco_warp", "yaml",
}


def _ast_exported_symbols(mod_path: Path) -> set[str]:
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    syms: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    syms.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            syms.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                syms.add(a.asname or a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                syms.add(a.asname or a.name.split(".")[0])
    return syms


def _assert_all_local_imports_resolve(py_files: list[Path]) -> None:
    stdlib = getattr(sys, "stdlib_module_names", set())
    search_dirs = (ROOT / "bin", ROOT / "stacks" / "jepa_lewm", ROOT / "stacks" / "stack_b")
    issues: list[str] = []
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in stdlib or top in _KNOWN_EXTERNAL_MODULES:
                        continue
                    if not any((d / f"{top}.py").is_file() for d in search_dirs):
                        issues.append(f"{pf.name}:L{node.lineno} missing module `import {alias.name}`")
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                if top in stdlib or top in _KNOWN_EXTERNAL_MODULES:
                    continue
                mod_file = next((d / f"{top}.py" for d in search_dirs if (d / f"{top}.py").is_file()), None)
                if mod_file is None:
                    issues.append(f"{pf.name}:L{node.lineno} missing module `from {node.module} import ...`")
                    continue
                exported = _ast_exported_symbols(mod_file)
                for alias in node.names:
                    if alias.name != "*" and alias.name not in exported:
                        issues.append(
                            f"{pf.name}:L{node.lineno} missing symbol `{alias.name}` in {mod_file.relative_to(ROOT)}"
                        )
    assert not issues, "Unresolved local/lazy imports:\n" + "\n".join(issues)


def test_ast_all_phase19a_local_and_lazy_imports_resolve() -> None:
    files = sorted(JEPA_DIR.glob("phase19a_*.py"))
    assert len(files) == 4
    _assert_all_local_imports_resolve(files)


def test_lever_arm_decoupling_zero_double_compensation() -> None:
    tip_off_m = 0.170
    droop_rad = math.radians(3.8)
    r_tip_w = np.array([tip_off_m, 0.0, 0.0], dtype=np.float64)
    # Rotating nose UP around +Y is negative Y rotation vector; tip swings UP by +tip_off * droop_rad
    rot_cmd_w = np.array([0.0, -droop_rad, 0.0], dtype=np.float64)
    dp_tip_cmd_w = np.array([0.002, 0.001, tip_off_m * droop_rad], dtype=np.float64)
    dp_tcp_w, rot_step_w = _decouple_lever_arm_step_19a(dp_tip_cmd_w, rot_cmd_w, r_tip_w, max_rot_step_rad=0.14)
    # First-order rigid-body motion of peg tip MUST match dp_tip_cmd_w within < 0.1 mm
    dp_tip_actual = dp_tcp_w + np.cross(rot_step_w, r_tip_w)
    assert float(np.linalg.norm(dp_tip_actual - dp_tip_cmd_w)) < 1e-6
    # Z translation of TCP itself collapses to ~0 mm (rotation alone cancels the +11.27 mm droop!)
    assert abs(float(dp_tcp_w[2])) < 5e-4
    # Clipped rotation case must still decouple using the ACTUAL clipped rot_step_w
    rot_huge = np.array([0.0, -0.50, 0.0], dtype=np.float64)
    dp_tcp_c, rot_step_c = _decouple_lever_arm_step_19a(dp_tip_cmd_w, rot_huge, r_tip_w, max_rot_step_rad=0.10)
    assert abs(float(np.linalg.norm(rot_step_c)) - 0.10) < 1e-9
    assert float(np.linalg.norm((dp_tcp_c + np.cross(rot_step_c, r_tip_w)) - dp_tip_cmd_w)) < 1e-6


def test_so3_live_target_corrects_roll_and_droop_with_180deg_symmetry() -> None:
    ins_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    hx = 0.105
    hole_pos = np.array([0.20, 0.00, 0.15], dtype=np.float64)
    standoff = 0.004
    droop_rad = math.radians(3.8)
    roll_rad = math.radians(8.0)

    # Build R_peg = R_x(roll) @ R_y(droop)
    cx, sx = math.cos(roll_rad), math.sin(roll_rad)
    cy, sy = math.cos(droop_rad), math.sin(droop_rad)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    R_peg = Rx @ Ry
    peg_axis = R_peg[:, 0]
    contact_head_w = hole_pos - (hx + standoff) * ins_dir
    peg_head_pos = contact_head_w - np.array([0.0, 0.0, 0.011])
    peg_pos = peg_head_pos - hx * peg_axis

    def _mk_snap(R_m: np.ndarray) -> PegSceneSnapshot:
        return PegSceneSnapshot(
            qpos_7=np.zeros(7, dtype=np.float64),
            tcp_pos=peg_pos.copy(),
            tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            jacobian_6x7=np.eye(6, 7, dtype=np.float64),
            peg_pos=peg_pos,
            peg_quat_wxyz=rotmat_to_quat_wxyz(R_m),
            peg_half_sizes=np.array([hx, 0.015, 0.015], dtype=np.float64),
            peg_head_pos=peg_head_pos,
            hole_pos=hole_pos,
            hole_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            wrench_6d=np.zeros(6, dtype=np.float32),
            act_low=-np.ones(8, dtype=np.float32),
            act_high=np.ones(8, dtype=np.float32),
            is_grasped=True,
            is_success=False,
        )

    tgt = compute_train_only_live_peg_to_hole_target_19a(_mk_snap(R_peg), locked_insert_dir=ins_dir, contact_standoff_m=standoff)
    # Must correct BOTH +8.0 deg roll (negative X rotvec) AND -3.8 deg droop (negative Y rotvec)
    assert abs(math.degrees(float(tgt[3])) + 8.0) < 0.25, f"roll err={math.degrees(float(tgt[3])):.3f} deg"
    assert abs(math.degrees(float(tgt[4])) + 3.8) < 0.25, f"pitch err={math.degrees(float(tgt[4])):.3f} deg"

    # 180-deg roll flipped peg: det=+1 preserved and symmetry collapses roll error to same ~-8 deg!
    R_flip = R_peg @ np.diag([1.0, -1.0, -1.0])
    assert math.isclose(float(np.linalg.det(R_flip)), 1.0, abs_tol=1e-9)
    tgt_flip = compute_train_only_live_peg_to_hole_target_19a(_mk_snap(R_flip), locked_insert_dir=ins_dir, contact_standoff_m=standoff)
    assert np.allclose(tgt_flip[3:6], tgt[3:6], atol=1e-4)


def test_constant_arc_length_feather_spiral_dwells_on_hole() -> None:
    cfg = FeatherSpiralConfig19A()
    assert math.isclose(cfg.spiral_arc_step_m, SPIRAL_ARC_STEP_M_19A, abs_tol=1e-9)
    assert math.isclose(cfg.spiral_frozen_preload_m, SPIRAL_FROZEN_PRELOAD_M_19A, abs_tol=1e-9)
    assert cfg.live_funnel_max_steps == 14
    assert math.isclose(cfg.live_yz_ready_tol_m, 0.0028, abs_tol=1e-9)
    assert math.isclose(cfg.live_rot_ready_tol_rad, 0.045, abs_tol=1e-9)
    assert math.isclose(cfg.live_int_clip_m, 0.0040, abs_tol=1e-9)
    # At r = 8 mm and r = 12 mm, tangential step r * dphi MUST be <= 1.5 mm/tick!
    for r_m in (0.0025, 0.005, 0.008, 0.012):
        dphi = _compute_spiral_dphi_constant_arc_19a(r_m, arc_step_m=cfg.spiral_arc_step_m, max_dphi_rad=cfg.spiral_max_dphi_rad)
        assert r_m * dphi <= 0.0015 + 1e-9, f"Arc step too fast at r={r_m*1000:.1f}mm: {r_m*dphi*1000:.2f} mm/tick"
    assert cfg.spiral_axial_preload_m <= 0.0018 + 1e-9
    assert cfg.spiral_frozen_preload_m <= 0.0026 + 1e-9

    # Verify bounded +/-4 mm integral bias accumulates only in live_funnel and resets on state exit
    ctrl = FeatherSpiralIBVSController19A(cfg=cfg, use_live_ibvs=True, use_feather_spiral=True)
    ctrl._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)
    ctrl._coarse_done = True
    for _ in range(10):
        ctrl.compute_joint_command(
            pred_grasp_4d=np.zeros(4), pred_grasp_rot_3d=np.zeros(3), pred_hole_6d=np.zeros(6),
            live_hole_6d=np.array([0.0, 0.0, 0.050, 0.0, 0.0, 0.0]),
            aligned_insert_dir_world=np.array([1.0, 0.0, 0.0]), proprio_18d=np.zeros(18),
            qpos_7=np.zeros(7), tcp_pos=np.array([0.0, 0.0, 0.15]),
            tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), jacobian_world_6x7=np.eye(6, 7),
            noisy_w6=np.zeros(6), act_low=-np.ones(8) * 3.0, act_high=np.ones(8) * 3.0,
        )
    assert float(np.max(np.abs(ctrl._live_int_w))) <= cfg.live_int_clip_m + 1e-9
    ctrl._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)
    assert np.allclose(ctrl._live_int_w, 0.0)


def test_world_frame_target_is_invariant_to_arbitrary_tcp_quat() -> None:
    ins_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    hx = 0.105
    hole_pos = np.array([0.20, 0.00, 0.15], dtype=np.float64)
    peg_axis = np.array([math.cos(0.06), 0.0, -math.sin(0.06)], dtype=np.float64)
    peg_head_pos = hole_pos - np.array([hx + 0.012, 0.005, 0.011])
    peg_pos = peg_head_pos - hx * peg_axis
    R_peg = np.array([
        [math.cos(0.06), 0.0, math.sin(0.06)],
        [0.0, 1.0, 0.0],
        [-math.sin(0.06), 0.0, math.cos(0.06)],
    ], dtype=np.float64)

    def _mk(q_tcp: np.ndarray) -> PegSceneSnapshot:
        return PegSceneSnapshot(
            qpos_7=np.zeros(7), tcp_pos=peg_pos.copy(), tcp_quat_wxyz=q_tcp,
            jacobian_6x7=np.eye(6, 7), peg_pos=peg_pos, peg_quat_wxyz=rotmat_to_quat_wxyz(R_peg),
            peg_half_sizes=np.array([hx, 0.015, 0.015]), peg_head_pos=peg_head_pos,
            hole_pos=hole_pos, hole_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            wrench_6d=np.zeros(6, dtype=np.float32), act_low=-np.ones(8, dtype=np.float32),
            act_high=np.ones(8, dtype=np.float32), is_grasped=True, is_success=False,
        )

    t_id = compute_train_only_live_peg_to_hole_target_19a(_mk(np.array([1.0, 0.0, 0.0, 0.0])), locked_insert_dir=ins_dir)
    # Arbitrary non-identity TCP rotation (roll+pitch+yaw ~ 25 deg)
    ang = math.radians(25.0)
    ax = np.array([0.4, -0.7, 0.58]); ax /= np.linalg.norm(ax)
    q_rot = np.concatenate([[math.cos(ang / 2.0)], math.sin(ang / 2.0) * ax])
    t_rot = compute_train_only_live_peg_to_hole_target_19a(_mk(q_rot), locked_insert_dir=ins_dir)
    assert np.allclose(t_id, t_rot, atol=1e-7), f"Target scrambled by tcp_quat: {t_id} vs {t_rot}"


def test_diff9_packing_highres56_architecture_and_trust_region_clamp() -> None:
    live = np.full((2, 3, 16, 16), 0.7, dtype=np.float32)
    t0 = np.full((2, 3, 16, 16), 0.2, dtype=np.float32)
    b9 = pack_diff_base_rgb_9ch_19a(live, t0)
    assert b9.shape == (2, 9, 16, 16)
    assert np.allclose(b9[:, 0:3], live)
    assert np.allclose(b9[:, 3:6], t0)
    assert np.allclose(b9[:, 6:9], 0.5, atol=1e-6)
    assert np.allclose(pack_diff_base_rgb_9ch_19a(t0, t0)[:, 6:9], 0.0)

    src = (JEPA_DIR / "phase19a_live_peg_ibvs.py").read_text(encoding="utf-8")
    assert "SpatialSoftmax2d56(56, 56)" in src
    assert "self.base_enc = EncCls(9," in src
    assert "nn.Dropout(0.15)" in src
    assert "nn.Dropout(0.10)" in src

    # Trust-region clamp prevents -93.90 mm runaway!
    push_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    dp_base = np.array([0.020, 0.002, -0.005], dtype=np.float64)
    dp_bad = np.array([0.080, 0.040, -0.094], dtype=np.float64)
    clamped = _clamp_live_dp_trust_region_19a(dp_bad, dp_base, push_ax, trust_yz_m=0.022, trust_ax_m=0.025)
    diff = clamped - dp_base
    assert abs(float(diff[0])) <= 0.025 + 1e-9
    assert float(np.linalg.norm(diff[1:3])) <= 0.022 + 1e-9

    # Inside trust region stays untouched
    dp_good = np.array([0.025, 0.005, 0.006], dtype=np.float64)
    assert np.allclose(_clamp_live_dp_trust_region_19a(dp_good, dp_base, push_ax), dp_good)

    # Clean contact pose lock: bogus -93 mm live_hole_6d MUST be ignored in GUARDED_CONTACT_SPIRAL!
    ctrl = FeatherSpiralIBVSController19A(use_live_ibvs=True, use_feather_spiral=False)
    ctrl._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)
    act, _ = ctrl.compute_joint_command(
        pred_grasp_4d=np.zeros(4), pred_grasp_rot_3d=np.zeros(3), pred_hole_6d=np.zeros(6),
        live_hole_6d=np.array([0.0, 0.0, -0.094, 0.0, 0.0, 0.0]),
        aligned_insert_dir_world=push_ax, proprio_18d=np.zeros(18),
        qpos_7=np.zeros(7), tcp_pos=np.array([0.0, 0.0, 0.15]),
        tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), jacobian_world_6x7=np.eye(6, 7),
        noisy_w6=np.zeros(6), act_low=-np.ones(8) * 3.0, act_high=np.ones(8) * 3.0,
    )
    assert abs(float(act[2])) < 1e-6, f"Contact lock failed to ignore bogus -94mm Z: {act[2]}"
    assert math.isclose(float(act[0]), ctrl.cfg.pre_spiral_push_m, abs_tol=1e-4)

    # Verify coarse `pred_hole_6d` (TCP frame) vs live `live_hole_6d` (WORLD frame) agree under 90-deg TCP yaw!
    q_yaw90 = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], dtype=np.float64)
    R_yaw90 = quat_wxyz_to_rotmat(q_yaw90)
    dp_w = np.array([0.0, 0.015, 0.012], dtype=np.float64)
    dp_tcp = R_yaw90.T @ dp_w
    ctrl_c = FeatherSpiralIBVSController19A(use_live_ibvs=True, use_feather_spiral=True)
    ctrl_c._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)
    ctrl_c._coarse_done = False
    act_c, _ = ctrl_c.compute_joint_command(
        pred_grasp_4d=np.zeros(4), pred_grasp_rot_3d=np.zeros(3),
        pred_hole_6d=np.concatenate([dp_tcp, np.zeros(3)]),
        live_hole_6d=np.concatenate([dp_w, np.zeros(3)]),
        aligned_insert_dir_world=push_ax, proprio_18d=np.zeros(18),
        qpos_7=np.zeros(7), tcp_pos=np.array([0.0, 0.0, 0.15]),
        tcp_quat_wxyz=q_yaw90, jacobian_world_6x7=np.eye(6, 7),
        noisy_w6=np.zeros(6), act_low=-np.ones(8) * 3.0, act_high=np.ones(8) * 3.0,
    )
    assert act_c[1] > 0.005 and act_c[2] > 0.005, f"Coarse frame mismatch: {act_c[:3]}"

    ctrl_l = FeatherSpiralIBVSController19A(use_live_ibvs=True, use_feather_spiral=True)
    ctrl_l._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)
    ctrl_l._coarse_done = True
    act_l, _ = ctrl_l.compute_joint_command(
        pred_grasp_4d=np.zeros(4), pred_grasp_rot_3d=np.zeros(3),
        pred_hole_6d=np.concatenate([dp_tcp, np.zeros(3)]),
        live_hole_6d=np.concatenate([dp_w, np.zeros(3)]),
        aligned_insert_dir_world=push_ax, proprio_18d=np.zeros(18),
        qpos_7=np.zeros(7), tcp_pos=np.array([0.0, 0.0, 0.15]),
        tcp_quat_wxyz=q_yaw90, jacobian_world_6x7=np.eye(6, 7),
        noisy_w6=np.zeros(6), act_low=-np.ones(8) * 3.0, act_high=np.ones(8) * 3.0,
    )
    assert act_l[1] > 0.005 and act_l[2] > 0.005, f"Live world-frame mismatch: {act_l[:3]}"


def test_guarded_contact_rigid_yz_rail_lock_prevents_gravity_freefall() -> None:
    assert math.isclose(BORE_INSERT_STEP_M_19A, 0.0100, abs_tol=1e-9)
    push_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p_lock = np.array([0.050, 0.010, 0.150], dtype=np.float64)
    for use_sp in (False, True):
        ctrl = FeatherSpiralIBVSController19A(use_live_ibvs=True, use_feather_spiral=use_sp)
        ctrl._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)
        ctrl._contact_lock_pos = p_lock.copy()
        ctrl._contact_lock_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        # Simulate -5 mm gravity droop in Z and +2 mm drift in Y while advancing +3 mm in X
        p_drooped = p_lock + np.array([0.003, 0.002, -0.005], dtype=np.float64)
        act, _ = ctrl.compute_joint_command(
            pred_grasp_4d=np.zeros(4), pred_grasp_rot_3d=np.zeros(3), pred_hole_6d=np.zeros(6),
            live_hole_6d=np.zeros(6), aligned_insert_dir_world=push_ax, proprio_18d=np.zeros(18),
            qpos_7=np.zeros(7), tcp_pos=p_drooped, tcp_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            jacobian_world_6x7=np.eye(6, 7), noisy_w6=np.zeros(6),
            act_low=-np.ones(8) * 3.0, act_high=np.ones(8) * 3.0,
        )
        # Active pull-back MUST restore Z (+5 mm) and Y (-2 mm), while axial lead stays <= pre_spiral_push_m!
        assert math.isclose(float(act[2]), +0.005, abs_tol=1e-4), f"Expected +5mm Z rail pullback, got {act[2]*1000:.2f}mm"
        assert math.isclose(float(act[1]), -0.002, abs_tol=1e-4), f"Expected -2mm Y rail pullback, got {act[1]*1000:.2f}mm"
        assert float(act[0]) <= ctrl.cfg.pre_spiral_push_m + 1e-4






