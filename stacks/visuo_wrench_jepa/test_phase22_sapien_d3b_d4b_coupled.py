"""Wave 0 CPU unit tests for Phase 22 Pre-Vault Coupled D3b + D4b Zero-Proprio SAPIEN Controller & Guardrail."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from scripts.phase22_d3b_d4b_joint_sapien_val_eval import (
    make_coupled_d3b_d4b_controller_subclass_22c,
    wrap_live_ibvs_for_coupled_d3b_d4b_22c,
    wrap_residual_ppo_for_coupled_d3b_d4b_22c,
)
from stacks.jepa_lewm.phase14a_peg_expert import damped_least_squares_ik_step
from stacks.jepa_lewm.phase21_seed_vault import VAL_SEEDS_P21A_ACTIVE24, guard_phase21_eval_seeds
from stacks.jepa_lewm.phase21a_diff_force_critic import (
    BORE_RCC_LEVER_ARM_M_21B,
    VAL_SEEDS_P21A_HOLDOUT24,
    DifferentiableForceJammingCritic21B,
)
from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    VisuoWrenchVisualEncoder22,
)
from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
    HistoryRolloutDualGuardrailMapper22B,
    HistoryRolloutVisuoWrenchACJEPA22B,
)
from stacks.visuo_wrench_jepa.phase22_sapien_d3b_d4b_coupled import (
    BORE_STEP_FREE_M_22C,
    BORE_STEP_UNWEDGE_M_22C,
    SPIRAL_FROZEN_PRELOAD_MAX_M_22C,
    SPIRAL_PRELOAD_MAX_M_22C,
    TRAIN_SEEDS_P21A_MUJOCO128_22C,
    TRAIN_SEEDS_P21A_SAPIEN10_22C,
    TRAIN_SEEDS_P22_MUJOCO64_22C,
    USES_PRIVILEGED_BORE_POSE_22C,
    USES_PROPRIO_22C,
    USES_QVEL_22C,
    USES_TCP_POS_IN_VISION_22C,
    NonPrivilegedWristFTLeadEstimator22C,
    apply_all_phase_cartesian_force_guardrail_22c,
    audit_pre_vault_d3b_d4b_joint_gate_22c,
    build_sapien_sliding_acjepa_windows_22c,
    compute_anticipated_bore_step_22c,
    compute_anticipated_spiral_preload_22c,
    compute_chamfer_moment_rcc_22c,
    compute_full_wrench_rcc_admittance_22c,
    extract_wrist_rgb_from_live_ibvs_args,
    harvest_real_mujoco_egl_peg_acjepa_trajectories_22c,
    pack_sapien_zero_proprio_contact_24d,
    project_coupled_d3b_d4b_rl_action_22c,
)


def test_zero_proprio_ast_and_nine_partition_seed_firewall() -> None:
    assert USES_PROPRIO_22C is False
    assert USES_QVEL_22C is False
    assert USES_TCP_POS_IN_VISION_22C is False
    assert USES_PRIVILEGED_BORE_POSE_22C is False
    assert NonPrivilegedWristFTLeadEstimator22C.USES_PROPRIO is False
    assert VisuoWrenchVisualEncoder22.USES_PROPRIO is False

    mod_path = pathlib.Path(__file__).resolve().parent / "phase22_sapien_d3b_d4b_coupled.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    forbidden = {"qpos", "qvel", "tcp_pos", "tcp_quat", "proprio", "proprio_18d", "joint_pos", "joint_vel"}
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack_sapien_zero_proprio_contact_24d"]
    assert len(fn_nodes) == 1
    fn = fn_nodes[0]
    arg_names = {a.arg.lower() for a in fn.args.args + fn.args.kwonlyargs}
    assert not (arg_names & forbidden)
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            assert sub.id.lower() not in forbidden

    assert guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")["vault_locked_clean"] is True
    assert guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")["vault_locked_clean"] is True
    assert guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_SAPIEN10_22C, mode="train_p21a")["vault_locked_clean"] is True
    assert guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_MUJOCO128_22C, mode="train_p21a")["vault_locked_clean"] is True
    assert guard_phase21_eval_seeds(TRAIN_SEEDS_P22_MUJOCO64_22C, mode="train_p22")["vault_locked_clean"] is True

    with pytest.raises(PermissionError):
        guard_phase21_eval_seeds([10100], mode="val_a")
    with pytest.raises(ValueError):
        guard_phase21_eval_seeds([8000], mode="val_a")
    with pytest.raises(RuntimeError, match="Red-Line 1"):
        harvest_real_mujoco_egl_peg_acjepa_trajectories_22c(None)


def test_free_air_ft_tare_lead_compensation_and_zero_proprio_c24() -> None:
    est = NonPrivilegedWristFTLeadEstimator22C()
    const_bias = np.array([0.42, -0.35, 0.51, 0.03, -0.02, 0.01], dtype=np.float32)
    for _ in range(4):
        w_tared, _, f_t, _ = est.update(const_bias, in_free_air_approach=True)
    assert est.tare_locked is True
    assert f_t < 1e-5

    # Sudden contact onset filtered through alpha=0.45 sensor LPF -> lead estimator recovers fast onset
    step_contact = const_bias + np.array([-2.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w_tared_c, _, f_t_c, f_lead_c = est.update(step_contact, in_free_air_approach=False)
    assert math.isclose(float(f_t_c), 2.20, rel_tol=1e-4)
    assert f_lead_c > f_t_c * 1.45

    c24 = pack_sapien_zero_proprio_contact_24d(
        w_tared_c,
        np.array([0.015, -0.003, 0.002, 0.01, -0.01, 0.0], dtype=np.float32),
        np.array([0.018, -0.003, 0.002, 0.01, -0.01, 0.0], dtype=np.float32),
        in_spiral=True,
        phi_frozen=False,
        drop_in_latched=False,
        f_lead_n=f_lead_c,
    )
    assert c24.shape == (24,) and c24.dtype == np.float32
    assert math.isclose(float(c24[6]), 1.0, abs_tol=1e-6)
    assert c24[21] == 1.0 and c24[22] == 0.0 and c24[23] == 0.0


def test_serialized_d3b_d4b_projection_and_wall_shear_gate() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(7)
    critic = DifferentiableForceJammingCritic21B().to(dev).eval()
    acjepa = HistoryRolloutVisuoWrenchACJEPA22B().to(dev).eval()
    assert TARGET_PARAM_MIN_P22 <= acjepa.count_total_parameters() <= TARGET_PARAM_MAX_P22

    mapper = HistoryRolloutDualGuardrailMapper22B(acjepa, force_limit_n=3.35, use_fp16_on_cuda=False, enable_cuda_graph=False)
    rgb = extract_wrist_rgb_from_live_ibvs_args(
        (np.zeros((128, 128, 3), dtype=np.uint8), np.full((128, 128, 3), 120, dtype=np.uint8)),
        {},
        device=dev,
    )
    assert rgb is not None and tuple(rgb.shape) == (1, 3, 112, 112)
    mapper.update_slow_visual_guardrail_10hz(rgb)

    a_raw = np.array([0.50, 0.35, -0.30, 0.25, -0.20, 0.15, 0.20, -0.10], dtype=np.float32)
    # 1) Pre-contact hover: preserves lateral centering channels
    a_hover, diag_h = project_coupled_d3b_d4b_rl_action_22c(
        a_raw,
        w6_tared=np.zeros(6, dtype=np.float32),
        f_lead_n=0.2,
        ibvs_6d=np.array([0.022, 0.004, -0.003, 0.0, 0.0, 0.0], dtype=np.float32),
        prev_ibvs_6d=None,
        prev_exec_a8=np.zeros(8, dtype=np.float32),
        in_spiral_contact=False,
        phi_frozen=False,
        drop_in_latched=False,
        critic=critic,
        d4b_mapper=mapper,
        device=dev,
    )
    assert a_hover.shape == (8,)
    assert abs(float(a_hover[1])) > 0.05 and abs(float(a_hover[2])) > 0.05
    assert "d4_pred_force_h4_n" in diag_h

    # 2) Active wall-contact spiral: zeroes translation shear [0:3] and spiral/gripper [6:8]
    a_wall, _ = project_coupled_d3b_d4b_rl_action_22c(
        a_raw,
        w6_tared=np.array([-1.9, 0.2, -0.1, 0.0, 0.0, 0.0], dtype=np.float32),
        f_lead_n=1.95,
        ibvs_6d=np.array([0.003, 0.002, -0.001, 0.0, 0.0, 0.0], dtype=np.float32),
        prev_ibvs_6d=None,
        prev_exec_a8=a_hover,
        in_spiral_contact=True,
        phi_frozen=False,
        drop_in_latched=False,
        critic=critic,
        d4b_mapper=mapper,
        device=dev,
    )
    assert np.allclose(a_wall[:3], 0.0) and np.allclose(a_wall[6:], 0.0)

    # 3) Post-latch / phi_frozen: strictly zero RL perturbation
    a_latch, _ = project_coupled_d3b_d4b_rl_action_22c(
        a_raw,
        w6_tared=np.array([-2.1, 0.8, 0.4, 0.0, 0.0, 0.0], dtype=np.float32),
        f_lead_n=2.25,
        ibvs_6d=np.zeros(6, dtype=np.float32),
        prev_ibvs_6d=None,
        prev_exec_a8=a_wall,
        in_spiral_contact=False,
        phi_frozen=False,
        drop_in_latched=True,
        critic=critic,
        d4b_mapper=mapper,
        device=dev,
    )
    assert np.allclose(a_latch, 0.0)


def test_full_wrench_bore_unwedging_chamfer_rcc_and_all_phase_force_guardrail() -> None:
    ins = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # Preload & frozen preload both stay strictly <= 1.40 mm and throttle under high D4b forecast
    p_lo, fp_lo = compute_anticipated_spiral_preload_22c(np.zeros(6), f_lead_n=0.4)
    p_hi, fp_hi = compute_anticipated_spiral_preload_22c(
        np.array([-2.9, 0.0, 0.0, 0.0, 0.0, 0.0]), f_lead_n=3.1, d4_pred_force_h4_n=4.0
    )
    assert p_hi < p_lo <= SPIRAL_PRELOAD_MAX_M_22C + 1e-9
    assert fp_hi < fp_lo <= SPIRAL_FROZEN_PRELOAD_MAX_M_22C + 1e-9

    # Chamfer moment RCC pivots strictly about peg tip (zero lateral tip displacement!)
    dp_ch, dr_ch = compute_chamfer_moment_rcc_22c(np.array([-1.8, 0.0, 0.0, 0.0, 0.32, -0.25]), ins)
    assert float(np.linalg.norm(dr_ch)) > 0.0
    tip_shift = dp_ch + np.cross(dr_ch, BORE_RCC_LEVER_ARM_M_21B * ins)
    assert float(np.linalg.norm(tip_shift)) < 1e-9

    # Lateral-only 2-point bore wedging (f_ax == 0, ||f_lat|| == 4.2 N) MUST trigger stall & step throttling!
    w_lat_wedge = np.array([0.0, 3.6, -2.2, 0.0, 0.22, 0.0], dtype=np.float64)
    step_drag = compute_anticipated_bore_step_22c(w_lat_wedge, f_lead_n=4.2, stall_ticks=0)
    step_unwedge = compute_anticipated_bore_step_22c(w_lat_wedge, f_lead_n=4.2, stall_ticks=3)
    assert step_drag < BORE_STEP_FREE_M_22C
    assert math.isclose(step_unwedge, BORE_STEP_UNWEDGE_M_22C, abs_tol=1e-9)

    dp_adm, dr_adm, stalled = compute_full_wrench_rcc_admittance_22c(
        w_lat_wedge,
        ins,
        f_lead_n=4.2,
        tcp_pos=np.array([0.1200, 0.0, 0.15]),
        prev_bore_tcp_pos=np.array([0.1201, 0.0, 0.15]),
        stall_ticks=2,
    )
    assert stalled is True
    assert float(np.linalg.norm(dp_adm)) > 0.0 and float(np.linalg.norm(dr_adm)) > 0.0

    # All-phase Cartesian PD guardrail caps pre-grasp table slam AND lever-arm contact windup
    J = np.eye(6, 7, dtype=np.float64)
    q0 = np.zeros(7, dtype=np.float64)
    lo = -np.ones(8, dtype=np.float32) * 2.8
    hi = np.ones(8, dtype=np.float32) * 2.8

    # 1) Free-space high above table: completely untouched
    act_free = np.array([0.01, -0.01, -0.015, 0.05, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    out_free, g_free = apply_all_phase_cartesian_force_guardrail_22c(
        act_free,
        qpos_7=q0,
        jacobian_world_6x7=J,
        w6_tared=np.zeros(6),
        f_lead_n=0.1,
        tcp_pos=np.array([0.0, 0.0, 0.120]),
        aligned_insert_dir_world=ins,
        act_low=lo,
        act_high=hi,
        fsm_state_str="APPROACH_GRASP_IBVS",
        ibvs_dist_m=0.080,
        dls_ik_fn=damped_least_squares_ik_step,
    )
    assert np.allclose(out_free, act_free)
    assert not any(g_free.values())

    # 2) Near-table DESCEND_CLAMP with -12 mm slam + +3.8 N upward table reaction -> capped & relieved!
    act_slam = np.array([0.0, 0.0, -0.012, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    out_safe, g_safe = apply_all_phase_cartesian_force_guardrail_22c(
        act_slam,
        qpos_7=q0,
        jacobian_world_6x7=J,
        w6_tared=np.array([0.0, 0.0, 3.8, 0.0, 0.0, 0.0]),
        f_lead_n=3.8,
        tcp_pos=np.array([0.0, 0.0, 0.022]),
        aligned_insert_dir_world=ins,
        act_low=lo,
        act_high=hi,
        fsm_state_str="DESCEND_CLAMP",
        ibvs_dist_m=0.080,
        dls_ik_fn=damped_least_squares_ik_step,
    )
    dp_safe = J[:3, :] @ (out_safe[:7].astype(np.float64) - q0)
    assert g_safe["table_paced"] is True and g_safe["reaction_capped"] is True
    assert dp_safe[2] >= -0.00025  # prevented -12 mm table penetration!
    assert out_safe[7] == -1.0  # gripper clamp preserved!


def test_controller_10hz_live_refresh_sliding_windows_and_joint_audit() -> None:
    stream = [
        {
            "rgb_112_chw": np.full((3, 112, 112), 0.25, dtype=np.float32),
            "c24": np.zeros(24, dtype=np.float32),
            "prev_a8": np.zeros(8, dtype=np.float32),
            "a8": np.ones(8, dtype=np.float32) * 0.1,
            "w6_tared": np.array([-2.0, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "jammed": False,
        }
        for _ in range(16)
    ]
    win = build_sapien_sliding_acjepa_windows_22c([stream])
    assert win["rgb0"].shape[1:] == (3, 112, 112)
    assert win["hist_blc"].shape[1:] == (6, 32)
    assert win["acts_bhd"].shape[1:] == (4, 8)

    @dataclass
    class _DummyCfg:
        spiral_r_max_m: float = 0.012
        spiral_axial_preload_m: float = 0.0018
        spiral_frozen_preload_m: float = 0.0026
        bore_insert_step_m: float = 0.010

    class _DummyBaseCtrl:
        def __init__(self, use_feather_spiral: bool = True) -> None:
            self.cfg = _DummyCfg()
            self.use_feather_spiral = use_feather_spiral
            self.use_live_ibvs = True
            self.state = "GUARDED_CONTACT_SPIRAL"
            self._live_q = True

        def should_query_live_ibvs(self) -> bool:
            return self._live_q

        def reset(self) -> None:
            pass

        def compute_joint_command(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
            return np.zeros(8, dtype=np.float32), {
                "drop_in_latched": False,
                "fk_spiral_phi_frozen": False,
                "spiral_active": True,
                "fsm_state": self.state,
            }

    class _DummyLiveNet:
        USES_PROPRIO = False

        def __init__(self) -> None:
            self.calls = 0

        def predict_single(self, base_u8: np.ndarray, t0_u8: np.ndarray, wrist_u8: np.ndarray) -> np.ndarray:
            self.calls += 1
            return np.array([0.020, 0.002, -0.001, 0.0, 0.0, 0.0], dtype=np.float32)

    class _DummyPPO:
        def act(self, obs: np.ndarray) -> np.ndarray:
            return np.ones(8, dtype=np.float32) * 0.4

    rt: dict[str, Any] = {"cohort_size": 1, "spiral_episodes_started": 0, "force_arm_d_mode": True}
    SubCls = make_coupled_d3b_d4b_controller_subclass_22c(
        _DummyBaseCtrl, rt, dls_ik_fn=damped_least_squares_ik_step
    )
    live_net = wrap_live_ibvs_for_coupled_d3b_d4b_22c(_DummyLiveNet(), rt)
    ppo = wrap_residual_ppo_for_coupled_d3b_d4b_22c(_DummyPPO(), rt)
    assert ppo.act(np.zeros(173, dtype=np.float32)).shape == (8,)

    ctrl = SubCls(use_feather_spiral=True)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    assert ctrl.should_query_live_ibvs() is True
    _ = live_net.predict_single(img, img, img)
    assert live_net.calls == 1

    # Switch base live_q off (simulating locked spiral), verify 10 Hz D4b RGB refresh every 5 ticks without calling fn
    ctrl._live_q = False
    for k in range(5):
        ctrl.compute_joint_command(
            qpos_7=np.zeros(7),
            jacobian_world_6x7=np.eye(6, 7),
            noisy_w6=np.zeros(6),
            tcp_pos=np.array([0.1, 0.0, 0.15]),
            aligned_insert_dir_world=np.array([1.0, 0.0, 0.0]),
            act_low=-np.ones(8),
            act_high=np.ones(8),
        )
        if k < 3:
            assert ctrl.should_query_live_ibvs() is False
    assert ctrl.should_query_live_ibvs() is True
    _ = live_net.predict_single(img, img, img)
    assert live_net.calls == 1  # cached IBVS returned without extra DINOv2 forward!

    audit = audit_pre_vault_d3b_d4b_joint_gate_22c(
        {"sr_wilson95": {"k": 17}, "peak_forces_n": [7.5] * 22 + [12.7, 12.9]},
        {"sr_wilson95": {"k": 19}, "peak_forces_n": [3.2] * 22 + [4.3, 4.7]},
        {"sr_wilson95": {"k": 12}, "peak_forces_n": [8.5] * 22 + [15.1, 28.9]},
        {"sr_wilson95": {"k": 16}, "peak_forces_n": [3.4] * 22 + [4.5, 4.9]},
        latency_bench={"p50_le_5ms_redline_ok": True},
        acjepa_meta={"param_band_15m_25m_ok": True, "anti_collapse_8x_ok": True},
    )
    assert audit["pre_vault_joint_gate_pass"] is True
    assert audit["active24_p95_reduction_vs_v0216_pct"] > 60.0
    assert audit["holdout24_p95_reduction_vs_v0216_pct"] > 65.0
