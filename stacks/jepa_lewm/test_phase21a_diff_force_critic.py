"""Wave 0 CPU unit tests for Phase 21A Wave II (D3b-v6) Subspace Force Critic, Peg-Tip RCC Bore Seating & Hooks."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
import inspect
import math
import pathlib
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.phase21a_d3b_diff_force_eval import (
    _detect_spiral_enabled_21b,
    _is_wrappable_instance_method,
    make_d3b_v6_controller_subclass,
    wrap_live_ibvs_for_zero_lag_hover_21b,
    wrap_residual_ppo_for_force_critic_21b,
)
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase21a_diff_force_critic import (
    BORE_INSERT_STEP_M_21B,
    BORE_INSERT_STEP_MIN_M_21B,
    BORE_INSERT_STEP_STALL_M_21B,
    BORE_INSERT_STEP_UNWEDGE_M_21B,
    BORE_RCC_LEVER_ARM_M_21B,
    CRITIC_CONTACT_GATE_N_21B,
    SPIRAL_WALL_PRELOAD_MAX_M_21B,
    TRAIN_SEEDS_P21A_CRITIC256,
    TRAIN_SEEDS_P21A_SAPIEN10,
    USES_PRIVILEGED_BORE_POSE_21B,
    VAL_SEEDS_P21A_HOLDOUT24,
    DifferentiableForceJammingCritic21B,
    ZeroLagHoverConsensusFilter21B,
    apply_zero_lag_hover_to_ibvs_output_21b,
    audit_d3b_holdout_and_tail_force_21b,
    compute_adaptive_bore_insert_step_21b,
    compute_force_capped_axial_preload_21b,
    compute_rcc_bore_seating_admittance_21b,
    extract_arm_force_tail_stats_21b,
    harvest_real_physics_force_critic_dataset_21b,
    project_residual_action_force_critic_21b,
    train_force_jamming_critic_from_transitions_21b,
)


def test_d3b_v6_redline1_blocks_missing_physics_and_validates_seed_cohorts() -> None:
    assert USES_PRIVILEGED_BORE_POSE_21B is False
    assert VAL_SEEDS_P21A_HOLDOUT24 == tuple(range(7824, 7848))
    assert TRAIN_SEEDS_P21A_CRITIC256 == tuple(range(20000, 20256))
    assert TRAIN_SEEDS_P21A_SAPIEN10 == tuple(range(20000, 20010))

    g_train = guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_CRITIC256, mode="train_p21a")
    g_sap10 = guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_SAPIEN10, mode="train_p21a")
    g_hold = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    assert g_train["vault_locked_clean"] is True
    assert g_sap10["vault_locked_clean"] is True
    assert g_hold["vault_locked_clean"] is True

    with pytest.raises(RuntimeError, match="Red-Line 1"):
        harvest_real_physics_force_critic_dataset_21b(None)


def test_d3b_v6_subspace_masked_critic_preserves_gentle_spiral_and_gripper_channels() -> None:
    filt = ZeroLagHoverConsensusFilter21B()
    assert filt.USES_PROPRIO is False
    for k in range(4):
        true_dp = np.array([0.032 - 0.003 * k, 0.005 - 0.001 * k, -0.003 + 0.0005 * k, 0.0, 0.0, 0.0])
        est, diag = filt.update_visual_6d(true_dp, active_pre_contact=True)
        assert diag["in_hover_band"] == 1.0
    assert float(np.linalg.norm(est[:3] - true_dp[:3])) * 1000.0 < 0.15

    spiked = np.array([0.019, 0.010, -0.0015, 0.0, 0.0, 0.0], dtype=np.float32)
    out_t, in_h, dwelled, was_spiked = apply_zero_lag_hover_to_ibvs_output_21b(
        torch.from_numpy(spiked).unsqueeze(0), filt, active_pre_contact=True, dwell_ticks_used=0
    )
    assert in_h and dwelled and was_spiked
    assert float(out_t[0, 1].item()) < 0.006

    s_fix = np.zeros((64, 16), dtype=np.float32)
    a_fix = np.linspace(-0.9, 0.9, 64 * 8, dtype=np.float32).reshape(64, 8)
    s_fix[:, 6] = -7.8
    s_fix[:, 12] = 1.0
    s_fix[:, 15] = 0.78
    f_fix = np.clip(6.2 + 4.6 * a_fix[:, 0] + 1.8 * a_fix[:, 6], 0.5, 14.0).astype(np.float32)
    j_fix = (f_fix > 6.0).astype(np.float32)

    device = torch.device("cpu")
    critic, meta = train_force_jamming_critic_from_transitions_21b(
        {"state_16d": s_fix, "action_8d": a_fix, "target_force_n": f_fix, "target_jam": j_fix},
        device=device,
        steps=110,
        batch_size=32,
    )
    assert meta["synthetic_transitions"] == 0
    assert meta["final_loss"] < meta["init_loss"]
    assert DifferentiableForceJammingCritic21B.USES_PRIVILEGED_BORE_POSE is False

    # 1) Low/normal feather-spiral contact (< 4.2 N, e.g. 3.69 N on Holdout24 seed 7845) MUST stay 100% unperturbed
    s_gentle = s_fix[0].copy()
    s_gentle[6:9] = np.array([-3.69, 0.0, 0.0], dtype=np.float32)
    a_orig = np.array([0.85, 0.35, -0.25, 0.2, -0.2, 0.1, 0.44, -0.88], dtype=np.float32)
    a_gentle, d_gentle = project_residual_action_force_critic_21b(critic, s_gentle, a_orig, device=device)
    assert d_gentle["projected"] == 0.0
    assert np.allclose(a_gentle, a_orig)
    assert CRITIC_CONTACT_GATE_N_21B >= 4.0

    # 2) High contact force (-7.8 N) relieves axial push a[0], while spiral/gripper channels a[6:8] remain bit-exact
    a_proj, p_diag = project_residual_action_force_critic_21b(critic, s_fix[0], a_orig, device=device)
    assert p_diag["projected"] == 1.0
    assert p_diag["cost_after"] < p_diag["cost_before"]
    assert float(a_proj[0]) < float(a_orig[0])
    assert math.isclose(float(a_proj[6]), float(a_orig[6]), abs_tol=1e-7)
    assert math.isclose(float(a_proj[7]), float(a_orig[7]), abs_tol=1e-7)

    p_low = compute_force_capped_axial_preload_21b(np.array([-2.0, 0, 0, 0, 0, 0]), np.array([1.0, 0.0, 0.0]))
    p_high = compute_force_capped_axial_preload_21b(np.array([-9.0, 0, 0, 0, 0, 0]), np.array([1.0, 0.0, 0.0]))
    assert math.isclose(p_low, SPIRAL_WALL_PRELOAD_MAX_M_21B, abs_tol=1e-9)
    assert p_high < 0.0012


def test_d3b_v6_peg_tip_rcc_bore_seating_and_empirical_force_tail_extraction() -> None:
    ins = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Free slide vs drag throttle vs stall relax vs periodic unwedge relief
    assert math.isclose(
        compute_adaptive_bore_insert_step_21b(np.array([-1.5, 0, 0, 0, 0, 0]), ins, stall_ticks=0),
        BORE_INSERT_STEP_M_21B,
    )
    drag_step = compute_adaptive_bore_insert_step_21b(np.array([-6.5, 0, 0, 0, 0, 0]), ins, stall_ticks=0)
    assert BORE_INSERT_STEP_MIN_M_21B < drag_step < BORE_INSERT_STEP_M_21B
    assert math.isclose(
        compute_adaptive_bore_insert_step_21b(np.array([-7.0, 0, 0, 0, 0, 0]), ins, stall_ticks=2),
        BORE_INSERT_STEP_STALL_M_21B,
    )
    assert math.isclose(
        compute_adaptive_bore_insert_step_21b(np.array([-7.0, 0, 0, 0, 0, 0]), ins, stall_ticks=4),
        BORE_INSERT_STEP_UNWEDGE_M_21B,
    )

    # Peg-tip RCC decoupling: dp_tcp + dr x r_rcc MUST equal pure lateral tip compliance dp_tip!
    w_wedge = np.array([-6.2, 2.8, 0.0, 0.0, 0.35, 0.0], dtype=np.float64)
    p0 = np.array([0.1000, 0.0, 0.150], dtype=np.float64)
    p1 = np.array([0.1001, 0.0, 0.150], dtype=np.float64)
    dp_tcp0, dr0, st0 = compute_rcc_bore_seating_admittance_21b(
        w_wedge, ins, tcp_pos=p1, prev_bore_tcp_pos=p0, stall_ticks=0
    )
    assert st0 is True
    r_rcc_w = BORE_RCC_LEVER_ARM_M_21B * ins
    dp_tip_actual = dp_tcp0 + np.cross(dr0, r_rcc_w)
    assert abs(float(dp_tip_actual[0])) < 1e-9
    assert float(dp_tip_actual[1]) > 0.0005  # yields along +Y lateral contact force
    assert abs(float(dp_tip_actual[2])) < 1e-9  # zero parasitic Z tip swing despite Y rotation!

    # Empirical P95/max extraction from real `peak_forces_n` and `per_seed_diagnostics`
    stats_pf = extract_arm_force_tail_stats_21b({"peak_forces_n": [4.0] * 20 + [12.0] * 4})
    assert math.isclose(stats_pf["max_n"], 12.0, abs_tol=1e-6)
    assert math.isclose(stats_pf["p95_n"], 12.0, abs_tol=1e-6)

    stats_diag = extract_arm_force_tail_stats_21b(
        {"per_seed_diagnostics": [{"peak_force_n": 5.0}] * 22 + [{"peak_force_n": 11.5}] * 2}
    )
    assert math.isclose(stats_diag["max_n"], 11.5, abs_tol=1e-6)

    aud = audit_d3b_holdout_and_tail_force_21b(
        {"sr_wilson95": {"k": 15}, "peak_forces_n": [7.5] * 22 + [11.9, 12.5]},
        {"sr_wilson95": {"k": 16}, "peak_forces_n": [7.4] * 22 + [11.6, 12.5]},
        {"sr_wilson95": {"k": 13}, "peak_forces_n": [8.2] * 22 + [13.5, 15.0]},
        {"sr_wilson95": {"k": 13}, "peak_forces_n": [8.1] * 22 + [13.2, 14.2]},
    )
    assert aud["holdout_no_cliff_pass"] is True
    assert aud["tail_force_non_inferior_pass"] is True


def test_d3b_v6_controller_state_introspection_enables_spiral_preload_and_rcc_ik() -> None:
    """Regression guard for PR #50: `self.state` + `info['spiral_active']` must drive 16mm spiral & preload cap."""

    class _FakeState(str, Enum):
        GUARDED_CONTACT_SPIRAL = "GUARDED_CONTACT_SPIRAL"
        DROP_IN_INSERT = "DROP_IN_INSERT"

    @dataclass
    class _FakeCfg:
        spiral_axial_preload_m: float = 0.0018
        spiral_r_max_m: float = 0.0120
        bore_insert_step_m: float = 0.0100

    class _FakeFeatherController:
        def __init__(self, cfg: _FakeCfg | None = None, *, use_feather_spiral: bool = True) -> None:
            self.cfg = cfg or _FakeCfg()
            self.use_feather_spiral = use_feather_spiral
            self.state = _FakeState.GUARDED_CONTACT_SPIRAL
            self.next_spiral_active = True
            self.next_latched = False

        def reset(self) -> None:
            self.state = _FakeState.GUARDED_CONTACT_SPIRAL

        def compute_joint_command(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
            return np.zeros(8, dtype=np.float32), {
                "fsm_state": self.state.value,
                "spiral_active": self.next_spiral_active,
                "fk_spiral_phi_frozen": False,
                "drop_in_latched": self.next_latched,
            }

    ik_kwargs_seen: list[dict[str, Any]] = []

    def _fake_dls_ik(J: np.ndarray, dp: np.ndarray, dr: np.ndarray, **kw: Any) -> np.ndarray:
        ik_kwargs_seen.append(kw)
        return np.full(7, 0.005, dtype=np.float32)

    rt: dict[str, Any] = {
        "force_critic": object(),
        "ppo_called_this_step": False,
        "max_commanded_preload_mm": 0.0,
        "max_spiral_r_max_mm": 12.0,
        "preload_throttled_ticks": 0,
        "bore_step_throttled_ticks": 0,
        "bore_rcc_admittance_ticks": 0,
        "bore_unwedge_dither_ticks": 0,
        "harvest_sapien_transitions": True,
        "sapien_harvest_rows": [],
    }
    SubCls = make_d3b_v6_controller_subclass(_FakeFeatherController, rt, dls_ik_fn=_fake_dls_ik)
    ctrl_no_sp = SubCls(use_feather_spiral=False)
    assert _detect_spiral_enabled_21b(ctrl_no_sp) is False

    ctrl = SubCls(use_feather_spiral=True)
    assert _detect_spiral_enabled_21b(ctrl) is True

    ins = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    J = np.eye(6, 7, dtype=np.float64)
    lo = -np.ones(8, dtype=np.float32)
    hi = np.ones(8, dtype=np.float32)

    for step_i in range(62):
        rt["ppo_called_this_step"] = True
        rt["last_ppo_action_8"] = np.array([0.3, -0.1, 0.1, 0, 0, 0, 0, 0], dtype=np.float32)
        ctrl.compute_joint_command(
            aligned_insert_dir_world=ins,
            noisy_w6=np.array([-7.2, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            tcp_pos=np.array([0.10 + 0.0001 * step_i, 0.0, 0.15]),
            jacobian_world_6x7=J,
            act_low=lo,
            act_high=hi,
        )

    assert rt["max_spiral_r_max_mm"] > 15.9
    assert 0.80 <= rt["max_commanded_preload_mm"] <= 1.80
    assert rt["preload_throttled_ticks"] > 0
    assert len(rt["sapien_harvest_rows"]) >= 50
    assert any(float(np.linalg.norm(r[1])) > 0.1 for r in rt["sapien_harvest_rows"])

    # Switch to DROP_IN_INSERT and verify bounded DLS IK + adaptive bore step throttling engage
    ctrl.state = _FakeState.DROP_IN_INSERT
    ctrl.next_spiral_active = False
    ctrl.next_latched = True
    for k in range(3):
        act_b, _ = ctrl.compute_joint_command(
            aligned_insert_dir_world=ins,
            noisy_w6=np.array([-6.8, 3.0, 0.0, 0.0, 0.25, 0.0], dtype=np.float32),
            tcp_pos=np.array([0.1100 + 0.00005 * k, 0.0, 0.15]),
            jacobian_world_6x7=J,
            act_low=lo,
            act_high=hi,
        )
    assert rt["bore_rcc_admittance_ticks"] >= 2
    assert rt["bore_step_throttled_ticks"] >= 1
    assert ik_kwargs_seen and ik_kwargs_seen[-1]["max_dq_rad"] == 0.020
    assert float(np.linalg.norm(act_b[:7])) > 0.0


def test_d3b_v5_wrappers_exclude_nn_module_submodules_like_actor_net_and_project_actions() -> None:
    """Regression guard for PR #45: `actor_net` / `predict_*` child nn.Modules must NEVER be overwritten."""

    class _MockResidualPPOWithSubmodules(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.actor_net = nn.Sequential(nn.Linear(173, 32), nn.SiLU(), nn.Linear(32, 8))
            self.act_head = nn.Linear(8, 8)
            self.predict_head = nn.Linear(8, 8)
            self.critic_net = nn.Linear(173, 1)
            self.act_log_std = nn.Parameter(torch.zeros(8))
            self.register_buffer("act_obs_mean", torch.zeros(173))

        def forward(self, obs_b173: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            raw_mu = torch.zeros((obs_b173.shape[0], 8), dtype=obs_b173.dtype, device=obs_b173.device)
            raw_mu[:, 0] = 1.5
            val = self.critic_net(obs_b173)
            return raw_mu, val

        def act(self, obs_173: np.ndarray, deterministic: bool = True) -> np.ndarray:
            t = torch.from_numpy(np.asarray(obs_173, dtype=np.float32)).reshape(1, 173)
            mu, _ = self.forward(t)
            return mu.detach().cpu().numpy().reshape(8)

        def predict_single(self, obs_173: np.ndarray) -> np.ndarray:
            return self.act(obs_173, deterministic=True)

    class _MockLiveIBVSWithSubmodules(nn.Module):
        USES_PROPRIO = False

        def __init__(self) -> None:
            super().__init__()
            self.predict_proj = nn.Linear(16, 6)
            self.infer_head = nn.Linear(6, 6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.infer_head(self.predict_proj(x))

        def predict_single_with_kps(self) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0.024, 0.004, -0.002, 0.0, 0.0, 0.0], dtype=np.float64), np.zeros(32, dtype=np.float32)

    s_fix = np.zeros((64, 16), dtype=np.float32)
    a_fix = np.linspace(-0.9, 0.9, 64 * 8, dtype=np.float32).reshape(64, 8)
    s_fix[:, 6] = -8.0
    s_fix[:, 12] = 1.0
    s_fix[:, 15] = 0.80
    f_fix = np.clip(6.5 + 4.8 * a_fix[:, 0], 0.5, 14.0).astype(np.float32)
    j_fix = (f_fix > 6.2).astype(np.float32)
    device = torch.device("cpu")
    critic, _ = train_force_jamming_critic_from_transitions_21b(
        {"state_16d": s_fix, "action_8d": a_fix, "target_force_n": f_fix, "target_jam": j_fix},
        device=device,
        steps=90,
        batch_size=32,
    )

    ppo_raw = _MockResidualPPOWithSubmodules()
    orig_actor_net = ppo_raw.actor_net
    orig_act_head = ppo_raw.act_head
    orig_predict_head = ppo_raw.predict_head

    for forbidden_sub in ("actor_net", "act_head", "predict_head", "critic_net", "act_log_std", "act_obs_mean"):
        assert _is_wrappable_instance_method(ppo_raw, forbidden_sub) is False
    for allowed_m in ("forward", "act", "predict_single"):
        assert _is_wrappable_instance_method(ppo_raw, allowed_m) is True

    rt_state: dict[str, Any] = {
        "phi_frozen": False,
        "drop_in_latched": False,
        "spiral_active": True,
        "spiral_contact_active": True,
        "ppo_scaled_this_step": False,
        "ppo_called_this_step": False,
        "in_ppo_wrap": False,
        "in_live_wrap": False,
        "hover_filter": None,
        "force_critic": critic,
        "critic_device": device,
        "last_ibvs_6d": np.zeros(6, dtype=np.float32),
        "last_noisy_w6": np.array([-8.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "critic_calls_evaluated": 0,
        "critic_gradient_projections": 0,
        "live_ibvs_calls_intercepted": 0,
        "total_hover_frames_fused": 0,
        "total_hover_spikes_damped": 0,
        "total_hover_dwell_ticks": 0,
        "episode_dwell_ticks": 0,
    }

    wrapped_tup = wrap_residual_ppo_for_force_critic_21b((ppo_raw, {"norm": "ok"}), rt_state)
    assert isinstance(wrapped_tup, tuple) and len(wrapped_tup) == 2 and wrapped_tup[1] == {"norm": "ok"}
    wrapped_ppo = wrapped_tup[0]

    assert wrapped_ppo.actor_net is orig_actor_net and isinstance(wrapped_ppo.actor_net, nn.Module)
    assert wrapped_ppo.act_head is orig_act_head and isinstance(wrapped_ppo.act_head, nn.Module)
    assert wrapped_ppo.predict_head is orig_predict_head and isinstance(wrapped_ppo.predict_head, nn.Module)
    wrapped_ppo = wrapped_ppo.to(device).eval()
    wrapped_ppo.load_state_dict(wrapped_ppo.state_dict())

    obs_np = np.zeros(173, dtype=np.float32)
    act_out = wrapped_ppo.act(obs_np)
    assert act_out.shape == (8,)
    assert float(act_out[0]) < 0.825
    assert rt_state["critic_calls_evaluated"] == 1
    assert rt_state["critic_gradient_projections"] == 1
    assert rt_state["ppo_called_this_step"] is True

    obs_t = torch.zeros((1, 173), dtype=torch.float32)
    raw_val_ref = wrapped_ppo.critic_net(obs_t).detach().clone()
    mu_t, val_t = wrapped_ppo(obs_t)
    assert mu_t.shape == (1, 8) and float(mu_t[0, 0].item()) < 0.825
    assert torch.allclose(val_t, raw_val_ref, atol=1e-7)
    assert rt_state["critic_calls_evaluated"] == 2

    rt_state["drop_in_latched"] = True
    act_latched = wrapped_ppo.predict_single(obs_np)
    assert np.allclose(act_latched, 0.0)
    mu_lat, val_lat = wrapped_ppo(obs_t)
    assert torch.allclose(mu_lat, torch.zeros_like(mu_lat))
    assert torch.allclose(val_lat, raw_val_ref, atol=1e-7)

    live_mod = _MockLiveIBVSWithSubmodules()
    orig_pred_proj = live_mod.predict_proj
    wrapped_live = wrap_live_ibvs_for_zero_lag_hover_21b(live_mod, rt_state)
    assert wrapped_live.predict_proj is orig_pred_proj and isinstance(wrapped_live.predict_proj, nn.Module)
    wrapped_live.load_state_dict(wrapped_live.state_dict())
    p6, kps = wrapped_live.predict_single_with_kps()
    assert p6.shape == (6,) and kps.shape == (32,)
    assert rt_state["live_ibvs_calls_intercepted"] == 1


def test_d3b_v6_mounts_real_repo_phase18a_ppo_and_phase19a_live_ibvs_and_controller() -> None:
    """In full repo checkout (Wave 0 CI), mount real `PegIBVSResidualPPO18A`, `LivePegToHoleIBVS19A`, & controller."""
    p18_path = pathlib.Path("stacks/jepa_lewm/phase18a_peg_ibvs_spiral_rl.py")
    p19_path = pathlib.Path("stacks/jepa_lewm/phase19a_live_peg_ibvs.py")
    w2a_path = pathlib.Path("scripts/phase20_wave2a_peg_blind_eval.py")
    if not (p18_path.is_file() and p19_path.is_file() and w2a_path.is_file()):
        return

    from stacks.jepa_lewm.phase14a_peg_expert import damped_least_squares_ik_step
    from stacks.jepa_lewm.phase18a_peg_ibvs_spiral_rl import IBVSForceFSMState18A, build_peg_ibvs_residual_ppo_18a
    from stacks.jepa_lewm.phase19a_live_peg_ibvs import (
        FeatherSpiralConfig19A,
        FeatherSpiralIBVSController19A,
        build_live_peg_to_hole_ibvs_19a,
    )

    rt_state: dict[str, Any] = {"in_ppo_wrap": False, "in_live_wrap": False}
    real_ppo_ret = build_peg_ibvs_residual_ppo_18a()
    wrapped_ret = wrap_residual_ppo_for_force_critic_21b(real_ppo_ret, rt_state)
    real_ppo = wrapped_ret[0] if isinstance(wrapped_ret, tuple) else wrapped_ret
    assert isinstance(real_ppo, nn.Module)
    for sub_name, sub_mod in real_ppo._modules.items():
        if sub_mod is not None:
            assert isinstance(sub_mod, nn.Module), f"Submodule {sub_name} corrupted!"
            assert isinstance(getattr(real_ppo, sub_name), nn.Module)
    real_ppo = real_ppo.to(torch.device("cpu")).eval()
    real_ppo.load_state_dict(real_ppo.state_dict())

    real_live = wrap_live_ibvs_for_zero_lag_hover_21b(build_live_peg_to_hole_ibvs_19a(dino_dim=384), rt_state)
    assert isinstance(real_live, nn.Module)
    real_live = real_live.to(torch.device("cpu")).eval()
    real_live.load_state_dict(real_live.state_dict())

    CtrlCls = make_d3b_v6_controller_subclass(
        FeatherSpiralIBVSController19A, rt_state, dls_ik_fn=damped_least_squares_ik_step
    )
    ctrl = CtrlCls(cfg=FeatherSpiralConfig19A(), use_live_ibvs=True, use_feather_spiral=True)
    ctrl._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)
    ins_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p0 = np.array([0.0, 0.0, 0.15], dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    J = np.eye(6, 7, dtype=np.float64)
    lo = -np.ones(8, dtype=np.float32) * 3.0
    hi = np.ones(8, dtype=np.float32) * 3.0
    for _ in range(ctrl.cfg.fk_stall_window_ticks + 45):
        _, inf = ctrl.compute_joint_command(
            pred_grasp_4d=np.zeros(4, dtype=np.float32),
            pred_grasp_rot_3d=np.zeros(3),
            pred_hole_6d=np.zeros(6, dtype=np.float32),
            aligned_insert_dir_world=ins_dir,
            proprio_18d=np.zeros(18, dtype=np.float32),
            qpos_7=np.zeros(7),
            tcp_pos=p0,
            tcp_quat_wxyz=q_id,
            jacobian_world_6x7=J,
            noisy_w6=np.zeros(6, dtype=np.float32),
            act_low=lo,
            act_high=hi,
        )
    assert inf["spiral_active"] is True
    assert ctrl.cfg.spiral_r_max_m > 0.0135

    lifecycle_methods = {
        "to",
        "load_state_dict",
        "state_dict",
        "eval",
        "train",
        "parameters",
        "named_parameters",
        "cpu",
        "cuda",
        "requires_grad_",
    }
    w2a_tree = ast.parse(w2a_path.read_text(encoding="utf-8"))
    for node in ast.walk(w2a_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            var_name = node.func.value.id
            m_attr = node.func.attr
            if var_name == "res_ppo" and m_attr not in lifecycle_methods:
                assert hasattr(real_ppo, m_attr), f"Missing {m_attr} on PegIBVSResidualPPO18A"
                assert inspect.isfunction(getattr(real_ppo, m_attr)), f"res_ppo.{m_attr} was NOT wrapped!"
            elif var_name == "live_net" and m_attr not in lifecycle_methods:
                assert hasattr(real_live, m_attr), f"Missing {m_attr} on LivePegToHoleIBVS19A"
                assert inspect.isfunction(getattr(real_live, m_attr)), f"live_net.{m_attr} was NOT wrapped!"
