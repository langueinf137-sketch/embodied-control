"""Wave 0 CPU unit tests for Phase 21A Wave II (D3b-v5) Real-Physics Force Critic, Submodule-Safe Hooks & Holdout."""

from __future__ import annotations

import ast
import inspect
import math
import pathlib
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.phase21a_d3b_diff_force_eval import (
    _is_wrappable_instance_method,
    wrap_live_ibvs_for_zero_lag_hover_21b,
    wrap_residual_ppo_for_force_critic_21b,
)
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase21a_diff_force_critic import (
    SPIRAL_WALL_PRELOAD_MAX_M_21B,
    TRAIN_SEEDS_P21A_CRITIC256,
    USES_PRIVILEGED_BORE_POSE_21B,
    VAL_SEEDS_P21A_HOLDOUT24,
    DifferentiableForceJammingCritic21B,
    ZeroLagHoverConsensusFilter21B,
    apply_zero_lag_hover_to_ibvs_output_21b,
    audit_d3b_holdout_and_tail_force_21b,
    compute_force_capped_axial_preload_21b,
    harvest_real_physics_force_critic_dataset_21b,
    project_residual_action_force_critic_21b,
    train_force_jamming_critic_from_transitions_21b,
)


def test_d3b_v3_redline1_blocks_missing_physics_and_validates_seed_cohorts() -> None:
    assert USES_PRIVILEGED_BORE_POSE_21B is False
    assert VAL_SEEDS_P21A_HOLDOUT24 == tuple(range(7824, 7848))
    assert TRAIN_SEEDS_P21A_CRITIC256 == tuple(range(20000, 20256))

    g_train = guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_CRITIC256, mode="train_p21a")
    g_hold = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    assert g_train["vault_locked_clean"] is True
    assert g_hold["vault_locked_clean"] is True

    # Red-Line 1: Calling harvester without real MuJoCo/SAPIEN engine MUST fail loudly (zero synthetic fallback!)
    with pytest.raises(RuntimeError, match="Red-Line 1"):
        harvest_real_physics_force_critic_dataset_21b(None)


def test_d3b_v3_zero_lag_hover_and_critic_gradient_projection() -> None:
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

    # Unit-test Critic training & directional relief on a deterministic 64-row fixture
    s_fix = np.zeros((64, 16), dtype=np.float32)
    a_fix = np.linspace(-0.9, 0.9, 64 * 8, dtype=np.float32).reshape(64, 8)
    s_fix[:, 6] = -7.5
    s_fix[:, 12] = 1.0
    s_fix[:, 15] = 0.75
    f_fix = np.clip(6.0 + 4.5 * a_fix[:, 0], 0.5, 14.0).astype(np.float32)
    j_fix = (f_fix > 6.2).astype(np.float32)

    device = torch.device("cpu")
    critic, meta = train_force_jamming_critic_from_transitions_21b(
        {"state_16d": s_fix, "action_8d": a_fix, "target_force_n": f_fix, "target_jam": j_fix},
        device=device,
        steps=100,
        batch_size=32,
    )
    assert meta["synthetic_transitions"] == 0
    assert meta["final_loss"] < meta["init_loss"]
    assert DifferentiableForceJammingCritic21B.USES_PRIVILEGED_BORE_POSE is False

    a_bad = np.array([0.85, 0.1, -0.1, 0.2, -0.2, 0.1, 0.0, 0.0], dtype=np.float32)
    a_proj, p_diag = project_residual_action_force_critic_21b(critic, s_fix[0], a_bad, device=device, step_size=0.45)
    assert p_diag["projected"] == 1.0
    assert p_diag["cost_after"] < p_diag["cost_before"]
    assert float(a_proj[0]) < float(a_bad[0])

    p_low = compute_force_capped_axial_preload_21b(np.array([-2.0, 0, 0, 0, 0, 0]), np.array([1.0, 0.0, 0.0]))
    p_high = compute_force_capped_axial_preload_21b(np.array([-9.0, 0, 0, 0, 0, 0]), np.array([1.0, 0.0, 0.0]))
    assert math.isclose(p_low, SPIRAL_WALL_PRELOAD_MAX_M_21B, abs_tol=1e-9)
    assert p_high < 0.0012

    aud = audit_d3b_holdout_and_tail_force_21b(
        {"sr_wilson95": {"k": 10}, "per_seed": [{"peak_force_n": 7.6}] * 24},
        {"sr_wilson95": {"k": 13}, "per_seed": [{"peak_force_n": 6.8}] * 24},
        {"sr_wilson95": {"k": 11}, "per_seed": [{"peak_force_n": 7.8}] * 24},
        {"sr_wilson95": {"k": 12}, "per_seed": [{"peak_force_n": 7.0}] * 24},
    )
    assert aud["holdout_no_cliff_pass"] is True
    assert aud["tail_force_non_inferior_pass"] is True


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
            # Force deterministic positive action[0] (+1.5) to verify pre-latch scaling & critic relief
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

    # Train a quick CPU critic that penalizes positive action[0] under -8N opposing contact force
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
        "ppo_scaled_this_step": False,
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

    # Registered submodules & state_dict roundtrip MUST remain 100% intact
    assert wrapped_ppo.actor_net is orig_actor_net and isinstance(wrapped_ppo.actor_net, nn.Module)
    assert wrapped_ppo.act_head is orig_act_head and isinstance(wrapped_ppo.act_head, nn.Module)
    assert wrapped_ppo.predict_head is orig_predict_head and isinstance(wrapped_ppo.predict_head, nn.Module)
    wrapped_ppo = wrapped_ppo.to(device).eval()
    wrapped_ppo.load_state_dict(wrapped_ppo.state_dict())

    obs_np = np.zeros(173, dtype=np.float32)
    act_out = wrapped_ppo.act(obs_np)
    assert act_out.shape == (8,)
    # Pre-latch 0.55 * 1.5 = 0.825, then projected downward by force critic
    assert float(act_out[0]) < 0.825
    assert rt_state["critic_calls_evaluated"] == 1
    assert rt_state["critic_gradient_projections"] == 1

    # Tuple (mu_8d, value_1d) from forward(): value_1d must NOT be scaled or corrupted!
    obs_t = torch.zeros((1, 173), dtype=torch.float32)
    raw_val_ref = wrapped_ppo.critic_net(obs_t).detach().clone()
    mu_t, val_t = wrapped_ppo(obs_t)
    assert mu_t.shape == (1, 8) and float(mu_t[0, 0].item()) < 0.825
    assert torch.allclose(val_t, raw_val_ref, atol=1e-7)
    assert rt_state["critic_calls_evaluated"] == 2

    # Post-latch must strictly zero out 8D residual RL action while preserving 1D value
    rt_state["drop_in_latched"] = True
    act_latched = wrapped_ppo.predict_single(obs_np)
    assert np.allclose(act_latched, 0.0)
    mu_lat, val_lat = wrapped_ppo(obs_t)
    assert torch.allclose(mu_lat, torch.zeros_like(mu_lat))
    assert torch.allclose(val_lat, raw_val_ref, atol=1e-7)

    # Live IBVS wrapper must likewise leave child nn.Modules `predict_proj` / `infer_head` untouched
    live_mod = _MockLiveIBVSWithSubmodules()
    orig_pred_proj = live_mod.predict_proj
    wrapped_live = wrap_live_ibvs_for_zero_lag_hover_21b(live_mod, rt_state)
    assert wrapped_live.predict_proj is orig_pred_proj and isinstance(wrapped_live.predict_proj, nn.Module)
    wrapped_live.load_state_dict(wrapped_live.state_dict())
    p6, kps = wrapped_live.predict_single_with_kps()
    assert p6.shape == (6,) and kps.shape == (32,)
    assert rt_state["live_ibvs_calls_intercepted"] == 1


def test_d3b_v5_mounts_real_repo_phase18a_ppo_and_phase19a_live_ibvs() -> None:
    """In full repo checkout (Wave 0 CI), mount real `PegIBVSResidualPPO18A` & `LivePegToHoleIBVS19A`."""
    p18_path = pathlib.Path("stacks/jepa_lewm/phase18a_peg_ibvs_spiral_rl.py")
    p19_path = pathlib.Path("stacks/jepa_lewm/phase19a_live_peg_ibvs.py")
    w2a_path = pathlib.Path("scripts/phase20_wave2a_peg_blind_eval.py")
    if not (p18_path.is_file() and p19_path.is_file() and w2a_path.is_file()):
        return

    from stacks.jepa_lewm.phase18a_peg_ibvs_spiral_rl import build_peg_ibvs_residual_ppo_18a
    from stacks.jepa_lewm.phase19a_live_peg_ibvs import build_live_peg_to_hole_ibvs_19a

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

    # Verify every inference call made on `res_ppo` and `live_net` inside w2a._run_in_ms3_venv is wrapped
    lifecycle_methods = {
        "to", "load_state_dict", "state_dict", "eval", "train",
        "parameters", "named_parameters", "cpu", "cuda", "requires_grad_",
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
