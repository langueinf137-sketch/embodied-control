"""Wave 0 CPU unit tests for Phase 21A Wave II (D3b-v3) Real-Physics Force Critic & Holdout-Val."""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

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
