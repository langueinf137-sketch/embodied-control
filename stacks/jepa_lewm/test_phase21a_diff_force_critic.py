"""Wave 0 CPU unit tests for Phase 21A Wave II (D3b) Differentiable Force Critic & Zero-Lag Hover Fusion."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase21a_diff_force_critic import (
    SPIRAL_WALL_PRELOAD_MAX_M_21B,
    USES_PRIVILEGED_BORE_POSE_21B,
    DifferentiableForceJammingCritic21B,
    ZeroLagHoverConsensusFilter21B,
    apply_zero_lag_hover_to_ibvs_output_21b,
    compute_force_capped_axial_preload_21b,
    project_residual_action_force_critic_21b,
    train_force_jamming_critic_21b,
)


def test_d3b_zero_lag_hover_eliminates_ramp_lag_and_damps_outlier_spikes() -> None:
    assert USES_PRIVILEGED_BORE_POSE_21B is False
    assert ZeroLagHoverConsensusFilter21B.USES_PROPRIO is False
    assert ZeroLagHoverConsensusFilter21B.USES_QVEL is False
    assert ZeroLagHoverConsensusFilter21B.USES_TCP_POS is False

    filt = ZeroLagHoverConsensusFilter21B()
    lags_mm: list[float] = []
    for k in range(5):
        true_dp = np.array([0.034 - 0.003 * k, 0.006 - 0.001 * k, -0.004 + 0.0005 * k, 0.0, 0.0, 0.0])
        est, diag = filt.update_visual_6d(true_dp, active_pre_contact=True)
        assert diag["in_hover_band"] == 1.0
        if k >= 2:
            lags_mm.append(float(np.linalg.norm(est[:3] - true_dp[:3])) * 1000.0)
    assert max(lags_mm) < 0.15

    true_next = np.array([0.019, 0.001, -0.0015, 0.0, 0.0, 0.0])
    spiked = true_next.copy()
    spiked[1] += 0.0090
    out_t, in_h, dwelled, was_spiked = apply_zero_lag_hover_to_ibvs_output_21b(
        torch.from_numpy(spiked.astype(np.float32)).unsqueeze(0),
        filt,
        active_pre_contact=True,
        dwell_ticks_used=0,
    )
    assert in_h is True and was_spiked is True and dwelled is True
    err_after = abs(float(out_t[0, 1].item()) - float(true_next[1]))
    assert err_after < 0.0050

    near_vec = np.array([0.008, 0.005, -0.003, 0.01, -0.01, 0.0], dtype=np.float64)
    passthrough, diag_pt = filt.update_visual_6d(near_vec, active_pre_contact=False)
    assert diag_pt["in_hover_band"] == 0.0
    assert np.allclose(passthrough, near_vec)


def test_d3b_differentiable_force_critic_projection_and_preload_cap() -> None:
    with pytest.raises(ValueError):
        guard_phase21_eval_seeds([9005], mode="train_p21a")

    device = torch.device("cpu")
    critic, meta = train_force_jamming_critic_21b(device=device, steps=140, batch_size=64, rng_seed=21032)
    assert meta["train_p21a_seed_guard"]["vault_locked_clean"] is True
    assert meta["final_loss"] < meta["init_loss"]
    assert DifferentiableForceJammingCritic21B.USES_PRIVILEGED_BORE_POSE is False

    s16 = np.zeros(16, dtype=np.float32)
    s16[6:9] = np.array([-8.0, 2.0, -1.5], dtype=np.float32)
    s16[12:15] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    s16[15] = float(np.linalg.norm(s16[6:9])) / 10.0
    a_bad = np.array([0.85, -0.35, 0.25, 0.60, -0.50, 0.20, 0.0, 0.0], dtype=np.float32)

    a_proj, p_diag = project_residual_action_force_critic_21b(critic, s16, a_bad, device=device, step_size=0.45)
    assert p_diag["projected"] == 1.0
    assert p_diag["cost_after"] < p_diag["cost_before"]
    assert float(a_proj[0]) < float(a_bad[0])

    p_low = compute_force_capped_axial_preload_21b(np.array([-2.0, 0, 0, 0, 0, 0]), np.array([1.0, 0.0, 0.0]))
    p_high = compute_force_capped_axial_preload_21b(np.array([-9.0, 0, 0, 0, 0, 0]), np.array([1.0, 0.0, 0.0]))
    assert math.isclose(p_low, SPIRAL_WALL_PRELOAD_MAX_M_21B, abs_tol=1e-9)
    assert 0.00070 <= p_high < 0.0012
    assert p_high <= SPIRAL_WALL_PRELOAD_MAX_M_21B
