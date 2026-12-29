"""Wave 0 CPU unit tests for Phase 22 Wave II (D4b-v5) Frozen H=4 FP16 Spinal + History AC-JEPA."""

from __future__ import annotations

import pytest
import torch

from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    VisuoWrenchACJEPAConfig22,
    VisuoWrenchVisualEncoder22,
)
from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
    CONTACT_HISTORY_WINDOW_L_22B,
    LATENT_ROLLOUT_HORIZON_H_22B,
    VAL_SEEDS_P21A_HOLDOUT24,
    VAL_SEEDS_P21B_HOLDOUT16,
    WAVE1_TOTAL_BOUNDARY_COUNT,
    HistoryRolloutDualGuardrailMapper22B,
    HistoryRolloutVisuoWrenchACJEPA22B,
    JointBoundaryTrainConfig22B,
    assert_real_physics_engine_for_d4b,
    project_multistep_hazard_action_22b,
    summarize_closed_loop_guardrail_cohort_22b,
)


def test_d4b_v5_redline1_no_synthetic_mocks_and_redline2_holdout_guards() -> None:
    assert WAVE1_TOTAL_BOUNDARY_COUNT == 580
    assert 4 <= CONTACT_HISTORY_WINDOW_L_22B <= 8
    assert 3 <= LATENT_ROLLOUT_HORIZON_H_22B <= 5
    assert VisuoWrenchVisualEncoder22.USES_PROPRIO is False
    assert HistoryRolloutVisuoWrenchACJEPA22B.USES_PROPRIO_IN_VISION is False

    ga_hld = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    gb_hld = guard_phase21_eval_seeds(VAL_SEEDS_P21B_HOLDOUT16, mode="val_b")
    assert ga_hld["vault_locked_clean"] is True
    assert gb_hld["vault_locked_clean"] is True

    with pytest.raises(RuntimeError, match="Red-Line 1"):
        assert_real_physics_engine_for_d4b(None)


def test_d4b_v5_redline4_frozen_h4_spinal_fast_loop_parity_and_param_band() -> None:
    torch.manual_seed(2205)
    mcfg = VisuoWrenchACJEPAConfig22()
    tcfg = JointBoundaryTrainConfig22B()
    model = HistoryRolloutVisuoWrenchACJEPA22B(mcfg, tcfg)
    tot_before = model.count_total_parameters()
    assert TARGET_PARAM_MIN_P22 <= tot_before <= TARGET_PARAM_MAX_P22

    bsz = 4
    rgb0 = torch.rand(bsz, 3, mcfg.img_size, mcfg.img_size)
    hist = torch.randn(bsz, tcfg.history_len_l, mcfg.contact_in_dim + mcfg.action_dim)
    acts = torch.randn(bsz, tcfg.rollout_horizon_h, mcfg.action_dim).clamp(-1.0, 1.0)

    z_vis0 = model.online_vis(rgb0)
    out = model.forward_multistep_rollout(z_vis0, hist, acts, predict_vis=True)
    assert out["wrench_hat_seq_bh6"].shape == (bsz, tcfg.rollout_horizon_h, 6)
    assert out["hazard_logit_seq_bh"].shape == (bsz, tcfg.rollout_horizon_h)
    assert out["z_vis_next_seq_bhd"].shape == (bsz, tcfg.rollout_horizon_h, mcfg.vis_latent_dim)

    model.eval()
    mapper = HistoryRolloutDualGuardrailMapper22B(model, force_limit_n=1.6)
    mapper.update_slow_visual_guardrail_10hz(rgb0[:1])
    h_buf = mapper.push_contact_observation(torch.randn(1, 24), torch.zeros(1, 8))
    assert h_buf.shape == (1, tcfg.history_len_l, 32)
    assert mapper.spinal_backend_name in {
        "cuda_graph_traced_fp16",
        "cuda_graph_traced_fp32",
        "jit_traced_fp16",
        "jit_traced_fp32_cpu",
    }
    a_raw = torch.ones(1, 8) * 0.88
    for step_sz in (0.65, 0.88, 0.90):
        a_safe, p_diag = mapper.step_fast_spinal_guardrail_50hz(
            h_buf, a_raw, step_size=step_sz, return_metrics=True
        )
        assert a_safe.shape == (1, 8)
        assert p_diag["multistep_cost_after"] <= p_diag["multistep_cost_before"] + 1e-5

    # Verify inference_mode execution also succeeds without tensor version_counter errors
    with torch.inference_mode():
        mapper.update_slow_visual_guardrail_10hz(rgb0[:1])
        a_inf, _ = mapper.step_fast_spinal_guardrail_50hz(h_buf, a_raw, step_size=0.65, return_metrics=False)
        assert a_inf.shape == (1, 8)

    # Verify parameter count is strictly unchanged by non-registered compiled fast-loop cache
    assert model.count_total_parameters() == tot_before

    # Verify numerical parity on CPU FP32 between frozen H=4 traced fast-loop and eager reference
    with torch.no_grad():
        z1 = model.online_vis(rgb0[:1])
        ctx1 = model.precompute_visual_deep_context_10hz(z1)
        _, diag_fast = project_multistep_hazard_action_22b(
            model, z1, h_buf, a_raw, cached_vis_ctx_1024=ctx1, step_size=0.88, force_limit_n=1.6, use_compiled_fast_loop=True
        )
        _, diag_ref = project_multistep_hazard_action_22b(
            model, z1, h_buf, a_raw, cached_vis_ctx_1024=ctx1, step_size=0.88, force_limit_n=1.6, use_compiled_fast_loop=False
        )
    assert abs(diag_fast["multistep_cost_before"] - diag_ref["multistep_cost_before"]) < 1e-4
    assert abs(diag_fast["multistep_cost_after"] - diag_ref["multistep_cost_after"]) < 1e-4

    # Verify switching back to train() clears compiled inference cache cleanly
    model.train()
    assert len(model.__dict__["_compiled_spinal_engines"]) == 0

    summary = summarize_closed_loop_guardrail_cohort_22b(
        [11.2, 12.4, 10.8, 13.0],
        [3.1, 3.4, 2.9, 3.6],
        [8.4, 9.1, 8.0, 9.5],
        [2.2, 2.5, 2.0, 2.6],
    )
    assert summary["reduction_gate_35pct_pass"] is True
    assert summary["p95_force_reduction_pct"] >= 35.0
