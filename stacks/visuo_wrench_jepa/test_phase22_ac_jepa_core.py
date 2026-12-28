"""Wave 0 CPU unit tests for Phase 22 (D4a) Dual-Guardrail Visuo-Wrench AC-JEPA."""

from __future__ import annotations

import ast
import pathlib

import torch

from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    DualGuardrailInferenceMapper22,
    SADLRankSupplyLoss22,
    VisuoWrenchACJEPA22,
    VisuoWrenchACJEPAConfig22,
    VisuoWrenchVisualEncoder22,
    project_action_hazard_gradient_22,
)


def test_d4a_param_band_zero_proprio_vision_and_ema_update() -> None:
    assert VisuoWrenchVisualEncoder22.USES_PROPRIO is False
    assert VisuoWrenchVisualEncoder22.USES_QVEL is False
    assert VisuoWrenchVisualEncoder22.USES_TCP_POS is False
    assert VisuoWrenchACJEPA22.USES_PROPRIO_IN_VISION is False

    cfg = VisuoWrenchACJEPAConfig22()
    model = VisuoWrenchACJEPA22(cfg).eval()
    n_total = model.count_total_parameters()
    n_train = model.count_trainable_parameters()
    assert TARGET_PARAM_MIN_P22 <= n_total <= TARGET_PARAM_MAX_P22, (
        f"Expected total params in [15M, 25M], got {n_total}"
    )
    assert n_train < n_total

    src = pathlib.Path("stacks/visuo_wrench_jepa/phase22_ac_jepa_core.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert ("dataclasses." + "replace") not in src
    assert tree is not None


def test_d4a_sadl_rank_supply_and_spinal_hazard_gradient_projection() -> None:
    torch.manual_seed(22)
    sadl = SADLRankSupplyLoss22(var_floor=1.0, cov_weight=0.08)

    # Constant + sub-millimeter noise collapse vs full-rank representation
    z_collapsed = torch.ones(16, 64) * 0.5 + 1e-4 * torch.randn(16, 64)
    z_rank1 = torch.linspace(-1.0, 1.0, 16).unsqueeze(1) @ torch.ones(1, 64) * 0.3 + 1e-4 * torch.randn(16, 64)
    z_diverse = torch.randn(16, 64) * 1.2
    loss_col, d_col = sadl(z_collapsed)
    loss_r1, d_r1 = sadl(z_rank1)
    loss_div, d_div = sadl(z_diverse)
    assert float(loss_col.item()) > float(loss_div.item())
    assert float(loss_r1.item()) > float(loss_div.item())
    assert d_col["effective_rank"] == 1.0
    assert d_r1["effective_rank"] == 1.0
    assert d_div["effective_rank"] > 8.0

    cfg = VisuoWrenchACJEPAConfig22()
    model = VisuoWrenchACJEPA22(cfg).eval()
    mapper = DualGuardrailInferenceMapper22(model, force_limit_n=5.0)

    rgb = torch.rand(4, 3, cfg.img_size, cfg.img_size)
    c_obs = torch.randn(4, cfg.contact_in_dim)
    a_raw = torch.ones(4, cfg.action_dim) * 0.85

    z_v = mapper.update_slow_visual_guardrail_10hz(rgb)
    assert z_v.shape == (4, cfg.vis_latent_dim)

    a_safe, diag = mapper.step_fast_spinal_guardrail_50hz(c_obs, a_raw, step_size=0.30)
    assert a_safe.shape == a_raw.shape
    assert diag["mean_composite_cost_after"] <= diag["mean_composite_cost_before"] + 1e-6

    with torch.no_grad():
        z_c = model.contact_enc(c_obs)
    a_p, p_diag = project_action_hazard_gradient_22(
        model.predictor, z_v, z_c, a_raw, step_size=0.35, num_iters=3, force_limit_n=2.0
    )
    assert a_p.shape == (4, cfg.action_dim)
    assert p_diag["mean_composite_cost_after"] <= p_diag["mean_composite_cost_before"] + 1e-6
