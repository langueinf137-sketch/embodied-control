"""Wave 0 CPU unit tests for Phase 22 Wave II (D4b) Joint 580-Record Cross-Track Boundary Trainer."""

from __future__ import annotations

import torch

from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    VisuoWrenchACJEPA22,
    VisuoWrenchACJEPAConfig22,
    VisuoWrenchVisualEncoder22,
)
from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
    WAVE1_TOTAL_BOUNDARY_COUNT,
    WAVE1_TRACK_A_BOUNDARY_COUNT,
    WAVE1_TRACK_B_BOUNDARY_COUNT,
    JointBoundaryTrainConfig22B,
    build_wave1_aligned_580_boundary_dataset,
    compute_causal_contact_response_6d,
    synthesize_multimodal_tensors_from_records,
)


def test_d4b_580_boundary_pool_zero_vault_leak_and_track_counts() -> None:
    assert WAVE1_TRACK_B_BOUNDARY_COUNT == 452
    assert WAVE1_TRACK_A_BOUNDARY_COUNT == 128
    assert WAVE1_TOTAL_BOUNDARY_COUNT == 580
    assert VisuoWrenchVisualEncoder22.USES_PROPRIO is False
    assert VisuoWrenchVisualEncoder22.USES_QVEL is False
    assert VisuoWrenchVisualEncoder22.USES_TCP_POS is False

    records, meta = build_wave1_aligned_580_boundary_dataset()
    assert len(records) == 580
    assert sum(1 for r in records if r.track == "track_b_g1") == 452
    assert sum(1 for r in records if r.track == "track_a_peg") == 128
    assert meta["boundary_validation"]["zero_vault_leak_verified"] is True
    assert meta["boundary_validation"]["tracks"] == ["track_a_peg", "track_b_g1"]


def test_d4b_causal_contact_tensor_synthesis_and_model_param_band() -> None:
    cfg = VisuoWrenchACJEPAConfig22()
    model = VisuoWrenchACJEPA22(cfg)
    tot = model.count_total_parameters()
    assert TARGET_PARAM_MIN_P22 <= tot <= TARGET_PARAM_MAX_P22

    small_records, _ = build_wave1_aligned_580_boundary_dataset(
        JointBoundaryTrainConfig22B(track_b_count=8, track_a_count=8)
    )
    batch = synthesize_multimodal_tensors_from_records(
        small_records, cfg, device=torch.device("cpu"), rng_seed=42
    )
    assert batch["rgb_t"].shape == (16, 3, cfg.img_size, cfg.img_size)
    assert batch["contact_24"].shape == (16, cfg.contact_in_dim)
    assert batch["target_wrench_6d"].shape == (16, 6)

    # Zeroing push action must reduce contact force magnitude vs full hazard push
    w_push = compute_causal_contact_response_6d(batch["contact_24"], torch.ones_like(batch["act_8"]))
    w_zero = compute_causal_contact_response_6d(batch["contact_24"], torch.zeros_like(batch["act_8"]))
    assert float(torch.linalg.vector_norm(w_zero[:, :3], dim=-1).mean()) < float(
        torch.linalg.vector_norm(w_push[:, :3], dim=-1).mean()
    )
