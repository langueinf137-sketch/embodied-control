"""Wave 0 CPU unit tests for Phase 21-22 Seven-Partition Seed Vault Firewall (D1a)."""

from __future__ import annotations

import pytest

from stacks.jepa_lewm.phase21_seed_vault import (
    FROZEN_SAFETY_FSM_SHA256_P21,
    PHASE21_PRE_UNASSIGN_DRAIN_S,
    RETIRED_P20_SEEDS_9000_9023,
    SINGLE_SHOT_VAULT_P21A_TRACK_A,
    SINGLE_SHOT_VAULT_P21B_TRACK_B,
    SUPERSEDED_PHASE20_DIAGNOSTIC_PRS,
    VAL_SEEDS_P21A_ACTIVE24,
    VAL_SEEDS_P21B_ACTIVE16,
    VAULT_UNLOCK_ENV_KEY,
    VAULT_UNLOCK_TOKEN,
    BoundaryTrajectoryRecord,
    assert_phase21_seed_vault_integrity,
    classify_phase21_seed,
    guard_phase21_eval_seeds,
    validate_boundary_trajectory_batch,
)


def test_phase21_seven_partition_disjointness_and_retired_9000_seal() -> None:
    summary = assert_phase21_seed_vault_integrity()
    assert summary["disjoint_verified"] is True
    assert summary["retired_9000_9023_sealed"] is True
    assert summary["vault_track_b_count"] == 100
    assert summary["vault_track_a_count"] == 100
    assert summary["pre_unassign_drain_s"] == PHASE21_PRE_UNASSIGN_DRAIN_S == 35.0
    assert summary["safety_fsm_sha256"] == FROZEN_SAFETY_FSM_SHA256_P21
    assert SUPERSEDED_PHASE20_DIAGNOSTIC_PRS == (12, 13)

    assert classify_phase21_seed(7800) == "val_p21a_track_a"
    assert classify_phase21_seed(7915) == "val_p21b_track_b"
    assert classify_phase21_seed(9000) == "calibration_frozen_p18_p20"
    assert classify_phase21_seed(9023) == "calibration_frozen_p18_p20"
    assert classify_phase21_seed(10000) == "single_shot_vault_p21b_track_b"
    assert classify_phase21_seed(10199) == "single_shot_vault_p21a_track_a"
    assert classify_phase21_seed(20500) == "train_p21a_rescan_cost"
    assert classify_phase21_seed(25000) == "train_p21b_softmoe_tdjepa"
    assert classify_phase21_seed(29000) == "train_p22_visuo_wrench_acjepa"

    with pytest.raises(ValueError):
        assert_phase21_seed_vault_integrity(pre_unassign_drain_s=30.0)
    with pytest.raises(ValueError):
        assert_phase21_seed_vault_integrity(safety_fsm_sha256="0" * 64)


def test_phase21_vault_lock_blocks_unauthorized_access_and_contamination() -> None:
    # Validation cohorts pass cleanly
    va = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a", env={})
    assert va["seed_count"] == 24 and va["headline_blind_claim_permitted"] is False
    vb = guard_phase21_eval_seeds(VAL_SEEDS_P21B_ACTIVE16, mode="val_b", env={})
    assert vb["seed_count"] == 16 and vb["headline_blind_claim_permitted"] is False

    # Calibration regression mode permits 9000..9023 ONLY with headline_blind_claim_permitted=False
    cal = guard_phase21_eval_seeds(RETIRED_P20_SEEDS_9000_9023[:12], mode="calibration_regression_only", env={})
    assert cal["headline_blind_claim_permitted"] is False

    # 9000..9023 MUST fail if passed to val or train
    with pytest.raises(ValueError):
        guard_phase21_eval_seeds([9000], mode="val_b", env={})
    with pytest.raises(ValueError):
        guard_phase21_eval_seeds([9015], mode="train_p21a", env={})

    # 10000..10199 vault MUST raise PermissionError without both explicit flag and token
    with pytest.raises(PermissionError):
        guard_phase21_eval_seeds(SINGLE_SHOT_VAULT_P21B_TRACK_B, mode="single_shot_vault_b", env={})
    with pytest.raises(PermissionError):
        guard_phase21_eval_seeds(
            SINGLE_SHOT_VAULT_P21B_TRACK_B,
            mode="single_shot_vault_b",
            allow_single_shot_vault=True,
            env={},
        )
    with pytest.raises(PermissionError):
        guard_phase21_eval_seeds([10005], mode="val_b", env={VAULT_UNLOCK_ENV_KEY: VAULT_UNLOCK_TOKEN})

    # Authorized final sign-off unlocks single-shot vault cleanly
    unlocked = guard_phase21_eval_seeds(
        SINGLE_SHOT_VAULT_P21A_TRACK_A,
        mode="single_shot_vault_a",
        allow_single_shot_vault=True,
        env={VAULT_UNLOCK_ENV_KEY: VAULT_UNLOCK_TOKEN},
    )
    assert unlocked["seed_count"] == 100
    assert unlocked["headline_blind_claim_permitted"] is True


def test_boundary_trajectory_schema_rejects_vault_and_privileged_leaks() -> None:
    recs = [
        BoundaryTrajectoryRecord(
            track="track_b_g1",
            seed=7902,
            step_idx=54,
            wrench_6d=(0.0, 0.0, 145.0, 1.2, -3.4, 0.1),
            action_norm=0.82,
            hazard_flag=True,
            regime_tag="prone_soft_handoff",
        ),
        BoundaryTrajectoryRecord(
            track="track_a_peg",
            seed=20012,
            step_idx=188,
            wrench_6d=(-4.2, 2.8, -0.9, 0.12, -0.08, 0.02),
            action_norm=0.34,
            hazard_flag=False,
            regime_tag="bore_admittance",
        ),
    ]
    res = validate_boundary_trajectory_batch(recs, for_world_model_training=True)
    assert res["record_count"] == 2
    assert res["hazard_count"] == 1
    assert res["zero_vault_leak_verified"] is True

    # Vault seed leak rejected
    with pytest.raises(PermissionError):
        validate_boundary_trajectory_batch(
            [
                BoundaryTrajectoryRecord(
                    track="track_a_peg",
                    seed=10105,
                    step_idx=10,
                    wrench_6d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    action_norm=0.1,
                    hazard_flag=False,
                    regime_tag="hover_rescan",
                )
            ]
        )

    # Calibration-frozen seed rejected when for_world_model_training=True
    with pytest.raises(ValueError):
        validate_boundary_trajectory_batch(
            [
                BoundaryTrajectoryRecord(
                    track="track_b_g1",
                    seed=9004,
                    step_idx=53,
                    wrench_6d=(0.0, 0.0, 100.0, 0.0, 4.0, 0.0),
                    action_norm=0.9,
                    hazard_flag=True,
                    regime_tag="prone_early_handoff",
                )
            ],
            for_world_model_training=True,
        )
