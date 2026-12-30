"""Unit tests for Phase 23A-v2 Track A 100% Monte Carlo convergence controller."""

from __future__ import annotations

import numpy as np

from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase23a_tracka_100pct_controller import (
    USES_PRIVILEGED_BORE_POSE_23A_V2,
    USES_PROPRIO_23A_V2,
    USES_QVEL_23A_V2,
    USES_TCP_POS_IN_VISION_23A_V2,
    VAL_A_ACTIVE24_SEEDS,
    VAL_A_FULL100_SEEDS,
    VAL_A_HOLDOUT24_SEEDS,
    VAL_A_TAIL52_SEEDS,
    NonPrivilegedWristFTTare23A,
    Phase23A100PctConfig,
    compute_bore_rcc_and_unwedge_23a,
    compute_regrasping_offset_23a,
    compute_two_ring_spiral_params_23a,
    detect_empty_air_false_latch_23a,
    project_non_blocking_force_critic_23a,
)


def test_phase23a_v2_zero_privilege_and_seed_vault_isolation() -> None:
    assert USES_PROPRIO_23A_V2 is False
    assert USES_QVEL_23A_V2 is False
    assert USES_TCP_POS_IN_VISION_23A_V2 is False
    assert USES_PRIVILEGED_BORE_POSE_23A_V2 is False
    assert len(VAL_A_FULL100_SEEDS) == 100
    assert (
        tuple(VAL_A_ACTIVE24_SEEDS) + tuple(VAL_A_HOLDOUT24_SEEDS) + tuple(VAL_A_TAIL52_SEEDS)
        == VAL_A_FULL100_SEEDS
    )
    g = guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS, mode="val_a")
    assert g["seed_count"] == 100
    assert g["seed_range"] == [7800, 7899]


def test_phase23a_v2_regrasp_offsets_and_two_ring_spiral() -> None:
    cfg = Phase23A100PctConfig()
    assert np.allclose(compute_regrasping_offset_23a(0), np.zeros(3))
    o1 = compute_regrasping_offset_23a(1)
    o2 = compute_regrasping_offset_23a(2)
    assert o1[2] < -0.005
    assert o2[1] > 0.005

    r0, z0 = compute_two_ring_spiral_params_23a(0, cfg)
    r_mid, z_mid = compute_two_ring_spiral_params_23a(45, cfg)
    r_end, z_end = compute_two_ring_spiral_params_23a(80, cfg)
    assert r0 == cfg.spiral_inner_r_max_m
    assert r0 < r_mid < r_end
    assert z0 < z_mid < z_end
    assert np.isclose(r_end, cfg.spiral_outer_r_max_m)


def test_phase23a_v2_false_latch_detector_and_bore_unwedge() -> None:
    cfg = Phase23A100PctConfig()
    lock = np.array([0.10, 0.0, 0.15], dtype=np.float64)
    anchor = np.array([0.10, 0.0, 0.145], dtype=np.float64)
    push_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    assert not detect_empty_air_false_latch_23a(
        p_cur=np.array([0.12, 0.0, 0.148]),
        contact_lock_pos=lock,
        drop_in_anchor_pos=anchor,
        push_ax=push_ax,
        low_force_streak=2,
        cfg=cfg,
    )
    assert detect_empty_air_false_latch_23a(
        p_cur=np.array([0.12, 0.0, 0.125]),
        contact_lock_pos=lock,
        drop_in_anchor_pos=anchor,
        push_ax=push_ax,
        low_force_streak=9,
        cfg=cfg,
    )

    dp_free, dr_free, unw_free = compute_bore_rcc_and_unwedge_23a(
        w6_tared=np.array([2.0, 1.0, -0.5, 0.0, 0.1, -0.1], dtype=np.float32),
        push_ax=push_ax,
        stall_ticks=1,
        unwedge_phase=0,
        cfg=cfg,
    )
    assert not unw_free
    assert float(np.linalg.norm(dp_free)) <= cfg.rcc_max_pos_m + 1e-9
    assert float(np.linalg.norm(dr_free)) <= cfg.rcc_max_rot_rad + 1e-9

    dp_jam, _, unw_jam = compute_bore_rcc_and_unwedge_23a(
        w6_tared=np.array([6.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        push_ax=push_ax,
        stall_ticks=cfg.bore_unwedge_trigger_ticks,
        unwedge_phase=0,
        cfg=cfg,
    )
    assert unw_jam is True
    assert dp_jam[0] < 0.0


def test_phase23a_v2_ft_tare_and_non_blocking_critic() -> None:
    cfg = Phase23A100PctConfig()
    ft = NonPrivilegedWristFTTare23A()
    bias = np.array([1.2, -0.8, 2.5, 0.05, -0.02, 0.01], dtype=np.float32)
    for _ in range(4):
        w_t, f_t, _ = ft.update(bias, in_free_air=True)
    assert f_t < 1e-5
    w_c, f_c, f_lead = ft.update(bias + np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), in_free_air=False)
    assert abs(f_c - 5.0) < 1e-4
    assert f_lead > 5.0

    raw = np.ones(8, dtype=np.float32)
    u, diag = project_non_blocking_force_critic_23a(
        raw,
        w6_tared=w_c,
        f_lead_n=6.2,
        ibvs_6d=np.zeros(6, dtype=np.float32),
        in_spiral_contact=True,
        phi_frozen=False,
        drop_in_latched=False,
        critic=None,
        device=None,
        cfg=cfg,
    )
    assert diag["projected"] == 0.0
    assert np.allclose(u, raw * cfg.guardrail_rl_scale)
